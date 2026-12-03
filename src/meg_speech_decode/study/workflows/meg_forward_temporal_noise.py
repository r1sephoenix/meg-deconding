"""Test stronger listener pooling and temporally correlated residuals in forward MEG retrieval."""

from study_paths import clear_device_cache

import argparse
from dataclasses import asdict, dataclass
import fcntl
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, solve_triangular
import torch
from torch.nn import functional as F

from brainmagick_content import ContentFold, source_trials
from brainmagick_dual_window import align_metadata
from brainmagick_mps import RATE, Inputs, publish_json, read_json, run_lock_path
from brainmagick_retrieval_refinement import OUT as REFINEMENT
from brainmagick_segment_match import MANIFEST, metric
from brainmagick_temporal_verifier import strong_scratch
from gpu_backend import requested_device, solve_ridge
from linguistic_inputs import BIRCH_TRAIN
from meg_forward_retrieval import ALPHA, BANK_METRICS, CONFIGS, KEEP, LOCAL, MODES, OUT as FIRST, STEP
from meg_forward_retrieval import AudioDesign, Forward, Search, grids, sample_meg
from meg_forward_retrieval_mix import OUT as EXPANDED, Prepared, Setting
from meg_scratch_encoder import Reference
from meg_scratch_temporal_alternatives import OUT as ARCHITECTURE
from retest_lexical_mtrf import acoustic_features
from retest_phone_qc import SOURCE, sha


OUT = FIRST / 'temporal_noise'
ORDER = 3
AR_STRENGTH = .70
SHARE = .70
NEW = ('pooled', 'temporal', 'both')
SCORE_VIEWS = (*MODES, *NEW, 'trimmed')
WEIGHTS = (.18, .25, .32, .40, .50, .60)
NEW_PART = (.50, .75, 1.)


def contiguous(grid, order):
    positions = []
    start = 0
    for ticks in grid.values():
        use = np.flatnonzero(ticks[order:] - ticks[:-order] == order * STEP)
        positions.append(start + order + use)
        start += len(ticks)
    return np.concatenate(positions)


def ar_fit(residual, centers):
    past = residual[centers[:, None] - np.arange(1, ORDER + 1)]
    now = residual[centers]
    scale = np.mean(past[:, :1] ** 2, axis=(0, 1)).clip(1e-6)
    gram = np.einsum('ntd,nsd->dts', past, past) / len(now)
    crosses = np.einsum('ntd,nd->dt', past, now) / len(now)
    gram += .025 * scale[:, None, None] * np.eye(ORDER, dtype=np.float32)
    coef = AR_STRENGTH * np.linalg.solve(gram, crosses[..., None]).squeeze(2).T
    innovation = now - np.einsum('ntd,td->nd', past, coef)
    sd = np.mean(innovation ** 2, axis=0).clip(1e-5) ** .5
    return coef, sd


def whiten_time(view, coefficients, sd):
    result = view[:, ORDER:]
    for i, c in enumerate(coefficients, 1):
        result = result - view[:, ORDER - i:-i] * c
    return result / sd


def projection(coeff, explained, residual, whiten):
    noise = (residual + residual.T) * .5
    scale = noise.diagonal().clip(.02)
    if whiten:
        noise = .78 * noise + np.diag(.22 * scale)
        root = np.linalg.cholesky(noise.astype(np.float64))
        inv = solve_triangular(root, np.eye(len(root)), lower=True)
    else:
        inv = np.diag(scale.astype(np.float64) ** -.5)
    strength = inv @ explained @ inv.T
    _, top = eigh((strength + strength.T) * .5,
                  subset_by_index=(len(scale) - KEEP, len(scale) - 1))
    filter = (inv.T @ top[:, ::-1]).astype(np.float32)
    return coeff @ filter, filter


class NoiseForward(Forward):
    def __init__(self, fold, acoustic):
        self.fold = fold
        self.device = fold.device
        inputs = fold.inputs
        grid = grids(fold)
        self.counts = {s: len(t) for s, t in grid.items()}
        self.design = AudioDesign(inputs, acoustic, grid)
        design = np.concatenate([self.design.design(s, t) for s, t in grid.items()])
        self.xmean = design.mean(0)
        x = torch.as_tensor(design - self.xmean, device=self.device)
        n = len(x)
        gram = x.T @ x / n
        self.norm = []
        crosses, target_stats = [], []

        def collect(person):
            return np.concatenate([sample_meg(inputs, person, s, t) for s, t in grid.items()])

        for person in inputs.roster:
            y = collect(person)
            center = np.median(y, axis=0)
            q1, q3 = np.quantile(y, (.25, .75), axis=0).astype(np.float32)
            spread = (q3 - q1).clip(1e-19) / 1.349
            comp = ((y - center) / spread).clip(-8., 8.)
            average = comp.mean(0)
            v = torch.as_tensor(comp - average, device=self.device)
            self.norm.append((center, spread, average))
            crosses.append(x.T @ v / n)
            target_stats.append(v.T @ v / n)
        xy, cov = torch.stack(crosses), torch.stack(target_stats)
        dim, channels = xy.shape[1:]
        coeff = solve_ridge(gram, xy.transpose(0, 1).reshape(dim, -1), ALPHA, unpenalized_last=False)
        coeff = coeff.reshape(dim, -1, channels).transpose(0, 1)
        common = coeff.mean(0)
        self.trf = {}
        for mode, (white, proportion) in {**CONFIGS, 'pooled': (True, SHARE)}.items():
            model = (1. - proportion) * coeff + proportion * common
            power = model.mT @ (gram @ model)
            relation = model.mT @ xy
            residual = cov - relation - relation.mT + power
            self.trf[mode] = [
                tuple(torch.as_tensor(z, device=self.device) for z in projection(b, e, v, white))
                for b, e, v in zip(model.cpu().numpy(), power.cpu().numpy(), residual.cpu().numpy(), strict=True)
            ]

        keep = contiguous(grid, ORDER + 1)
        if len(keep) < 2_000:
            raise ValueError(f'{fold.held}: too few contiguous training samples for the time filter')
        self.filters = {'shared': [], 'pooled': []}
        self.diagnostics = {k: [] for k in self.filters}
        for p, person in enumerate(inputs.roster):
            y = collect(person)
            center, spread, average = self.norm[p]
            v = torch.as_tensor(((y - center) / spread).clip(-8., 8.) - average, device=self.device)
            for mode in self.filters:
                b, signal = self.trf[mode][p]
                residual = (v @ signal - x @ b).cpu().numpy()
                ar, scale = ar_fit(residual, keep)
                if not np.isfinite(ar).all():
                    raise FloatingPointError(f'{fold.held}: nonfinite residual filter')
                self.filters[mode].append(tuple(torch.as_tensor(z, device=self.device) for z in (ar, scale)))

                def innovation(indices):
                    neighbors = residual[indices[:, None] - np.arange(1, ORDER + 1)]
                    return residual[indices] - np.einsum('ntd,td->nd', neighbors, ar)

                def correlation(a, b):
                    return float(np.median((a * b).mean(0) / (a.std(0) * b.std(0)).clip(1e-6)))

                self.diagnostics[mode].append(
                    [correlation(residual[keep], residual[keep - 1]),
                     correlation(innovation(keep), innovation(keep - 1))]
                )
        print(f'{fold.held}: trained spatial and temporal filters on {self.counts}', flush=True)

    @torch.inference_mode()
    def scores(self, rows, control, people, index):
        x = self.candidates(rows)
        output = {k: [] for k in SCORE_VIEWS}
        for p in people:
            recorded = self.source_window(rows, p)
            background = self.source_window(control, p)
            for mode, params in self.trf.items():
                coeff, projection = params[p]
                expected = x @ coeff
                actual = recorded @ projection
                null = background @ projection

                def centered(z):
                    return (z - z.mean(dim=1, keepdim=True)).flatten(1)

                def score(name, e, a, b):
                    template = F.normalize(centered(e), dim=1)[index]
                    output[name].append((F.normalize(centered(a), dim=1) @ template.T,
                                         F.normalize(centered(b), dim=1) @ template.T))

                score(mode, expected, actual, null)
                if mode == 'whitened':
                    score('word', expected[:, LOCAL], actual[:, LOCAL], null[:, LOCAL])
                    template = centered(expected)[index]
                    energy = .5 * template.square().sum(1)
                    output['error'].append((centered(actual) @ template.T - energy,
                                            centered(null) @ template.T - energy))
                if mode == 'shared':
                    score('trimmed', expected[:, ORDER:], actual[:, ORDER:], null[:, ORDER:])
                if mode in self.filters:
                    ar, sd = self.filters[mode][p]
                    rows_time = (whiten_time(z, ar, sd) for z in (expected, actual, null))
                    score('temporal' if mode == 'shared' else 'both', *rows_time)
        return {k: (torch.stack([v[0] for v in results]), torch.stack([v[1] for v in results]))
                for k, results in output.items()}


@dataclass(frozen=True)
class Mix:
    mode: str
    weight: float
    fraction: float


class Check:
    def __init__(self, reader, former):
        self.readout = reader
        self.prior = Prepared(reader)
        self.former = former
        old = self.prior.tables[former.mode] if former.weight else torch.zeros_like(reader.base)
        if former.gate == 'uncertainty':
            self.gate = self.prior.uncertainty
        elif former.gate == 'relative':
            self.gate = self.prior.relatives[former.mode]
        else:
            self.gate = 1.
        self.old = old
        self.new_scores = {k: reader.table(k) for k in (*NEW, 'trimmed')}

    def incumbent(self, extra=False):
        return self.prior.score(self.former, extra)

    def accuracy(self, setting, extra=False, displaced=False):
        if not setting.fraction:
            return self.incumbent(extra)
        new = self.readout.table(setting.mode, True) if displaced else self.new_scores[setting.mode]
        score = (1. - setting.fraction) * self.old + setting.fraction * new
        return self.readout.measure(score * self.gate, setting.weight, extra)


def selection(parts):
    baseline = np.stack([p.incumbent().mean(0) for p in parts])
    unchanged = {'setting': asdict(Mix('incumbent', 0., 0.)), 'validation': baseline.mean(0).tolist(), 'better': 0}
    choices = {'incumbent': unchanged}
    for mode in NEW:
        options = [unchanged]
        for w in WEIGHTS:
            for use in NEW_PART:
                setting = Mix(mode, w, use)
                sub = np.stack([p.accuracy(setting).mean(0) for p in parts])
                better = int(np.count_nonzero((sub - baseline).mean(1) > 1e-10))
                if better >= 2:
                    options.append({'setting': asdict(setting), 'validation': sub.mean(0).tolist(), 'better': better})
        choices[mode] = max(options, key=lambda r: metric(r['validation']))
    return choices, max(choices, key=lambda k: metric(choices[k]['validation']))


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials, tracks, _, annotations, phones = source_trials(inputs)
    metadata = align_metadata(trials)
    words = {(s, t): w for data in trials.values() for s, t, w in data}
    current = read_json(ARCHITECTURE / 'summary.json')
    config = read_json(MANIFEST)['late_audio']
    waves = {s: sha(SOURCE[s]) for s in inputs.audio}
    acoustic = {s: acoustic_features(SOURCE[s], np.arange(len(t)) / RATE) for s, t in inputs.audio.items()}
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for held in stories:
            cache = read_json(REFINEMENT / held / 'cache.json')
            spec = cache['protocol']['source']['source']
            if spec['annotations'] != annotations or spec['phone_files'] != phones:
                raise ValueError(f'{held}: the experiment annotations changed')
            old_path = EXPANDED / held / 'comparison.json'
            old = read_json(old_path)
            raw_path = FIRST / held / 'comparison.json'
            raw = read_json(raw_path)
            if (raw['protocol']['inputs'] != inputs.fingerprint or raw['protocol']['audio'] != waves
                    or old['protocol']['control'] != sha(raw_path) or old['protocol']['cache'] != cache['cache_sha256']):
                raise ValueError(f'{held}: prior benchmark changed')
            protocol = {'code': sha(Path(__file__)), 'previous': sha(old_path), 'cache': cache['cache_sha256']}
            dest = OUT / held
            dest.mkdir(exist_ok=True)
            path = dest / 'comparison.json'
            if path.exists():
                if read_json(path)['protocol'] != protocol:
                    raise ValueError(f'{held}: existing comparison differs')
                continue
            files = cache['files']
            if any(sha(Path(file)) != cache['cache_sha256'][s] for s, file in files.items()):
                raise ValueError(f'{held}: existing score files changed')
            fold = ContentFold(inputs, held, trials, tracks)
            fold.device = device
            forward = NoiseForward(fold, acoustic)
            key = current['details'][held]['final_ensemble']
            scratch, mean, basis, settings, _ = strong_scratch(held, fold, key)
            reference = Reference(inputs, held, trials, tracks, metadata, config[held], device)
            prior = Setting(**old['settings'][old['choice']]['setting'])

            def prepare(entries, story):
                reader = Search(forward, reference, scratch, fold, mean, basis, settings, entries,
                                files[story], held if story == 'test' else story)
                return Check(reader, prior)

            valid = [prepare([(s, t, words[s, t]) for s, t in fold.validation if s == name], name)
                     for name in fold.split_counts]
            picked, chosen = selection(valid)
            if not np.allclose(picked['incumbent']['validation'], old['settings'][old['choice']]['validation'],
                               rtol=0, atol=1e-6):
                raise ValueError(f'{held}: cannot reproduce the previous validation result')
            print(f'{held}: chose {chosen}, {picked[chosen]}', flush=True)
            del valid
            clear_device_cache()
            test = prepare(fold.test, 'test')
            people = [inputs.roster[p] for p in test.readout.people]
            initial = test.incumbent(True)
            expected = np.array([[old['test']['selected'][p][m] for m in BANK_METRICS] for p in people])
            if not np.allclose(initial, expected, rtol=0, atol=1e-6):
                raise ValueError(f'{held}: cannot reproduce the previous held-out result')
            result = {k: test.accuracy(Mix(**v['setting']), True) for k, v in picked.items()}
            result['selected'] = result[chosen]
            fixed = {k: test.accuracy(Mix(k, prior.weight, 1.), True) for k in (*NEW, 'trimmed')}
            independent = {mode: test.readout.measure(test.readout.table(mode), extra=True, independent=True)
                           for mode in ('shared', *NEW, 'trimmed')}
            wrong = {mode: test.readout.measure(test.readout.table(mode, True), extra=True, independent=True)
                     for mode in independent}
            seconds = np.asarray([t for _, t, _ in fold.test]) / RATE
            gap = float(np.min(abs(seconds - np.roll(seconds, len(seconds) // 2))))
            if gap < 30:
                raise ValueError(f'{held}: control window is too close')

            def pack(bank):
                return {k: {p: dict(zip(BANK_METRICS, map(float, line), strict=True))
                            for p, line in zip(people, v, strict=True)} for k, v in bank.items()}

            publish_json(path, {'protocol': protocol, 'windows': len(fold.test), 'selected': chosen,
                                'settings': picked, 'test': pack(result), 'fixed': pack(fixed),
                                'independent': pack(independent), 'control': pack(wrong),
                                'train_residual': forward.diagnostics, 'minimum_shift_s': gap})
            print(f'{held}: held top 1, top 10 '
                  f'{ {k: (100 * v.mean(0)[:2]).round(3).tolist() for k, v in result.items()} }', flush=True)
            del test, scratch, reference, forward
            clear_device_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held', choices=BIRCH_TRAIN, default=list(BIRCH_TRAIN), nargs='+')
    run(parser.parse_args().held)
