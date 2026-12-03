"""Retrieve speech by predicting its MEG response from audio and comparing on sensor space."""

from study_paths import clear_device_cache

import argparse
import fcntl
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, solve_triangular
import torch
from torch.nn import functional as F

from brainmagick_content import ContentFold, source_trials
from brainmagick_dual_window import align_metadata
from brainmagick_mps import BATCH, PRE, RATE, ROOT, WIN, Inputs, publish_json, read_json, run_lock_path
from brainmagick_retrieval_cache import reference_rows
from brainmagick_retrieval_refinement import METRICS, OUT as REF
from brainmagick_segment_match import MANIFEST, metric
from brainmagick_temporal_verifier import strong_scratch
from gpu_backend import requested_device, solve_ridge
from linguistic_inputs import BIRCH_TRAIN
from meg_scratch_encoder import Reference, Split, combined, row_std
from meg_scratch_temporal_alternatives import OUT as ALTERNATIVES
from retest_lexical_mtrf import acoustic_features
from retest_phone_qc import SOURCE, sha


OUT = ROOT / 'meg_forward_retrieval'
STEP = 4
LAGS = STEP * np.array((0, 1, 2, 3, 4, 5, 7, 9, 12))
FRAMES = np.arange(LAGS[-1], WIN - STEP + 1, STEP)
LOCAL = (FRAMES >= PRE) & (FRAMES < PRE + int(.9 * RATE))
AUDIO_DIMS, KEEP, ALPHA = 32, 32, .24
MODES = ('individual', 'whitened', 'shared', 'word', 'error')
BANK_METRICS = (*METRICS, 'top16', 'rescued_top10', 'rescued_top1')
MIX = (.025, .05, .12, .25, .40)
CONFIGS = {
    'individual': (False, 0.),
    'whitened': (True, 0.),
    'shared': (True, .35),
}


def sample_meg(inputs, person, story, ticks):
    clock = inputs.clocks[person, story]
    absolute = RATE * clock['offset_s'] + clock['scale'] * (ticks[..., None] + np.arange(STEP))
    index = np.rint(absolute).astype(np.int64)
    raw = inputs.meg[person, story]
    # The outer split guarantees a complete source window. A one-frame rounding discrepancy
    # at the file edge can arise from using the fitted clock at every sample.
    if index.min() < -1 or index.max() > len(raw):
        raise ValueError(f'{story}: stimulus windows lie outside aligned MEG')
    return raw[index.clip(0, len(raw) - 1)].mean(axis=-2)


def grids(fold):
    parts = {}
    for story in fold.split_counts:
        size = len(fold.inputs.audio[story])
        use = np.zeros(size, dtype=bool)
        for s, start in fold.train:
            if s == story:
                use[start + LAGS[-1]:start + WIN - STEP + 1] = True
        parts[story] = STEP * np.flatnonzero(use[::STEP])
        last = np.max(parts[story]) + STEP - 1
        cut = int(round(fold.split_counts[story]['cut_s'] * RATE))
        if last >= cut or len(parts[story]) < 100:
            raise ValueError(f'{story}: forward-model training grid is inconsistent')
    return parts


class AudioDesign:
    def __init__(self, inputs, acoustic, grid):
        self.inputs, self.acoustic = inputs, acoustic
        sampled = {s: t[np.linspace(0, len(t) - 1, min(2000, len(t)), dtype=int)] for s, t in grid.items()}
        vals = np.concatenate([inputs.audio[s][idx] for s, idx in sampled.items()])
        self.center = vals.mean(0)
        vals = vals - self.center
        covariance = (vals.T @ vals / len(vals)).astype(np.float64)
        _, self.pca = eigh(covariance, subset_by_index=(len(self.center) - AUDIO_DIMS, len(self.center) - 1))
        self.pca = self.pca[:, ::-1].astype(np.float32)
        self.parts = {s: np.column_stack((a, (inputs.audio[s] - self.center) @ self.pca))
                      for s, a in acoustic.items()}
        v = np.concatenate([self.parts[s][idx] for s, idx in sampled.items()])
        self.mean = v.mean(axis=0)
        self.sd = v.std(axis=0).clip(1e-6)

    def design(self, story, positions):
        ix = positions[..., None, None] - LAGS[:, None] + np.arange(STEP)
        a = self.parts[story][ix].mean(axis=-2)
        z = ((a - self.mean) / self.sd).clip(-7., 7.)
        return z.reshape(*positions.shape, -1).astype(np.float32)


class Forward:
    def __init__(self, fold, acoustic):
        self.fold = fold
        self.device = fold.device
        grid = grids(fold)
        self.counts = {s: len(t) for s, t in grid.items()}
        self.design = AudioDesign(fold.inputs, acoustic, grid)
        x = np.concatenate([self.design.design(s, t) for s, t in grid.items()])
        self.xmean = x.mean(0)
        x = torch.as_tensor(x - self.xmean, device=self.device)
        n = len(x)
        gram = x.T @ x / n
        self.trf, self.norm = {}, []
        target_stats, cross = [], []
        for person in fold.inputs.roster:
            y = np.concatenate([sample_meg(fold.inputs, person, s, t) for s, t in grid.items()])
            center = np.median(y, axis=0)
            q1, q3 = np.quantile(y, (.25, .75), axis=0).astype(np.float32)
            spread = (q3 - q1).clip(1e-19) / 1.349
            comp = ((y - center) / spread).clip(-8., 8.)
            average = comp.mean(0)
            v = torch.as_tensor(comp - average, device=self.device)
            self.norm.append((center, spread, average))
            cross.append(x.T @ v / n)
            target_stats.append(v.T @ v / n)
        xy = torch.stack(cross)
        cov = torch.stack(target_stats)
        dim, channels = xy.shape[1:]
        coeff = solve_ridge(gram, xy.transpose(0, 1).reshape(dim, -1), ALPHA, unpenalized_last=False)
        coeff = coeff.reshape(dim, -1, channels).transpose(0, 1)
        common = coeff.mean(0)
        for mode, (whiten, share) in CONFIGS.items():
            model = (1. - share) * coeff + share * common
            signal = model.mT @ (gram @ model)
            relation = model.mT @ xy
            errors = cov - relation - relation.mT + signal
            heads = []
            for b, s, e in zip(model.cpu().numpy(), signal.cpu().numpy(), errors.cpu().numpy(), strict=True):
                noise = (e + e.T) * .5
                diag = noise.diagonal().clip(.02)
                if whiten:
                    noise = .78 * noise + np.diag(.22 * diag)
                    root = np.linalg.cholesky(noise.astype(np.float64))
                    inv = solve_triangular(root, np.eye(len(root)), lower=True)
                else:
                    inv = np.diag(diag.astype(np.float64) ** -.5)
                power = inv @ s @ inv.T
                _, direction = eigh((power + power.T) * .5, subset_by_index=(len(diag) - KEEP, len(diag) - 1))
                sensor = (inv.T @ direction[:, ::-1]).astype(np.float32)
                heads.append((torch.as_tensor(b @ sensor, device=self.device),
                              torch.as_tensor(sensor, device=self.device)))
            self.trf[mode] = heads
        print(f'{fold.held}: trained forward filters on {self.counts}, {len(self.norm)} listeners', flush=True)

    def source_window(self, rows, listener):
        inputs = self.fold.inputs
        person = inputs.roster[listener]
        data = []
        # Other-story controls can be interleaved with arbitrary input ordering.
        for i in range(0, len(rows), BATCH):
            batch = rows[i:i + BATCH]
            if len({s for s, _ in batch}) == 1:
                starts = np.asarray([start for _, start in batch])
                y = sample_meg(inputs, person, batch[0][0], starts[:, None] + FRAMES)
            else:
                y = np.stack([sample_meg(inputs, person, s, start + FRAMES) for s, start in batch])
            middle, spread, mean = self.norm[listener]
            data.append(torch.as_tensor(((y - middle) / spread).clip(-8., 8.) - mean, device=self.device))
        return torch.cat(data)

    def candidates(self, rows):
        story = rows[0][0]
        if any(s != story for s, _ in rows):
            raise ValueError('Candidate bank must come from one story')
        starts = np.asarray([start for _, start in rows])
        x = self.design.design(story, starts[:, None] + FRAMES)
        return torch.as_tensor(x - self.xmean, device=self.device)

    @torch.inference_mode()
    def scores(self, rows, control, people, index):
        x = self.candidates(rows)
        output = {k: [] for k in MODES}
        for p in people:
            recorded = self.source_window(rows, p)
            background = self.source_window(control, p)
            for mode, params in self.trf.items():
                coef, projection = params[p]
                expected = x @ coef
                actual = recorded @ projection
                null = background @ projection

                def score(local):
                    def compact(value):
                        frames = value[:, LOCAL] if local else value
                        return F.normalize((frames - frames.mean(dim=1, keepdim=True)).flatten(1), dim=1)
                    templ = compact(expected)[index]
                    a = compact(actual) @ templ.T
                    b = compact(null) @ templ.T
                    output['word' if local else mode].append((a, b))

                score(False)
                if mode == 'whitened':
                    score(True)
                    def centered(z):
                        return (z - z.mean(dim=1, keepdim=True)).flatten(1)

                    template = centered(expected)[index]
                    self_energy = .5 * template.square().sum(1)
                    a = centered(actual) @ template.T - self_energy
                    b = centered(null) @ template.T - self_energy
                    output['error'].append((a, b))
        return {k: (torch.stack([p[0] for p in v]), torch.stack([p[1] for p in v])) for k, v in output.items()}


class Search:
    def __init__(self, forward, reference, scratch, fold, mean, basis, settings, entries, file, excluded):
        self.rows = [(s, t) for s, t, _ in entries]
        control = reference_rows(fold, excluded)
        current = Split(fold, entries, mean, basis, file)
        self.data = current.data
        self.people = self.data.people
        base, self.pool = reference.anchor(file, entries)
        z = current.calibrated(current.queries(scratch, current.rows), current.profile(scratch, control),
                               settings['calibration'][0])
        self.base = combined(base, z, settings['blend'])
        self.spread = self.base.std(dim=-1, keepdim=True)
        self.before = self.ranks(self.base)
        self.raw = forward.scores(self.rows, control, self.people, current.index)

    def ranks(self, table):
        value = self.data.word.probabilities(table, self.pool.temperature)
        return (value * (-self.pool.count * self.data.word.log_count).exp()).argsort(dim=-1, descending=True)[..., :16]

    def table(self, mode, shift=False):
        raw, null = self.raw[mode]
        if shift:
            raw = raw.roll(raw.shape[1] // 2, dims=1)
        controls = row_std(null)
        tail = controls.topk(max(1, controls.shape[1] // 8), dim=1).values.mean(1)
        center = .4 * controls.mean(1) + .6 * tail
        return row_std(raw) - .8 * (center - center.mean(-1, keepdim=True))[:, None, :]

    def measure(self, result=None, weight=0., extra=False, independent=False):
        if independent:
            scores = result
        elif weight:
            scores = self.base + weight * self.spread * result
        else:
            scores = self.base
        if independent:
            pool = type(self.pool)(temperature=.55, count=1.)
        else:
            pool = self.pool
        if pool == self.pool:
            order = self.ranks(scores) if weight or independent else self.before
        else:
            p = self.data.word.probabilities(scores, pool.temperature)
            order = (p * (-pool.count * self.data.word.log_count).exp()).argsort(dim=-1, descending=True)[..., :16]
        right = (order == self.data.true_form[..., None]).cpu().numpy()
        first, ten = right[..., 0], right[..., :10].any(-1)
        weights = self.data.weights
        if not extra:
            return np.column_stack((first @ weights, ten @ weights))
        old = (self.before == self.data.true_form[..., None]).cpu().numpy().any(-1)
        initial = self.data.measure(scores, pool, True)
        return np.column_stack((initial, right.any(-1) @ weights, (ten & ~old) @ weights, (first & ~old) @ weights))


def choose(parts):
    pre = np.stack([s.measure().mean(0) for s in parts])
    base = {'weight': 0., 'validation': pre.mean(0).tolist(), 'better': 0}
    modes = {'baseline': base}
    for mode in MODES:
        prepared = [(s, s.table(mode)) for s in parts]
        pile = [base]
        for w in MIX:
            m = np.stack([s.measure(x, w).mean(0) for s, x in prepared])
            better = int(np.count_nonzero((m - pre).mean(1) > 1e-10))
            if better >= 2:
                pile.append({'weight': w, 'validation': m.mean(0).tolist(), 'better': better})
        modes[mode] = max(pile, key=lambda x: metric(x['validation']))
    return modes


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials, tracks, _, annotation, phone = source_trials(inputs)
    metadata = align_metadata(trials)
    words = {(s, t): w for part in trials.values() for s, t, w in part}
    current = read_json(ALTERNATIVES / 'summary.json')
    config = read_json(MANIFEST)['late_audio']
    wave = {s: sha(SOURCE[s]) for s in inputs.audio}
    acoustic = {s: acoustic_features(SOURCE[s], np.arange(len(a)) / RATE) for s, a in inputs.audio.items()}
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for held in stories:
            saved = read_json(REF / held / 'cache.json')
            source = saved['protocol']['source']['source']
            if source['annotations'] != annotation or source['phone_files'] != phone or source['input'] != inputs.fingerprint:
                raise ValueError(f'{held}: data differ from the existing experiment')
            files = saved['files']
            anchor = current['details'][held]['final_ensemble']
            protocol = {'code': sha(Path(__file__)), 'inputs': inputs.fingerprint, 'audio': wave,
                        'reference': anchor, 'cache': saved['cache_sha256']}
            work = OUT / held
            work.mkdir(exist_ok=True)
            path = work / 'comparison.json'
            if path.exists():
                if read_json(path)['protocol'] != protocol:
                    raise ValueError(f'{held}: forward-score comparison protocol differs')
                continue
            if any(sha(Path(p)) != saved['cache_sha256'][s] for s, p in files.items()):
                raise ValueError(f'{held}: archived score file changed')
            fold = ContentFold(inputs, held, trials, tracks)
            fold.device = device
            forward = Forward(fold, acoustic)
            scratch, mean, basis, settings, known = strong_scratch(held, fold, anchor)
            reference = Reference(inputs, held, trials, tracks, metadata, config[held], device)

            def prepare(entries, key):
                return Search(forward, reference, scratch, fold, mean, basis, settings, entries, files[key],
                              held if key == 'test' else key)

            validate = [prepare([(r, t, words[r, t]) for r, t in fold.validation if r == s], s)
                        for s in fold.split_counts]
            selected = choose(validate)
            if not np.allclose(selected['baseline']['validation'], settings['ensemble_validation'], rtol=0, atol=1e-6):
                raise ValueError(f'{held}: validation accuracy of the current ensemble changed')
            print(f'{held}: validation weights { {k:v["weight"] for k,v in selected.items()} }', flush=True)
            del validate
            clear_device_cache()
            test = prepare(fold.test, 'test')
            base = test.measure(extra=True)
            people = [inputs.roster[i] for i in test.people]
            want = np.asarray([[known[p][m] for m in METRICS] for p in people])
            if not np.allclose(base[:, :len(METRICS)], want, rtol=0, atol=1e-6):
                raise ValueError(f'{held}: current ensemble did not reproduce on the held story')
            onsets = np.asarray([t for _, t, _ in fold.test])
            displacement = float(np.min(abs(onsets - np.roll(onsets, len(onsets) // 2))) / RATE)
            if displacement < 30:
                raise ValueError(f'{held}: displaced windows overlap the target')
            modes = {'baseline': base}
            independent, control, fixed = {}, {}, {}
            for mode in MODES:
                actual, displaced = test.table(mode), test.table(mode, True)
                w = selected[mode]['weight']
                modes[mode] = test.measure(actual, w, True)
                independent[mode] = test.measure(actual, extra=True, independent=True)
                control[mode] = test.measure(displaced, extra=True, independent=True)
                fixed[mode] = test.measure(actual, .12, True)
            winner = max(selected, key=lambda k: metric(selected[k]['validation']))
            modes['selected'] = modes[winner]

            def record(population):
                return {k: {p: dict(zip(BANK_METRICS, map(float, v), strict=True))
                            for p, v in zip(people, ranks, strict=True)} for k, ranks in population.items()}

            publish_json(path, {'protocol': protocol, 'selected': winner, 'settings': selected,
                                'training_frames': forward.counts, 'minimum_shift_s': displacement,
                                'windows': len(fold.test), 'test': record(modes), 'independent': record(independent),
                                'control': record(control), 'fixed': record(fixed)})
            print(f'{held}: {winner}; first / top 10 '
                  f'{ {k:(100*v.mean(0)[:2]).round(3).tolist() for k,v in modes.items()} }; '
                  f'forward only { {k:(100*v.mean(0)[:2]).round(3).tolist() for k,v in independent.items()} }', flush=True)
            del test, reference, forward, scratch
            clear_device_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held', choices=BIRCH_TRAIN, default=list(BIRCH_TRAIN), nargs='+')
    run(parser.parse_args().held)
