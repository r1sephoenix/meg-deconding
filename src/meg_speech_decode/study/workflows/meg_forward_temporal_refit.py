"""Tune residual filtering and test fitting auditory responses after temporal correction."""

from study_paths import clear_device_cache

import argparse
from dataclasses import asdict, dataclass
import fcntl
from pathlib import Path

import numpy as np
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
from meg_forward_retrieval import ALPHA, BANK_METRICS, Search, grids, sample_meg
from meg_forward_retrieval_mix import OUT as EXPANDED, margin
from meg_forward_temporal_noise import AR_STRENGTH, ORDER, OUT as NOISE, NoiseForward, contiguous, whiten_time
from meg_scratch_encoder import Reference
from meg_scratch_temporal_alternatives import OUT as ARCHITECTURE
from retest_lexical_mtrf import acoustic_features
from retest_phone_qc import SOURCE, sha


OUT = NOISE / 'refit'
POOL = .35
WEIGHTS = (.25, .32, .40, .48, .58, .70)
GROUPS = {'strength': ('weak', 'strong', 'full'),
          'refit': ('refit', 'refit_strong', 'refit_full')}
STRENGTHS = {'weak': .40, 'strong': .90, 'full': 1.,
             'refit': .70, 'refit_strong': .90, 'refit_full': 1.}
VIEWS = ('current', *STRENGTHS)


def innovations(series, centers, lag_coef):
    value = series[centers]
    for j, coef in enumerate(lag_coef, 1):
        value = value - series[centers - j] * coef
    return value


def dimension_scale(residual, centers, coefficients):
    innovations = residual[centers].clone()
    for j, coef in enumerate(coefficients, 1):
        innovations -= residual[centers - j] * coef
    return innovations.square().mean(0).clamp_min(1e-5).sqrt()


def normal_observation(model, grid, p):
    inputs = model.fold.inputs
    listener = inputs.roster[p]
    y = np.concatenate([sample_meg(inputs, listener, story, times) for story, times in grid.items()])
    center, spread, mean = model.norm[p]
    return torch.as_tensor(((y - center) / spread).clip(-8., 8.) - mean, device=model.device)


class RefitForward(NoiseForward):
    def __init__(self, fold, acoustic):
        super().__init__(fold, acoustic)
        grid = grids(fold)
        x = np.concatenate([self.design.design(s, t) for s, t in grid.items()])
        x = torch.as_tensor(x - self.xmean, device=self.device)
        raw_var = x.square().mean()
        centers = torch.as_tensor(contiguous(grid, ORDER + 1), dtype=torch.long, device=self.device)
        source = self.trf['shared']
        strength = self.filters['shared']
        ordinary_models, projected = [], []
        for p, ((_, spatial), (ar, _)) in enumerate(zip(source, strength, strict=True)):
            y = normal_observation(self, grid, p)
            # An identical time filter is applied to every audio feature and every sensor.
            common_ar = ar.median(dim=1).values
            a = innovations(x, centers, common_ar)
            b = innovations(y, centers, common_ar)
            a = a - a.mean(0, keepdim=True)
            b = b - b.mean(0, keepdim=True)
            n = len(a)
            energy = a.square().mean()
            penalty = ALPHA * (energy / raw_var).item()
            w = solve_ridge(a.T @ a / n, a.T @ b / n, penalty, unpenalized_last=False)
            ordinary_models.append(w)
            projected.append(y @ spatial)

        group = torch.stack(ordinary_models).mean(0)
        self.views = {mode: [] for mode in VIEWS}
        for ((old, spatial), (ar, sd), fit, signal) in zip(source, strength, ordinary_models, projected, strict=True):
            new = ((1. - POOL) * fit + POOL * group) @ spatial
            prior_residual = signal - x @ old
            refit_residual = signal - x @ new
            self.views['current'].append((old, spatial, ar, sd))
            for mode, factor in STRENGTHS.items():
                uses_refit = mode.startswith('refit')
                adjusted = ar * (factor / AR_STRENGTH)
                lower = refit_residual if uses_refit else prior_residual
                scale = dimension_scale(lower, centers, adjusted)
                self.views[mode].append((new if uses_refit else old, spatial, adjusted, scale))
        print(f'{fold.held}: fitted temporally corrected auditory models for {len(source)} listeners', flush=True)

    @torch.inference_mode()
    def scores(self, rows, control, people, index):
        x = self.candidates(rows)
        result = {mode: [] for mode in VIEWS}
        for p in people:
            actual = self.source_window(rows, p)
            background = self.source_window(control, p)
            spatial = self.views['current'][p][1]
            observed, reference = actual @ spatial, background @ spatial
            expected = x @ self.views['current'][p][0]
            refitted = x @ self.views['refit'][p][0]
            for mode, parts in self.views.items():
                _, _, coef, sd = parts[p]

                def vector(z):
                    filtered = whiten_time(z, coef, sd)
                    return F.normalize((filtered - filtered.mean(dim=1, keepdim=True)).flatten(1), dim=1)

                target = vector(refitted if mode.startswith('refit') else expected)[index]
                result[mode].append((vector(observed) @ target.T, vector(reference) @ target.T))
        return {mode: tuple(torch.stack(data) for data in zip(*scores, strict=True))
                for mode, scores in result.items()}


@dataclass(frozen=True)
class Setting:
    mode: str
    weight: float


class Compare:
    def __init__(self, data, gate):
        self.data = data
        self.evidence = {k: data.table(k) for k in VIEWS}
        self.gate = 1.
        if gate == 'uncertainty':
            between = margin(data.data, data.base, data.pool.temperature, data.pool.count)
            self.gate = .65 + .70 * torch.sigmoid((.85 - between) / .5)
        elif gate != 'constant':
            raise ValueError(f'The previous ensemble used an unsupported gate {gate}')

    def rate(self, choice, extras=False):
        return self.data.measure(self.gate * self.evidence[choice.mode], choice.weight, extras)


def select(parts, current):
    prior = np.stack([s.rate(current).mean(0) for s in parts])
    baseline = {'setting': asdict(current), 'validation': prior.mean(0).tolist(), 'improved': 0}
    groups = {'current': baseline}
    for group, arms in GROUPS.items():
        options = [baseline]
        for arm in arms:
            for weight in WEIGHTS:
                setting = Setting(arm, weight)
                scores = np.stack([p.rate(setting).mean(0) for p in parts])
                win = int(np.count_nonzero((scores - prior).mean(1) > 1e-10))
                if win >= 2:
                    options.append({'setting': asdict(setting), 'validation': scores.mean(0).tolist(), 'improved': win})
        groups[group] = max(options, key=lambda r: metric(r['validation']))
    choice = max(groups, key=lambda k: metric(groups[k]['validation']))
    return groups, choice


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials, tracks, _, annotations, phones = source_trials(inputs)
    metadata = align_metadata(trials)
    words = {(s, t): w for v in trials.values() for s, t, w in v}
    base = read_json(ARCHITECTURE / 'summary.json')
    spec = read_json(MANIFEST)['late_audio']
    audio = {s: sha(SOURCE[s]) for s in inputs.audio}
    acoustic = {s: acoustic_features(SOURCE[s], np.arange(len(a)) / RATE) for s, a in inputs.audio.items()}
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        for held in stories:
            cache = read_json(REFINEMENT / held / 'cache.json')
            source = cache['protocol']['source']['source']
            if (source['annotations'] != annotations or source['phone_files'] != phones
                    or source['input'] != inputs.fingerprint):
                raise ValueError(f'{held}: study inputs changed')
            old_path = NOISE / held / 'comparison.json'
            gate_path = EXPANDED / held / 'comparison.json'
            original, params = read_json(old_path), read_json(gate_path)
            previous = original['settings'][original['selected']]
            if (previous['setting']['mode'], previous['setting']['fraction']) != ('temporal', 1.):
                raise ValueError(f'{held}: the previous ensemble is not the fixed time correction')
            gate = params['settings'][params['choice']]['setting']['gate']
            current = Setting('current', previous['setting']['weight'])
            protocol = {'code': sha(Path(__file__)), 'prior': sha(old_path), 'gate': sha(gate_path),
                        'audio': audio, 'cache': cache['cache_sha256']}
            work = OUT / held
            work.mkdir(exist_ok=True)
            path = work / 'comparison.json'
            if path.exists():
                if read_json(path)['protocol'] != protocol:
                    raise ValueError(f'{held}: comparison uses different methods')
                continue
            files = cache['files']
            if any(sha(Path(p)) != cache['cache_sha256'][s] for s, p in files.items()):
                raise ValueError(f'{held}: source score matrices changed')
            fold = ContentFold(inputs, held, trials, tracks)
            fold.device = device
            forward = RefitForward(fold, acoustic)
            scratch, mean, basis, initial, _ = strong_scratch(held, fold, base['details'][held]['final_ensemble'])
            reference = Reference(inputs, held, trials, tracks, metadata, spec[held], device)

            def prepare(rows, s):
                d = Search(forward, reference, scratch, fold, mean, basis, initial,
                           rows, files[s], held if s == 'test' else s)
                return Compare(d, gate)

            valid = [prepare([(s, t, words[s, t]) for s, t in fold.validation if s == name], name)
                     for name in fold.split_counts]
            choices, winner = select(valid, current)
            if not np.allclose(choices['current']['validation'], previous['validation'], rtol=0, atol=1e-6):
                raise ValueError(f'{held}: previous validation not reproduced')
            print(f'{held}: selected {winner} {choices[winner]}', flush=True)
            del valid
            clear_device_cache()
            test = prepare(fold.test, 'test')
            participants = [inputs.roster[i] for i in test.data.people]
            scores = {k: test.rate(Setting(**v['setting']), True) for k, v in choices.items()}
            prior = np.asarray([[original['test']['selected'][p][m] for m in BANK_METRICS] for p in participants])
            if not np.allclose(scores['current'], prior, rtol=0, atol=1e-6):
                raise ValueError(f'{held}: previous test results not reproduced')
            scores['selected'] = scores[winner]
            fixed = {k: test.rate(Setting(k, current.weight), True) for k in VIEWS}
            alone = {k: test.data.measure(test.evidence[k], extra=True, independent=True) for k in VIEWS}
            shift = {k: test.data.measure(test.data.table(k, True), extra=True, independent=True) for k in VIEWS}
            t = np.array([j for _, j, _ in fold.test])
            min_distance = float(np.min(abs(t - np.roll(t, len(t) // 2))) / RATE)
            if min_distance < 30:
                raise ValueError(f'{held}: displaced control lies too close to target')

            def packed(measures):
                return {k: {p: dict(zip(BANK_METRICS, map(float, v), strict=True))
                            for p, v in zip(participants, a, strict=True)} for k, a in measures.items()}

            publish_json(path, {'protocol': protocol, 'windows': len(fold.test), 'selected': winner,
                                'settings': choices, 'test': packed(scores), 'fixed': packed(fixed),
                                'independent': packed(alone), 'control': packed(shift),
                                'minimum_shift_s': min_distance})
            print(f'{held}: test '
                  f'{ {k: (100 * a.mean(0)[:2]).round(3).tolist() for k,a in scores.items()} }', flush=True)
            del test, forward, reference, scratch
            clear_device_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held', choices=BIRCH_TRAIN, default=list(BIRCH_TRAIN), nargs='+')
    run(parser.parse_args().held)
