"""Learn a common response space across listeners, with one-listener retrieval at test."""

from study_paths import clear_device_cache

import argparse
from dataclasses import asdict, dataclass
import fcntl
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
import torch

from brainmagick_content import ContentFold, source_trials
from brainmagick_dual_window import align_metadata
from brainmagick_mps import RATE, Inputs, publish_json, read_json, run_lock_path
from brainmagick_retrieval_refinement import OUT as REFINEMENT
from brainmagick_segment_match import MANIFEST
from brainmagick_temporal_verifier import strong_scratch
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN
from meg_forward_architectures import LOOKBACK, innovation_at, overlap_views, window_vector
from meg_forward_fusion import OUT as FUSION, Mix, option_key
from meg_forward_fusion_multiband import OUT as MULTIBAND, Compare as BandCompare, MultibandForward, Rule as BandRule
from meg_forward_retrieval import BANK_METRICS, Search, grids
from meg_forward_retrieval_mix import OUT as MIX
from meg_forward_temporal_noise import ORDER, contiguous, whiten_time
from meg_forward_temporal_refit import OUT as REFIT, normal_observation
from meg_scratch_encoder import Reference
from meg_scratch_temporal_alternatives import OUT as ARCHITECTURE
from retest_lexical_mtrf import acoustic_features
from retest_phone_qc import SOURCE, sha


OUT = MULTIBAND / 'shared_response'
SEED = 281209
LATENT, ITERATIONS = 32, 18
VIEWS = {'listeners': 0., 'audio': .24}
KEEP_OLD = (.50, .75, 1.)
NEW_WEIGHT = (.08, .15, .24, .34, .46)


def whiten_view(x, ridge):
    centered = x - x.mean(0, keepdim=True)
    cov = (centered.T @ centered / len(x)).cpu().numpy().astype(np.float64)
    root = np.linalg.cholesky(cov + ridge * np.trace(cov) / len(cov) * np.eye(len(cov)))
    transform = solve_triangular(root.T, np.eye(len(cov)), lower=False)
    transform = torch.as_tensor(transform, dtype=x.dtype, device=x.device)
    return centered @ transform / len(x) ** .5, transform


def columns(z):
    g = (z.T @ z).cpu().numpy().astype(np.float64)
    root = np.linalg.cholesky((g + g.T) / 2)
    inverse = solve_triangular(root.T, np.eye(len(g)), lower=False)
    result = z @ torch.as_tensor(inverse, device=z.device, dtype=z.dtype)
    return result


def fit_shared_space(brain, audio, seed, sound_weight, listeners):
    """Block iteration for the leading time directions of a weighted sum of projections."""
    u = seed
    for _ in range(ITERATIONS):
        step = (1 - sound_weight) * (brain @ (brain.T @ u)) / listeners
        if sound_weight:
            step = step + sound_weight * (audio @ (audio.T @ u))
        u = columns(step)
    strength = ((1 - sound_weight) * (brain.T @ u).square().sum() / listeners
                + sound_weight * (audio.T @ u).square().sum())
    err = (u.T @ u - torch.eye(u.shape[1], device=u.device)).abs().amax().item()
    if not np.isfinite(strength.item()) or err > 3e-3:
        raise FloatingPointError('The common response fit lost orthogonality')
    return u, float(strength.item() / u.shape[1])


class SharedResponse(MultibandForward):
    def __init__(self, fold, audio, view):
        super().__init__(fold, audio, view)
        grid = grids(fold)
        x = np.concatenate([self.design.design(s, t) for s, t in grid.items()])
        x = torch.as_tensor(x - self.xmean, device=self.device)
        ticks = torch.as_tensor(contiguous(grid, ORDER + LOOKBACK), device=self.device)
        z_audio, x_whiten = whiten_view(x[ticks], .19)
        brain_views, y_whiten = [], []
        for p, ((_, projection), (ar, std)) in enumerate(zip(
            self.trf['shared'], self.filters['shared'], strict=True
        )):
            y = normal_observation(self, grid, p) @ projection
            lags = torch.cat([innovation_at(y, ticks - i, ar, std) for i in range(LOOKBACK + 1)], dim=-1)
            whitened, transform = whiten_view(lags, .16)
            brain_views.append(whitened)
            y_whiten.append(transform)
        brain = torch.cat(brain_views, dim=1)
        rng = np.random.default_rng(SEED)
        r = rng.standard_normal((brain.shape[1], LATENT), dtype=np.float32)
        seed = columns(brain @ torch.as_tensor(r, device=self.device))
        self.response_sound, self.response_meg, self.training_projection = {}, {}, {}
        for mode, weight in VIEWS.items():
            latent, strength = fit_shared_space(brain, z_audio, seed, weight, len(brain_views))
            self.response_sound[mode] = x_whiten @ (z_audio.T @ latent)
            self.response_meg[mode] = [a @ (b.T @ latent) for a, b in zip(y_whiten, brain_views, strict=True)]
            self.training_projection[mode] = strength
        print(f'{fold.held}: common response learned from {len(brain_views)} listeners and {len(ticks)} training frames',
              flush=True)

    @torch.inference_mode()
    def scores(self, rows, controls, people, index):
        products = super().scores(rows, controls, people, index)
        x = self.candidates(rows)[:, ORDER + LOOKBACK:]
        additions = {k: [] for k in VIEWS}
        templates = {k: window_vector(x @ w)[index] for k, w in self.response_sound.items()}
        for p in people:
            _, spatial = self.trf['shared'][p]
            ar, std = self.filters['shared'][p]
            def view(windows):
                y = self.source_window(windows, p) @ spatial
                return overlap_views(whiten_time(y, ar, std))

            a, b = view(rows), view(controls)
            for mode, matrices in self.response_meg.items():
                target = templates[mode]
                transform = matrices[p]
                additions[mode].append((window_vector(a @ transform) @ target.T,
                                        window_vector(b @ transform) @ target.T))
        for k, values in additions.items():
            products[k] = tuple(torch.stack(v) for v in zip(*values, strict=True))
        return products


@dataclass(frozen=True)
class Rule:
    mode: str
    keep_old: float
    weight: float


BASE = Rule('current', 1., 0.)


class Comparison:
    def __init__(self, reader, gate, mix, settings):
        self.reader = reader
        self.previous = BandCompare(reader, gate, mix)
        self.settings = settings
        bands = sum(a * b for a, b in zip(settings.weights, self.previous.bands, strict=True) if a)
        self.fixed = (1 - settings.contribution) * self.previous.original + settings.contribution * bands
        self.new = {k: reader.table(k) for k in VIEWS}

    def accuracy(self, rule, extra=False):
        if not rule.weight:
            return self.previous.measure(self.settings, extra)
        evidence = rule.keep_old * self.fixed + rule.weight * self.previous.reference.gate * self.new[rule.mode]
        return self.reader.measure(evidence, 1., extra)

    def independent(self, mode, displaced=False):
        table = self.reader.table(mode, True) if displaced else self.new[mode]
        return self.reader.measure(table, extra=True, independent=True)


def select(validation):
    before = np.stack([v.accuracy(BASE).mean(0) for v in validation])
    existing = {'rule': asdict(BASE), 'scores': before.mean(0).tolist(), 'wins': 0}
    trials, result = {}, {'current': existing}
    for mode in VIEWS:
        candidates = []
        for take in KEEP_OLD:
            for amount in NEW_WEIGHT:
                cfg = Rule(mode, take, amount)
                values = np.stack([v.accuracy(cfg).mean(0) for v in validation])
                wins = int(np.count_nonzero(values[:, 0] - before[:, 0] > 1e-10))
                candidates.append({'rule': asdict(cfg), 'scores': values.mean(0).tolist(), 'wins': wins})
        trials[mode] = candidates
        result[mode] = max([existing, *(p for p in candidates if p['wins'] >= 2)], key=option_key)
    best = max(result, key=lambda k: option_key(result[k]))
    return result, trials, best


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials, tracks, _, annotations, phones = source_trials(inputs)
    meta = align_metadata(trials)
    forms = {(s, t): w for group in trials.values() for s, t, w in group}
    architecture = read_json(ARCHITECTURE / 'summary.json')
    configs = read_json(MANIFEST)['late_audio']
    waves = {s: sha(SOURCE[s]) for s in inputs.audio}
    audio = {s: acoustic_features(SOURCE[s], np.arange(len(a)) / RATE) for s, a in inputs.audio.items()}
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for held in stories:
            cache = read_json(REFINEMENT / held / 'cache.json')
            source = cache['protocol']['source']['source']
            if source['input'] != inputs.fingerprint or source['annotations'] != annotations or source['phone_files'] != phones:
                raise ValueError(f'{held}: benchmark inputs differ')
            paths = {k: p / held / 'comparison.json' for k, p in
                     (('frequency', MULTIBAND), ('fusion', FUSION), ('linear', REFIT), ('gate', MIX))}
            original, fusion, linear, gates = (read_json(paths[k]) for k in ('frequency', 'fusion', 'linear', 'gate'))
            if (linear['protocol']['audio'] != waves or original['protocol']['estimate'] != sha(paths['fusion'])
                    or original['protocol']['linear'] != sha(paths['linear'])):
                raise ValueError(f'{held}: original models changed')
            gate = gates['settings'][gates['choice']]['setting']['gate']
            mix = Mix(**fusion['settings']['fusion']['mix'])
            parent = BandRule(**original['selection']['forced']['rule'])
            protocol = {'code': sha(Path(__file__)), 'settings': {k: sha(p) for k, p in paths.items()},
                        'cache': cache['cache_sha256']}
            work = OUT / held
            work.mkdir(exist_ok=True)
            path = work / 'comparison.json'
            if path.exists():
                if read_json(path)['protocol'] != protocol:
                    raise ValueError(f'{held}: a different shared model was already evaluated')
                continue
            files = cache['files']
            if any(sha(Path(p)) != cache['cache_sha256'][s] for s, p in files.items()):
                raise ValueError(f'{held}: archived score files changed')
            fold = ContentFold(inputs, held, trials, tracks)
            fold.device = device
            model = SharedResponse(fold, audio, linear['settings']['refit']['setting']['mode'])
            key = architecture['details'][held]['final_ensemble']
            scratch, mean, basis, pars, _ = strong_scratch(held, fold, key)
            ref = Reference(inputs, held, trials, tracks, meta, configs[held], device)

            def prepare(rows, s):
                data = Search(model, ref, scratch, fold, mean, basis, pars, rows, files[s],
                              held if s == 'test' else s)
                return Comparison(data, gate, mix, parent)

            validation = [prepare([(s, t, forms[s, t]) for s, t in fold.validation if s == name], name)
                          for name in fold.split_counts]
            result, grid, choice = select(validation)
            if not np.allclose(result['current']['scores'], original['selection']['forced']['scores'],
                               rtol=0, atol=1e-6):
                raise ValueError(f'{held}: current 58.81% comparison differs on validation')
            print(f'{held}: validation choice {choice} {result[choice]}', flush=True)
            del validation
            clear_device_cache()
            test = prepare(fold.test, 'test')
            people = [inputs.roster[p] for p in test.reader.people]
            values = {k: test.accuracy(Rule(**o['rule']), True) for k, o in result.items()}
            values['selected'] = values[choice]
            expected = np.array([[original['test']['forced'][p][m] for m in BANK_METRICS] for p in people])
            if not np.allclose(expected, values['current'], rtol=0, atol=1e-6):
                raise ValueError(f'{held}: original held-out scores did not reproduce')
            fixed = {k: test.accuracy(Rule(k, .75, .24), True) for k in VIEWS}
            alone = {k: test.independent(k) for k in VIEWS}
            control = {k: test.independent(k, True) for k in VIEWS}
            t = np.array([t for _, t, _ in fold.test])
            gap = float(np.min(abs(t - np.roll(t, len(t) // 2))) / RATE)
            if gap < 30:
                raise ValueError(f'{held}: displaced windows too close')

            def pack(rows):
                return {k: {p: dict(zip(BANK_METRICS, map(float, r), strict=True))
                            for p, r in zip(people, a, strict=True)} for k, a in rows.items()}

            publish_json(path, {'protocol': protocol, 'windows': len(fold.test), 'choice': choice,
                                'settings': result, 'validation_grid': grid, 'test': pack(values),
                                'fixed': pack(fixed), 'independent': pack(alone), 'control': pack(control),
                                'training_projection': model.training_projection, 'minimum_shift_s': gap})
            print(f'{held}: new model top 1 / top 10 '
                  f'{ {k: (100 * a.mean(0)[:2]).round(3).tolist() for k, a in values.items()} }; '
                  f'standalone { {k: (100 * a.mean(0)[:2]).round(3).tolist() for k,a in alone.items()} }',
                  flush=True)
            del test, model, scratch, ref
            clear_device_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held', nargs='+', choices=BIRCH_TRAIN, default=list(BIRCH_TRAIN))
    run(parser.parse_args().held)
