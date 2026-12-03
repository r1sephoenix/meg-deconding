"""Combine aligned canonical-correlation and temporally refitted audio-to-MEG scores."""

from study_paths import clear_device_cache

import argparse
from dataclasses import asdict, dataclass
import fcntl
from pathlib import Path

import numpy as np
import torch

from brainmagick_content import ContentFold, source_trials
from brainmagick_dual_window import align_metadata
from brainmagick_mps import RATE, Inputs, publish_json, read_json, run_lock_path
from brainmagick_retrieval_refinement import OUT as REFINEMENT
from brainmagick_segment_match import MANIFEST
from brainmagick_temporal_verifier import strong_scratch
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN
from meg_forward_architectures import LOOKBACK, OUT as CCA, cc_audio, cc_fit, innovation_at, overlap_views, window_vector
from meg_forward_retrieval import BANK_METRICS, Search, grids
from meg_forward_retrieval_mix import OUT as MIX, margin
from meg_forward_temporal_noise import ORDER, contiguous, whiten_time
from meg_forward_temporal_refit import OUT as REFIT, RefitForward, normal_observation
from meg_scratch_encoder import Reference
from meg_scratch_temporal_alternatives import OUT as ARCHITECTURE
from retest_lexical_mtrf import acoustic_features
from retest_phone_qc import SOURCE, sha


OUT = CCA / 'fusion'
TOTAL_WEIGHTS = (.24, .30, .36, .42, .50, .60)
CCA_FRACTIONS = (.20, .35, .50, .65, .80)
METHODS = ('constant', 'confidence')
EXTRA = ('fixed', *METHODS, 'fusion', 'selection_with_fallback')
COMPLEMENTARITY = ('cca_only_correct', 'linear_only_correct', 'either_correct')


class FusionForward(RefitForward):
    def __init__(self, fold, audio, refit_view):
        super().__init__(fold, audio)
        self.selected_refit = refit_view
        grid = grids(fold)
        x = np.concatenate([self.design.design(s, t) for s, t in grid.items()])
        x = torch.as_tensor(x - self.xmean, device=self.device)
        ticks = torch.as_tensor(contiguous(grid, ORDER + LOOKBACK), device=self.device)
        xx, root = cc_audio(x[ticks])
        self.cca = []
        for p, ((_, spatial), (ar, sd)) in enumerate(zip(self.trf['shared'], self.filters['shared'], strict=True)):
            signal = normal_observation(self, grid, p) @ spatial
            lags = torch.cat([innovation_at(signal, ticks - lag, ar, sd)
                              for lag in range(LOOKBACK + 1)], dim=-1)
            self.cca.append(cc_fit(xx, root, lags))
        print(f'{fold.held}: both component models fitted', flush=True)

    @torch.inference_mode()
    def scores(self, rows, control, people, index):
        frames = self.candidates(rows)
        out = {'refit': [], 'cca': []}
        for p in people:
            w, spatial, ar, sd = self.views[self.selected_refit][p]
            real = self.source_window(rows, p) @ spatial
            other = self.source_window(control, p) @ spatial
            linear = window_vector(whiten_time(frames @ w, ar, sd))[index]
            out['refit'].append((window_vector(whiten_time(real, ar, sd)) @ linear.T,
                                 window_vector(whiten_time(other, ar, sd)) @ linear.T))
            cc_ar, cc_sd = self.filters['shared'][p]
            by_sound, by_meg = self.cca[p]
            audio = window_vector(frames[:, ORDER + LOOKBACK:] @ by_sound)[index]
            brain, null = (window_vector(overlap_views(whiten_time(z, cc_ar, cc_sd)) @ by_meg)
                           for z in (real, other))
            out['cca'].append((brain @ audio.T, null @ audio.T))
        return {k: tuple(torch.stack(s) for s in zip(*v, strict=True)) for k, v in out.items()}


@dataclass(frozen=True)
class Mix:
    linear: float
    cca: float
    method: str = 'constant'


class FoldScores:
    def __init__(self, reader, gate):
        self.reader = reader
        self.gate = 1.
        if gate == 'uncertainty':
            between = margin(reader.data, reader.base, reader.pool.temperature, reader.pool.count)
            self.gate = .65 + .70 * torch.sigmoid((.85 - between) / .5)
        elif gate != 'constant':
            raise ValueError(f'Unsupported reference weighting rule {gate}')
        self.linear = reader.table('refit')
        self.cca = reader.table('cca')
        a = margin(reader.data, self.linear, .55, 1.)
        b = margin(reader.data, self.cca, .55, 1.)
        self.preference = .15 * torch.tanh((b - a) / .50)

    def evidence(self, mix, displaced=None):
        a = self.reader.table('refit', True) if displaced == 'refit' else self.linear
        b = self.reader.table('cca', True) if displaced == 'cca' else self.cca
        if mix.method == 'confidence':
            shift = (mix.linear + mix.cca) * self.preference
            return self.gate * ((mix.linear - shift) * a + (mix.cca + shift) * b)
        return self.gate * (mix.linear * a + mix.cca * b)

    def measure(self, mix, extras=False, displaced=None):
        if not displaced and not mix.cca:
            return self.reader.measure(self.gate * self.linear, mix.linear, extras)
        if not displaced and not mix.linear:
            return self.reader.measure(self.gate * self.cca, mix.cca, extras)
        return self.reader.measure(self.evidence(mix, displaced), 1., extras)

    def complementary(self, refit, cca):
        score = tuple(self.reader.ranks(self.reader.base + self.reader.spread * self.evidence(rule))[..., 0]
                      for rule in (refit, cca))
        a, b = ((answer == self.reader.data.true_form).cpu().numpy() for answer in score)
        w = self.reader.data.weights
        return np.column_stack(((b & ~a) @ w, (a & ~b) @ w, (a | b) @ w))


def option_key(record):
    return tuple(round(q, 10) for q in record['scores'])


def choose(validation, refit, cca):
    baseline = np.stack([v.measure(refit).mean(0) for v in validation])
    individual = np.stack([v.measure(cca).mean(0) for v in validation])

    def check(mix):
        scores = np.stack([v.measure(mix).mean(0) for v in validation])
        n = int(np.count_nonzero((scores - baseline)[:, 0] > 1e-10))
        return {'mix': asdict(mix), 'scores': scores.mean(0).tolist(), 'wins': n}

    frozen = check(Mix(refit.linear / 2, cca.cca / 2))
    grid = {method: [check(Mix(w * (1 - a), w * a, method))
                     for w in TOTAL_WEIGHTS for a in CCA_FRACTIONS]
            for method in METHODS}
    options = {method: max(choices, key=option_key) for method, choices in grid.items()}
    winner = max(options, key=lambda k: option_key(options[k]))
    primary = options[winner]
    candidate = {'mix': asdict(refit), 'scores': baseline.mean(0).tolist(), 'wins': 0}
    safe_pool = [r for family in grid.values() for r in family if r['wins'] >= 2]
    supported = max([candidate, *safe_pool], key=option_key)
    return {'refit': candidate, 'cca': {'mix': asdict(cca), 'scores': individual.mean(0).tolist()},
            'fixed': frozen, **options, 'fusion': primary, 'selection_with_fallback': supported}, winner


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials, tracks, _, annotations, phones = source_trials(inputs)
    meta = align_metadata(trials)
    words = {(s, t): w for group in trials.values() for s, t, w in group}
    old_arch = read_json(ARCHITECTURE / 'summary.json')
    configs = read_json(MANIFEST)['late_audio']
    waves = {s: sha(SOURCE[s]) for s in inputs.audio}
    acoustic = {s: acoustic_features(SOURCE[s], np.arange(len(a)) / RATE) for s, a in inputs.audio.items()}
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for held in stories:
            cache = read_json(REFINEMENT / held / 'cache.json')
            old = cache['protocol']['source']['source']
            if (old['input'] != inputs.fingerprint or old['annotations'] != annotations
                    or old['phone_files'] != phones):
                raise ValueError(f'{held}: the benchmark inputs changed')
            p1, p2 = REFIT / held / 'comparison.json', CCA / held / 'comparison.json'
            prior, canonical = read_json(p1), read_json(p2)
            if prior['protocol']['audio'] != waves or canonical['protocol']['audio'] != waves:
                raise ValueError(f'{held}: the source audio files changed')
            gate_source = MIX / held / 'comparison.json'
            gate_data = read_json(gate_source)
            gate = gate_data['settings'][gate_data['choice']]['setting']['gate']
            lin, cc = prior['settings']['refit'], canonical['settings']['cca']
            view = lin['setting']['mode']
            if not view.startswith('refit') or cc['setting']['mode'] != 'cca':
                raise ValueError(f'{held}: could not recover the two selected branches')
            refit, cca = Mix(lin['setting']['weight'], 0.), Mix(0., cc['setting']['weight'])
            protocol = {'code': sha(Path(__file__)), 'linear': sha(p1), 'cca': sha(p2),
                        'gate': sha(gate_source), 'cache': cache['cache_sha256']}
            work = OUT / held
            work.mkdir(exist_ok=True)
            path = work / 'comparison.json'
            if path.exists():
                if read_json(path)['protocol'] != protocol:
                    raise ValueError(f'{held}: a different fusion comparison already exists')
                continue
            files = cache['files']
            if any(sha(Path(p)) != cache['cache_sha256'][s] for s, p in files.items()):
                raise ValueError(f'{held}: archived candidate score files changed')
            fold = ContentFold(inputs, held, trials, tracks)
            fold.device = device
            forward = FusionForward(fold, acoustic, view)
            scratch, mean, basis, setup, _ = strong_scratch(held, fold, old_arch['details'][held]['final_ensemble'])
            reference = Reference(inputs, held, trials, tracks, meta, configs[held], device)

            def prepare(rows, s):
                return FoldScores(Search(forward, reference, scratch, fold, mean, basis, setup,
                                         rows, files[s], held if s == 'test' else s), gate)

            valid = [prepare([(s, t, words[s, t]) for s, t in fold.validation if s == name], name)
                     for name in fold.split_counts]
            selection, winner = choose(valid, refit, cca)
            for k, source in (('refit', lin), ('cca', cc)):
                if not np.allclose(selection[k]['scores'], source['validation'], atol=1e-6, rtol=0):
                    raise ValueError(f'{held}: original {k} validation results differ')
            print(f'{held}: validation chose {winner}, {selection["fusion"]}', flush=True)
            del valid
            clear_device_cache()
            test = prepare(fold.test, 'test')
            roster = [inputs.roster[int(p)] for p in test.reader.people]
            result = {k: test.measure(Mix(**r['mix']), True) for k, r in selection.items()}
            for k, known in (('refit', prior), ('cca', canonical)):
                wanted = np.array([[known['test'][k][p][m] for m in BANK_METRICS] for p in roster])
                if not np.allclose(result[k], wanted, atol=1e-6, rtol=0):
                    raise ValueError(f'{held}: original held-out {k} results differ')
            t = np.array([t for _, t, _ in fold.test])
            gap = float(np.min(abs(t - np.roll(t, len(t) // 2))) / RATE)
            if gap < 30:
                raise ValueError(f'{held}: displaced control too close to the matched window')
            joint = Mix(**selection['fusion']['mix'])
            controls = {k: test.measure(joint, True, k) for k in ('refit', 'cca')}
            diag = test.complementary(refit, cca)

            def pack(sets, metrics):
                return {k: {p: dict(zip(metrics, map(float, w), strict=True))
                            for p, w in zip(roster, v, strict=True)} for k, v in sets.items()}

            publish_json(path, {'protocol': protocol, 'windows': len(t), 'choice': winner,
                                'settings': selection, 'test': pack(result, BANK_METRICS),
                                'control': pack(controls, BANK_METRICS),
                                'complementarity': pack({'separate': diag}, COMPLEMENTARITY)['separate'],
                                'minimum_shift_s': gap})
            print(f'{held}: held top 1 / top 10 '
                  f'{ {k: (100 * a.mean(0)[:2]).round(3).tolist() for k,a in result.items()} }', flush=True)
            del test, reference, scratch, forward
            clear_device_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held', choices=BIRCH_TRAIN, default=list(BIRCH_TRAIN), nargs='+')
    run(parser.parse_args().held)
