"""Score separate temporal frequency bands before combining the MEG retrieval branches."""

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
from brainmagick_segment_match import MANIFEST
from brainmagick_temporal_verifier import strong_scratch
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN
from meg_forward_architectures import LOOKBACK, overlap_views, window_vector
from meg_forward_fusion import OUT as FUSION, FoldScores, FusionForward, Mix, option_key
from meg_forward_retrieval import BANK_METRICS, STEP, Search
from meg_forward_retrieval_mix import OUT as MIX
from meg_forward_temporal_noise import ORDER, whiten_time
from meg_forward_temporal_refit import OUT as REFIT
from meg_scratch_encoder import Reference
from meg_scratch_temporal_alternatives import OUT as ARCHITECTURE
from retest_lexical_mtrf import acoustic_features
from retest_phone_qc import SOURCE, sha


OUT = FUSION / 'multiband'
BANDS = (('slow', 0., 3.), ('middle', 3., 7.), ('fast', 7., 15.))
MODES = ('refit', 'cca')
WEIGHTS = ((1/3, 1/3, 1/3), (.55, .30, .15), (.15, .65, .20), (.15, .30, .55),
           (0., .55, .45), (.10, .45, .45))
CONTRIBUTIONS = (.25, .5, .75, 1.)


def cosine_bands(length, reference):
    frequency = np.arange(1, length)
    hz = frequency * (RATE / STEP) / (2 * length)
    t = np.arange(length)
    return {
        name: torch.as_tensor(
            np.cos(np.pi / length * frequency[(a <= hz) & (hz < b), None] * (t[None] + .5))
            * (2 / length) ** .5,
            dtype=reference.dtype, device=reference.device,
        )
        for name, a, b in BANDS
    }


class MultibandForward(FusionForward):
    @torch.inference_mode()
    def scores(self, rows, control, people, index):
        features = self.candidates(rows)
        spectra = {'refit': cosine_bands(features.shape[1] - ORDER, features),
                   'cca': cosine_bands(features.shape[1] - ORDER - LOOKBACK, features)}
        groups = [*MODES, *(f'{mode}_{name}' for mode in MODES for name, _, _ in BANDS)]
        all_scores = {k: [] for k in groups}

        def score(mode, observed, stimulus, null):
            template = window_vector(stimulus)[index]
            all_scores[mode].append((window_vector(observed) @ template.T,
                                     window_vector(null) @ template.T))
            for band, cos in spectra[mode].items():
                ref = F.normalize((cos @ stimulus).flatten(1), dim=1)[index]
                actual = F.normalize((cos @ observed).flatten(1), dim=1)
                control = F.normalize((cos @ null).flatten(1), dim=1)
                all_scores[f'{mode}_{band}'].append((actual @ ref.T, control @ ref.T))

        for p in people:
            enc, spatial, ar, sd = self.views[self.selected_refit][p]
            actual = self.source_window(rows, p) @ spatial
            null = self.source_window(control, p) @ spatial
            a, b, c = (whiten_time(v, ar, sd) for v in (actual, features @ enc, null))
            score('refit', a, b, c)
            cc_ar, cc_sd = self.filters['shared'][p]
            audio, meg = self.cca[p]
            valid, wrong = (overlap_views(whiten_time(z, cc_ar, cc_sd)) @ meg for z in (actual, null))
            score('cca', valid, features[:, ORDER + LOOKBACK:] @ audio, wrong)
        return {k: tuple(torch.stack(v) for v in zip(*scores, strict=True)) for k, scores in all_scores.items()}


@dataclass(frozen=True)
class Rule:
    contribution: float
    weights: tuple


BASE = Rule(0., (0., 0., 0.))


class Compare:
    def __init__(self, reader, old_gate, old_mix):
        self.reader = reader
        self.reference = FoldScores(reader, old_gate)
        self.mix = old_mix
        self.original = self.reference.evidence(old_mix)
        shift = ((old_mix.linear + old_mix.cca) * self.reference.preference
                 if old_mix.method == 'confidence' else 0.)
        self.bands = tuple(
            self.reference.gate * (
                (old_mix.linear - shift) * reader.table(f'refit_{band}')
                + (old_mix.cca + shift) * reader.table(f'cca_{band}'))
            for band, _, _ in BANDS
        )

    def measure(self, rule, extra=False):
        if rule.contribution == 0.:
            return self.reference.measure(self.mix, extra)
        branch = sum(w * s for w, s in zip(rule.weights, self.bands, strict=True) if w)
        score = (1 - rule.contribution) * self.original + rule.contribution * branch
        return self.reader.measure(score, 1., extra)


def choose(validation):
    before = np.stack([v.measure(BASE).mean(0) for v in validation])
    base = {'rule': asdict(BASE), 'scores': before.mean(0).tolist(), 'wins': 0}
    cases = []
    for w in WEIGHTS:
        for ratio in CONTRIBUTIONS:
            rule = Rule(ratio, w)
            a = np.stack([v.measure(rule).mean(0) for v in validation])
            wins = int(np.count_nonzero(a[:, 0] - before[:, 0] > 1e-10))
            cases.append({'rule': asdict(rule), 'scores': a.mean(0).tolist(), 'wins': wins})
    options = {'incumbent': base, 'forced': max(cases, key=option_key),
               'selected': max([base, *(r for r in cases if r['wins'] >= 2)], key=option_key)}
    return options, cases


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials, tracks, _, annotation, phones = source_trials(inputs)
    mark = align_metadata(trials)
    words = {(s, t): w for group in trials.values() for s, t, w in group}
    old = read_json(ARCHITECTURE / 'summary.json')
    configs = read_json(MANIFEST)['late_audio']
    waves = {s: sha(SOURCE[s]) for s in inputs.audio}
    acoustic = {s: acoustic_features(SOURCE[s], np.arange(len(a)) / RATE) for s, a in inputs.audio.items()}
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for held in stories:
            cache = read_json(REFINEMENT / held / 'cache.json')
            version = cache['protocol']['source']['source']
            if version['input'] != inputs.fingerprint or version['annotations'] != annotation or version['phone_files'] != phones:
                raise ValueError(f'{held}: input metadata changed')
            fusion_path, refit_path, mix_path = (p / held / 'comparison.json' for p in (FUSION, REFIT, MIX))
            saved, refit, before = (read_json(p) for p in (fusion_path, refit_path, mix_path))
            if refit['protocol']['audio'] != waves or saved['protocol']['gate'] != sha(mix_path):
                raise ValueError(f'{held}: sources for sound or weights changed')
            gate = before['settings'][before['choice']]['setting']['gate']
            mix = Mix(**saved['settings']['fusion']['mix'])
            protocol = {'code': sha(Path(__file__)), 'estimate': sha(fusion_path),
                        'linear': sha(refit_path), 'cache': cache['cache_sha256']}
            work = OUT / held
            work.mkdir(exist_ok=True)
            path = work / 'comparison.json'
            if path.exists():
                if read_json(path)['protocol'] != protocol:
                    raise ValueError(f'{held}: previous frequency comparison differs')
                continue
            files = cache['files']
            if any(sha(Path(f)) != cache['cache_sha256'][s] for s, f in files.items()):
                raise ValueError(f'{held}: archived ranking changed')
            fold = ContentFold(inputs, held, trials, tracks)
            fold.device = device
            forward = MultibandForward(fold, acoustic, refit['settings']['refit']['setting']['mode'])
            scratch, mean, basis, settings, _ = strong_scratch(held, fold, old['details'][held]['final_ensemble'])
            reference = Reference(inputs, held, trials, tracks, mark, configs[held], device)

            def prepare(rows, story):
                data = Search(forward, reference, scratch, fold, mean, basis, settings, rows,
                              files[story], held if story == 'test' else story)
                return Compare(data, gate, mix)

            validation = [prepare([(s, t, words[s, t]) for s, t in fold.validation if s == name], name)
                          for name in fold.split_counts]
            choices, grid = choose(validation)
            if not np.allclose(choices['incumbent']['scores'], saved['settings']['fusion']['scores'], rtol=0, atol=1e-6):
                raise ValueError(f'{held}: validation comparator did not reproduce')
            print(f'{held}: temporal bands {choices["selected"]}', flush=True)
            del validation
            clear_device_cache()
            test = prepare(fold.test, 'test')
            participants = [inputs.roster[i] for i in test.reader.people]
            results = {k: test.measure(Rule(**v['rule']), True) for k, v in choices.items()}
            baseline = np.array([[saved['test']['fusion'][p][m] for m in BANK_METRICS] for p in participants])
            if not np.allclose(results['incumbent'], baseline, atol=1e-6, rtol=0):
                raise ValueError(f'{held}: held-out comparator did not reproduce')
            values = {k: {p: dict(zip(BANK_METRICS, map(float, row), strict=True))
                          for p, row in zip(participants, data, strict=True)} for k, data in results.items()}
            publish_json(path, {'protocol': protocol, 'windows': len(fold.test), 'test': values,
                                'selection': choices, 'validation_grid': grid})
            print(f'{held}: held top 1 / top 10 '
                  f'{ {k: (100 * v.mean(0)[:2]).round(3).tolist() for k, v in results.items()} }', flush=True)
            del test, scratch, reference, forward
            clear_device_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held', choices=BIRCH_TRAIN, default=list(BIRCH_TRAIN), nargs='+')
    run(parser.parse_args().held)
