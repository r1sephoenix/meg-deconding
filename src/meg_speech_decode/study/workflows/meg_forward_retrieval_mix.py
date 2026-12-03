"""Expand forward-model weights on training-story validation only."""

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
from brainmagick_segment_match import MANIFEST, metric
from brainmagick_temporal_verifier import strong_scratch
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN
from meg_forward_retrieval import BANK_METRICS, MODES, OUT as FIRST, Forward, Search
from meg_scratch_encoder import Reference
from meg_scratch_temporal_alternatives import OUT as ARCHITECTURE
from retest_lexical_mtrf import acoustic_features
from retest_phone_qc import SOURCE, sha


OUT = FIRST / 'expanded_mix'
WEIGHTS = (.25, .40, .55, .70, .90, 1.10)
VARIANTS = ('constant', 'uncertainty', 'relative')
STRONG = ('whitened', 'shared', 'error', 'average')


@dataclass(frozen=True)
class Setting:
    mode: str
    weight: float
    gate: str = 'constant'


def margin(data, table, temperature, count):
    rank = data.word.probabilities(table, temperature) * (-count * data.word.log_count).exp()
    top = rank.topk(2, dim=-1).values.clamp_min(1e-30).log()
    return (top[..., :1] - top[..., 1:]).clamp(0., 8.)


class Prepared:
    def __init__(self, readout):
        self.readout = readout
        self.tables = {k: readout.table(k) for k in MODES}
        self.tables['average'] = (self.tables['shared'] + self.tables['error']) / 2
        data, original = readout.data, readout.pool
        previous = margin(data, readout.base, original.temperature, original.count)
        self.uncertainty = .65 + .70 * torch.sigmoid((.85 - previous) / .5)
        self.relatives = {}
        for mode in STRONG:
            confidence = margin(data, self.tables[mode], .55, 1.)
            self.relatives[mode] = .75 + .50 * torch.sigmoid((confidence - previous) / .65)

    def score(self, settings, extra=False):
        if not settings.weight:
            return self.readout.measure(extra=extra)
        scores = self.tables[settings.mode]
        if settings.gate == 'uncertainty':
            scores = scores * self.uncertainty
        if settings.gate == 'relative':
            scores = scores * self.relatives[settings.mode]
        return self.readout.measure(scores, settings.weight, extra)


def try_weights(validation, incumbent):
    reference = np.stack([p.score(incumbent).mean(0) for p in validation])
    base = {'setting': asdict(incumbent), 'validation': reference.mean(0).tolist(), 'improved': 0}
    tested = {'first': base}
    for gate in VARIANTS:
        candidates = [base]
        for mode in STRONG:
            for weight in WEIGHTS:
                setup = Setting(mode, weight, gate)
                val = np.stack([p.score(setup).mean(0) for p in validation])
                improved = int(np.count_nonzero((val - reference).mean(1) > 1e-10))
                if improved >= 2:
                    candidates.append({'setting': asdict(setup), 'validation': val.mean(0).tolist(),
                                       'improved': improved})
        tested[gate] = max(candidates, key=lambda r: metric(r['validation']))
    choice = max(tested, key=lambda k: metric(tested[k]['validation']))
    return tested, choice


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials, tracks, _, annotation, phones = source_trials(inputs)
    metadata = align_metadata(trials)
    words = {(s, t): w for part in trials.values() for s, t, w in part}
    previous = read_json(ARCHITECTURE / 'summary.json')
    config = read_json(MANIFEST)['late_audio']
    audio = {s: sha(SOURCE[s]) for s in inputs.audio}
    acoustic = {s: acoustic_features(SOURCE[s], np.arange(len(a)) / RATE) for s, a in inputs.audio.items()}
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for held in stories:
            cache = read_json(REFINEMENT / held / 'cache.json')
            old_path = FIRST / held / 'comparison.json'
            old = read_json(old_path)
            evidence = cache['protocol']['source']['source']
            if evidence['annotations'] != annotation or evidence['phone_files'] != phones:
                raise ValueError(f'{held}: labels of the first experiment changed')
            if (old['protocol']['inputs'] != inputs.fingerprint or old['protocol']['audio'] != audio
                    or old['protocol']['code'] != sha(Path(__file__).with_name('meg_forward_retrieval.py'))):
                raise ValueError(f'{held}: inputs or encoding equations differ from the first experiment')
            protocol = {'code': sha(Path(__file__)), 'control': sha(old_path), 'cache': cache['cache_sha256']}
            work = OUT / held
            work.mkdir(exist_ok=True)
            target = work / 'comparison.json'
            if target.exists():
                if read_json(target)['protocol'] != protocol:
                    raise ValueError(f'{held}: a different weight sweep exists')
                continue
            files = cache['files']
            if any(sha(Path(p)) != cache['cache_sha256'][k] for k, p in files.items()):
                raise ValueError(f'{held}: source retrieval data differ')
            fold = ContentFold(inputs, held, trials, tracks)
            fold.device = device
            forward = Forward(fold, acoustic)
            key = previous['details'][held]['final_ensemble']
            scratch, mean, basis, setup, _ = strong_scratch(held, fold, key)
            reference = Reference(inputs, held, trials, tracks, metadata, config[held], device)

            def prepare(entries, key):
                return Prepared(Search(forward, reference, scratch, fold, mean, basis, setup,
                                       entries, files[key], held if key == 'test' else key))

            mode = old['selected']
            initial = Setting(mode, old['settings'][mode]['weight'])
            validate = [prepare([(r, t, words[r, t]) for r, t in fold.validation if r == s], s)
                        for s in fold.split_counts]
            picked, best = try_weights(validate, initial)
            if not np.allclose(picked['first']['validation'], old['settings'][mode]['validation'],
                               rtol=0, atol=1e-6):
                raise ValueError(f'{held}: prior validation results did not reproduce')
            print(f'{held}: expanded validation selection {best} {picked[best]}', flush=True)
            del validate
            clear_device_cache()
            test = prepare(fold.test, 'test')
            people = [inputs.roster[i] for i in test.readout.people]
            all_values = {'baseline': test.score(Setting('baseline', 0.), True)}
            all_values.update({k: test.score(Setting(**v['setting']), True) for k, v in picked.items()})
            all_values['selected'] = all_values[best]
            check = np.asarray([[old['test']['selected'][p][m] for m in BANK_METRICS] for p in people])
            if not np.allclose(check, all_values['first'], rtol=0, atol=1e-6):
                raise ValueError(f'{held}: initial ensemble result did not reproduce')

            def mapped(values):
                return {k: {p: dict(zip(BANK_METRICS, map(float, row), strict=True))
                            for p, row in zip(people, table, strict=True)} for k, table in values.items()}

            publish_json(target, {'protocol': protocol, 'windows': len(fold.test), 'settings': picked,
                                  'choice': best, 'test': mapped(all_values)})
            print(f'{held}: test { {k:(100*d.mean(0)[:2]).round(3).tolist() for k,d in all_values.items()} }',
                  flush=True)
            del test, forward, scratch, reference
            clear_device_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held', choices=BIRCH_TRAIN, default=list(BIRCH_TRAIN), nargs='+')
    run(parser.parse_args().held)
