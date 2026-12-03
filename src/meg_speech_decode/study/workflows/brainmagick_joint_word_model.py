"""Test the selected temporal adapter with the selected word-pooling rule."""

from study_paths import clear_device_cache

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch

from brainmagick_compact_subject import CompactBrainEncoder, OUT as ARCHITECTURE
from brainmagick_content import ContentFold, source_trials
from brainmagick_dual_window import align_metadata
from brainmagick_mps import ROOT, Inputs, publish_json, read_json, run_lock_path
from brainmagick_temporal_adapter import (CandidateBank, TemporalAdapter, input_features, predict,
                                          METRICS, NORMALIZATION, OUT as ADAPTER)
from brainmagick_word_ranking import BASE, Rule, WordScores, OUT as RANKING
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN, STORIES
from retest_phone_qc import sha


OUT = ROOT/'brainmagick_joint_word_model'
VARIANTS = ('baseline', 'aggregation', 'adapter', 'joint')


def measure(raw, bank, word, rules, novel):
    successes = []
    for rule in rules:
        order = word.order(raw, rule)
        truth = (order == bank.labels[:, None]).cpu().numpy()
        first, ten = truth[:, 0], truth.any(1)
        values = [first @ bank.weights, ten @ bank.weights]
        if novel is not None:
            hard = torch.as_tensor(bank.hard, device=bank.device)
            highest = (raw.diagonal()[:, None] > raw.gather(1, hard)).all(1).cpu().numpy()
            weights = bank.weights[novel]/bank.weights[novel].sum()
            values.extend((highest @ bank.weights, ten[novel] @ weights))
        successes.append(values)
    return successes


def evaluate(fold, core, adapter, aggregation, entries, metadata, people, train_forms=None):
    bank = CandidateBank(fold, entries, metadata)
    word = WordScores(bank.labels, bank.indicator)
    novel = None if train_forms is None else np.array([row[2] not in train_forms for row in entries])
    out = []
    for features in input_features(fold, core, bank, people):
        baseline = predict(core, None, bank, features)
        initial = measure(baseline, bank, word, (BASE, aggregation), novel)
        if adapter is None:
            out.append([*initial, *initial])
        else:
            adapted = predict(core, adapter, bank, features)
            out.append([*initial, *measure(adapted, bank, word, (BASE, aggregation), novel)])
    return np.asarray(out)


def run(stories):
    torch.set_num_threads(3)
    inputs = Inputs()
    device = requested_device('mps')
    trials, tracks, _, annotation, phone_hash = source_trials(inputs)
    metadata = align_metadata(trials)
    forms = {(s, t):form for rows in trials.values() for s, t, form in rows}
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for held in stories:
            scoring = read_json(RANKING/held/'comparison.json')
            architecture = read_json(ADAPTER/held/'comparison.json')
            chosen = architecture['validation_choice']
            settings = architecture['selected'][chosen]
            rules = Rule(**scoring['rules']['aggregation'])
            if rules != Rule(temperature=rules.temperature, count=rules.count):
                raise ValueError('Joint adapter comparison requires a pure word pooling rule')
            subjects = scoring['protocol']['validation_people']
            if (scoring['protocol']['input'] != inputs.fingerprint
                    or architecture['protocol']['participants'] != inputs.roster
                    or architecture['protocol']['validation_people'] != subjects
                    or architecture['protocol']['annotations'] != annotation
                    or architecture['protocol']['phone_files'] != phone_hash):
                raise ValueError(f'Incompatible joint comparison sources in {held}')
            people = np.array([inputs.roster.index(p) for p in subjects])
            source = ARCHITECTURE/held/'compact_after_finetuning'/'rank16.pt'
            if sha(source) != architecture['protocol']['parent'] or sha(source) != scoring['protocol']['weights']['current']:
                raise ValueError(f'Joint comparison must use the same original model in {held}')
            protocol = {'input':inputs.fingerprint, 'held':held, 'annotations':annotation, 'phone_files':phone_hash,
                        'validation_people':subjects, 'participants':inputs.roster, 'weights':sha(source),
                        'adapter':chosen, 'epoch':settings['epoch'], 'adapter_weights':settings.get('sha256'),
                        'pooling':scoring['rules']['aggregation'], 'code':sha(Path(__file__))}
            work = OUT/held
            work.mkdir(exist_ok=True)
            target = work/'comparison.json'
            if target.exists():
                if protocol != read_json(target)['protocol']:
                    raise ValueError(f'Existing joint comparison is incompatible in {held}')
                continue
            saved = torch.load(source, map_location='cpu', weights_only=True)
            fold = ContentFold(inputs, held, trials, tracks)
            fold.device = device
            fold.median, fold.scale, fold.y_mean, fold.y_scale = (saved['normalization'][k].numpy()
                                                                 for k in NORMALIZATION)
            core = CompactBrainEncoder(inputs, saved['model']).to(device).eval()
            adapter = None
            if settings['epoch']:
                path = ADAPTER/held/f'{chosen}.pt'
                if sha(path) != settings['sha256']:
                    raise ValueError(f'Selected temporal adapter checkpoint changed in {held}')
                spec = torch.load(path, map_location='cpu', weights_only=True)
                adapter = TemporalAdapter(spec['dilations']).to(device)
                adapter.load_state_dict(spec['adapter'])
                adapter.eval()
            calibration = []
            for story in fold.split_counts:
                rows = [(s, t, forms[s,t]) for s, t in fold.validation if s == story]
                calibration.append(evaluate(fold, core, adapter, rules, rows, metadata, people).mean(0))
            average = np.mean(calibration, axis=0)
            selected = VARIANTS[int(average.mean(1).round(10).argmax())]
            print(f'{held}: validation selected {selected} across {VARIANTS}, scores {100*average}', flush=True)
            trained = {forms[row] for row in fold.train}
            outcomes = evaluate(fold, core, adapter, rules, fold.test, metadata,
                                np.arange(len(inputs.roster)), train_forms=trained)
            independent = (scoring['test']['baseline'], scoring['test']['aggregation'], architecture['test'][chosen])
            for j, reference in enumerate(independent):
                expected = np.array([[reference[p][k] for k in METRICS] for p in inputs.roster])
                if not np.allclose(outcomes[:, j], expected, rtol=0, atol=1e-6):
                    raise ValueError(f'{held}/{VARIANTS[j]} joint comparison baseline did not reproduce')
            result = {k:{p:dict(zip(METRICS, map(float, row), strict=True))
                         for p, row in zip(inputs.roster, matrix, strict=True)}
                      for k, matrix in zip(VARIANTS, outcomes.transpose(1, 0, 2), strict=True)}
            publish_json(target, {'protocol':protocol, 'selection':selected, 'test':result,
                                  'validation':dict(zip(VARIANTS, average.tolist(), strict=True))})
            print(f'{held}: test {100*outcomes.mean(0)[:, :2]}', flush=True)
            del core, adapter
            clear_device_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held', choices=STORIES, nargs='+', default=list(BIRCH_TRAIN))
    run(parser.parse_args().held)
