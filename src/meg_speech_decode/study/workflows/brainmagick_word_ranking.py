"""Calibrate BrainMagick word ranking using training-story validation only."""

from study_paths import clear_device_cache

import argparse
import fcntl
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from brainmagick_compact_subject import CompactBrainEncoder, OUT as ARCHITECTURE, fitted_checkpoint
from brainmagick_content import ContentFold, OUT as CONTENT, source_trials
from brainmagick_dual_window import (HARD_SIZE, LocalBank, OUT as DUAL, ShortEncoder,
                                     align_metadata, collect, standard)
from brainmagick_mps import BATCH, ROOT, Inputs, publish_json, read_json, run_lock_path
from brainmagick_word_finetune import MODES, OUT as FINETUNE, SEED, VALIDATION_PEOPLE, bank_for
from gpu_backend import requested_device
from linguistic_brainmagick_probe import checkpoint
from linguistic_inputs import BIRCH_TRAIN, STORIES
from retest_phone_qc import sha


OUT = ROOT/'brainmagick_word_ranking'
NORMALIZATION = ('input_median', 'input_iqr', 'output_mean', 'output_scale')
METRICS = ('top1', 'top10', 'similar_top1', 'novel_top10', 'single_top1', 'repeat_top1')
VARIANTS = ('ensemble', 'aggregation', 'short_gate', 'combined')
QUANTILES = (.25, .50, .75)
SHORT_SIGNALS = ('audio', 'phone', 'both')


@dataclass(frozen=True)
class Rule:
    alternative: float = 0.
    earlier: float = 0.
    temperature: float = 1.
    count: float = 0.
    short: str = 'none'
    boost: float = 0.
    threshold: float = -1.


BASE = Rule()


def experts_for(fold):
    story = fold.held
    path, mode = fitted_checkpoint(story)
    old = ARCHITECTURE/story/'compact_after_finetuning'
    baseline_reference = read_json(old/'comparison.json')
    packed_path = old/'rank16.pt'
    if (sha(packed_path) != baseline_reference['weights_sha256']
            or sha(path) != baseline_reference['protocol']['original_sha256']):
        raise ValueError(f'Compact checkpoint provenance changed in {story}')
    packed = torch.load(packed_path, map_location='cpu', weights_only=True)
    normalization = packed['normalization']
    fold.median, fold.scale, fold.y_mean, fold.y_scale = (normalization[name].numpy() for name in NORMALIZATION)
    models = [CompactBrainEncoder(fold.inputs, packed['model']).to(fold.device).eval()]

    other = next(value for value in MODES if value != mode)
    other_work = FINETUNE/story/other
    trained = read_json(other_work/'training.json')
    other_path = other_work/'best.pt'
    prior_path = checkpoint(story)
    if sha(other_path) != trained['weights_sha256']:
        raise ValueError(f'Alternate checkpoint changed in {story}')
    for expert in (other_path, prior_path):
        stored = torch.load(expert, map_location='cpu', weights_only=True)
        if (stored['held'] != story or stored['subjects'] != fold.inputs.roster
                or stored['channels'] != fold.inputs.channels
                or any(not torch.equal(stored[n], normalization[n]) for n in NORMALIZATION)):
            raise ValueError(f'Expert uses incompatible preprocessing in {story}')
        models.append(CompactBrainEncoder(fold.inputs, stored['model']).to(fold.device).eval())

    dual = read_json(DUAL/story/'comparison.json')
    short_path = DUAL/story/'similar.pt'
    if sha(short_path) != dual['selected']['similar']['weights_sha256']:
        raise ValueError(f'Short branch checkpoint changed in {story}')
    saved = torch.load(short_path, map_location='cpu', weights_only=True)
    if saved['phone_symbols'] != fold.phone_symbols.tolist() or saved['protocol']['long_weights'] != sha(packed_path):
        raise ValueError(f'Short branch uses an incompatible parent or phoneme set in {story}')
    phone = {key.removeprefix('phone.'):value for key, value in saved['model'].items() if key.startswith('phone.')}
    short = ShortEncoder(fold.inputs, packed['model'], phone).to(fold.device)
    short.load_state_dict(saved['model'])
    signature = {'current':sha(packed_path), 'alternate':sha(other_path), 'earlier':sha(prior_path),
                 'short':sha(short_path), 'alternate_objective':other, 'current_objective':mode}
    return [*models, short], signature, baseline_reference['test']['people']


class WordScores:
    def __init__(self, labels, indicator):
        self.labels = labels
        self.indicator = indicator
        self.log_count = indicator.sum(0).log()

    def probabilities(self, scores, temperature=1.):
        return (scores/temperature).softmax(-1) @ self.indicator

    def order(self, scores, rule):
        probability = self.probabilities(scores, rule.temperature)
        ranking = probability
        if rule.count:
            ranking = probability * (-rule.count * self.log_count).exp()
        return ranking.argsort(dim=-1, descending=True)[..., :10]

    def gate(self, raw):
        probabilities = self.probabilities(raw)
        confidence = probabilities.topk(2, dim=-1).values.clamp_min(1e-30).log()
        scale = raw.std(dim=-1, keepdim=True).clamp_min(1e-5)
        margin = (confidence[..., 0] - confidence[..., 1])/scale.squeeze(-1)
        top_forms = probabilities.topk(min(20, probabilities.shape[-1]), dim=-1).indices
        shortlisted = (self.labels[None, None, :, None] == top_forms[:, :, None, :]).any(-1)
        return margin, shortlisted


class ScoreSet:
    def __init__(self, raw, labels, indicator, weights, signals, rows, people, novel_forms):
        self.raw = raw[0]
        self.word = WordScores(labels, indicator)
        self.weights = weights
        self.people = people
        self.alternatives = torch.as_tensor(signals.hard, device=self.raw.device)
        self.margin, self.shortlisted = self.word.gate(self.raw)
        spread = self.raw.std(-1, keepdim=True)
        base = self.raw.mean(-1, keepdim=True)
        reshape = lambda matrix: standard(matrix.reshape(-1, matrix.shape[-1])).reshape(matrix.shape)
        self.alternative, self.earlier = (reshape(scores)*spread+base-self.raw for scores in raw[1:3])
        audio, phone = (reshape(scores)*spread for scores in raw[3:])
        self.short = dict(zip(SHORT_SIGNALS, (audio, phone, .5*(audio+phone)), strict=True))
        labels_cpu = labels.cpu().numpy()
        abundance = np.bincount(labels_cpu)[labels_cpu]
        novelties = np.array([row[2] in novel_forms for row in rows], dtype=bool)
        self.subsets = (novelties, abundance == 1, abundance > 1)

    def logits(self, rule):
        value = self.raw+rule.alternative*self.alternative+rule.earlier*self.earlier
        if rule.boost:
            use = self.shortlisted & (self.margin <= rule.threshold)[:, :, None]
            value = value+rule.boost*self.short[rule.short]*use
        return value

    def measure(self, rule, extras=False):
        value = self.logits(rule)
        order = self.word.order(value, rule)
        truth = order == self.word.labels[None, :, None]
        first = truth[:, :, 0].cpu().numpy()
        ten = truth.any(-1).cpu().numpy()
        values = [first @ self.weights, ten @ self.weights]
        if extras:
            similar = (value.gather(-1, self.alternatives.expand(len(self.people), -1, -1))
                       < value.diagonal(dim1=-2, dim2=-1)[:, :, None]).all(-1).cpu().numpy()
            values.append(similar @ self.weights)
            for index, mask in enumerate(self.subsets):
                if not mask.any():
                    raise ValueError('A test subset has no examples')
                selection = ten if index == 0 else first
                values.append(selection[:, mask] @ (self.weights[mask]/self.weights[mask].sum()))
        return np.stack(values, axis=1)

    def gate_fraction(self, rule):
        return (self.margin <= rule.threshold).float().mean().item() if rule.boost else 0.


@torch.inference_mode()
def read_scores(fold, entries, tracks, metadata, models, people, train_forms):
    bank = bank_for(fold, entries)
    local = LocalBank(fold, entries, metadata, tracks, HARD_SIZE-1)
    result = []
    for ordinal, person in enumerate(people, 1):
        blocks = [[] for _ in range(5)]
        for index in range(0, len(entries), BATCH):
            rows = local.rows[index:index+BATCH]
            subject = np.full(len(rows), person, dtype=np.int64)
            x = fold.x(rows, subject)
            p = torch.as_tensor(subject, device=fold.device)
            for parts, model in zip(blocks[:3], models[:3], strict=True):
                parts.append(model(x, p).flatten(1) @ bank[-1].T)
            acoustic, phonemes = models[-1](x, p)
            blocks[3].append(local.audio_scores(acoustic))
            blocks[4].append(local.phone_scores(phonemes))
        result.append([torch.cat(parts) for parts in blocks])
        if len(people) > 10 and ordinal % 10 == 0:
            print(f'{fold.held}: {ordinal}/{len(people)} test listeners scored', flush=True)
    by_expert = [torch.stack(list(scores)) for scores in zip(*result, strict=True)]
    return ScoreSet(by_expert, *bank[1:4], local, entries, people, {row[2] for row in entries}-train_forms)


def calibrate(splits):
    thresholds = np.quantile(np.concatenate([s.margin.cpu().numpy().ravel() for s in splits]), QUANTILES)
    grid = {
        'ensemble':[Rule(alternative=a, earlier=b)
                    for a, b in ((.25, 0.), (.5, 0.), (.75, 0.), (0., .25), (0., .5),
                                 (0., .75), (.25, .25), (.5, .25), (.25, .5))],
        'aggregation':[Rule(temperature=t, count=c) for t in (.65, 1., 1.5, 2.)
                       for c in (0., .25, .5, 1.) if (t, c) != (1., 0.)],
        'short_gate':[Rule(short=mode, boost=b, threshold=float(q)) for q in thresholds
                      for mode in SHORT_SIGNALS for b in (.10, .25, .50)],
    }
    cache = {}

    def values(rule):
        if rule not in cache:
            cache[rule] = np.mean([s.measure(rule) for s in splits], axis=(0, 1))
        return cache[rule]

    def pick(options):
        rules = [BASE, *options]
        best = max(rules, key=lambda rule:round(float(values(rule).mean()), 10))
        return best

    picked = {name:pick(options) for name, options in grid.items()}
    active = [r for r in picked.values() if r != BASE]
    combinations_of_rules = []
    for length in range(1, len(active)+1):
        for group in combinations(active, length):
            rule = BASE
            for option in group:
                changed = {k:v for k, v in asdict(option).items() if v != asdict(BASE)[k]}
                rule = replace(rule, **changed)
            combinations_of_rules.append(rule)
    picked['combined'] = pick(combinations_of_rules)
    return (picked, values(BASE).tolist(),
            {name:values(rule).tolist() for name, rule in picked.items()},
            {'thresholds':thresholds.tolist(), 'variants':{
                name:[{'rule':asdict(r), 'accuracy':values(r).tolist()} for r in [BASE, *options]]
                for name, options in {**grid,'combined':combinations_of_rules}.items()}})


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials, tracks, _, annotation, phone_hash = source_trials(inputs)
    prior = read_json(CONTENT/'dataset.json')
    if prior['protocol']['inputs'] != inputs.fingerprint or prior['test_trials'] != {
            key:[list(row) for row in entries] for key, entries in trials.items()}:
        raise ValueError('This experiment requires the same windows as the current BrainMagick')
    metadata = align_metadata(trials)
    forms = {(s, start):form for rows in trials.values() for s, start, form in rows}
    people = np.sort(np.random.default_rng(SEED).choice(len(inputs.roster), VALIDATION_PEOPLE, replace=False))
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for held in stories:
            fold = ContentFold(inputs, held, trials, tracks)
            fold.device = device
            models, signature, reference = experts_for(fold)
            config = {'input':inputs.fingerprint, 'annotations':annotation, 'phones':phone_hash,
                      'weights':signature, 'held':held, 'script':sha(Path(__file__)),
                      'participants':inputs.roster, 'validation_people':[inputs.roster[i] for i in people],
                      'validation_protocol':'same-story bank per validation story; equal weight across stories',
                      'criterion':'mean of word-balanced top1 and top10',
                      'short_candidate_limit':20}
            out = OUT/held
            out.mkdir(exist_ok=True)
            comparison = out/'comparison.json'
            if comparison.exists():
                if config != read_json(comparison)['protocol']:
                    raise ValueError(f'Incompatible existing comparison in {held}')
                continue
            train_forms = {forms[row] for row in fold.train}
            split = []
            for story in fold.split_counts:
                validation = [(s, t, forms[s,t]) for s, t in fold.validation if s == story]
                print(f'{held}: validation on {story}, {len(validation)} windows', flush=True)
                split.append(read_scores(fold, validation, tracks, metadata, models, people, train_forms))
            rules, baseline, selected, search = calibrate(split)
            json_rules = {name:asdict(rule) for name, rule in rules.items()}
            publish_json(out/'validation.json', {'protocol':config, 'baseline':baseline, 'rules':json_rules,
                                                  'selected_accuracy':selected, 'search':search})
            print(f'{held}: validation {baseline} → {selected}; chosen {json_rules["combined"]}', flush=True)
            del split
            clear_device_cache()

            test = read_scores(fold, fold.test, tracks, metadata, models, np.arange(len(inputs.roster)), train_forms)
            values = {'baseline':test.measure(BASE, extras=True)}
            expected = np.array([[reference[p][k] for k in ('words_balanced_top1','words_balanced_top10')]
                                 for p in inputs.roster])
            if not np.allclose(values['baseline'][:, :2], expected, rtol=0, atol=1e-6):
                raise ValueError(f'The current model did not reproduce for {held}')
            for name, rule in rules.items():
                values[name] = values['baseline'] if rule == BASE else test.measure(rule, extras=True)
            data = {name:{p:dict(zip(METRICS, map(float, row), strict=True))
                          for p, row in zip(inputs.roster, table, strict=True)} for name, table in values.items()}
            publish_json(comparison, {'protocol':config, 'rules':json_rules, 'test':data,
                                      'test_windows':len(fold.test), 'word_forms':int(test.word.indicator.shape[1]),
                                      'gate_fraction':{name:test.gate_fraction(rule) for name, rule in rules.items()}})
            print(f'{held}: test', {name:(100*table.mean(0)[:3]).round(3).tolist()
                                   for name, table in values.items()}, flush=True)
            del test, models
            clear_device_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held', choices=STORIES, nargs='+', default=list(BIRCH_TRAIN))
    run(parser.parse_args().held)
