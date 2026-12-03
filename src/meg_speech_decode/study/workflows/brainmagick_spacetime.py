"""Compare extra temporal layers and geometry-constrained sensor mixing in BrainMagick."""

from study_paths import clear_device_cache

import argparse
import fcntl
from pathlib import Path

import mne
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from brainmagick_compact_subject import CompactBrainEncoder, OUT as ARCHITECTURE
from brainmagick_content import ContentFold, source_trials
from brainmagick_dual_window import HARD_SIZE, align_metadata
from brainmagick_joint_word_model import METRICS, OUT as JOINT, measure
from brainmagick_mps import BATCH, ROOT, Inputs, cpu_weights, publish_json, read_json, run_lock_path, save_checkpoint
from brainmagick_temporal_adapter import (CandidateBank, TemporalAdapter, NORMALIZATION, OUT as ADAPTER)
from brainmagick_word_ranking import Rule, WordScores
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN, STORIES
from mne_meg_topography import head_info, validate_geometry
from retest_phone_qc import sha


OUT = ROOT/'brainmagick_spacetime'
FAMILIES = {'temporal':('middle', 'late'), 'spatial':('helmet', 'flat', 'shuffled')}
SEED, EPOCHS, STEPS, TRAIN_BATCH = 281128, 2, 28, 16
NEIGHBORS, HARD_TRAIN = 6, 3
LR = {'temporal':2e-4, 'spatial':1.5e-3}


class SensorResidual(nn.Module):
    def __init__(self, support):
        super().__init__()
        self.register_buffer('support', torch.as_tensor(support, dtype=torch.float32))
        self.mixing = nn.Parameter(torch.zeros_like(self.support))

    def forward(self, signal):
        return signal+(self.mixing*self.support) @ signal


def support_from_locations(positions, site):
    squared = ((positions[:, None, :]-positions[None, :, :])**2).sum(-1)
    np.fill_diagonal(squared, -1.)
    closest = np.argsort(squared, axis=1, kind='stable')[:, :NEIGHBORS+1]
    allowed = np.zeros_like(squared, dtype=bool)
    np.put_along_axis(allowed, closest, True, axis=1)
    return allowed[site[:, None], site[None, :]]


def sensor_supports(data):
    transform = validate_geometry(data.roster, data.channels)
    info = head_info(data.roster[0], STORIES[0], data.channels)
    names = [name.replace(' ', '') for name in data.channels]
    sites, locations, sizes = np.unique([name[:-1] for name in names], return_inverse=True, return_counts=True)
    if len(sites) != 102 or not np.all(sizes == 3):
        raise ValueError('Expected 102 complete MEG sensor triplets')
    magnetometers = [names.index(name+'1') for name in sites]
    if not all(mne.channel_type(info, k)=='mag' for k in magnetometers):
        raise ValueError('Unexpected sensor type for helmet coordinates')
    device_xyz = np.array([info['chs'][k]['loc'][:3] for k in magnetometers])
    helmet = mne.transforms.apply_trans(transform, device_xyz)
    flat = data.xy[magnetometers]
    shuffled = helmet[np.random.default_rng(SEED).permutation(len(helmet))]
    support = {key:support_from_locations(pos, locations)
               for key, pos in (('helmet', helmet), ('flat', flat), ('shuffled', shuffled))}
    if not np.isfinite(helmet).all() or any(not np.all(m.sum(1)==3*(NEIGHBORS+1)) for m in support.values()):
        raise ValueError('Invalid geometry or unequal spatial filter sizes')
    if any(np.array_equal(support['helmet'], support[key]) for key in ('flat', 'shuffled')):
        raise ValueError('Control neighborhoods coincide with helmet neighborhoods')
    geometry = {
        'locations':len(helmet), 'coordinates':'MEG sensor positions in head frame from FIF',
        'real_vs_flat_shared_fraction':float((support['helmet'] & support['flat']).sum()/support['helmet'].sum()),
        'real_vs_shuffled_shared_fraction':float((support['helmet'] & support['shuffled']).sum()/support['helmet'].sum()),
    }
    return support, geometry


class ModifiedBrainMagick(nn.Module):
    def __init__(self, fold, parent, preceding, variant=None, support=None):
        super().__init__()
        self.core = CompactBrainEncoder(fold.inputs, parent).requires_grad_(False)
        self.original = preceding
        self.variant = variant
        if variant == 'middle':
            self.core.gates['3'] = nn.Sequential(self.core.gates['3'], TemporalAdapter((1, 6)))
        if variant == 'late':
            self.extra_late = TemporalAdapter((1, 6))
        if variant in FAMILIES['spatial']:
            self.spatial = SensorResidual(support)
        self.eval()

    @property
    def update(self):
        if self.variant == 'middle':
            return self.core.gates['3'][1]
        if self.variant == 'late':
            return self.extra_late
        return self.spatial

    def forward(self, signal, people):
        if self.variant in FAMILIES['spatial']:
            signal = self.spatial(signal)
        features = self.core.encode(signal, people)
        if self.original is not None:
            features = self.original(features)
        if self.variant == 'late':
            features = self.extra_late(features)
        return self.core.output(features)


def inputs_for(fold, bank, positions, people):
    group = [bank.rows[i] for i in positions]
    return fold.x(group, people), torch.as_tensor(people, device=fold.device)


@torch.no_grad()
def score_person(fold, model, bank, person):
    pieces = []
    for start in range(0, len(bank.rows), BATCH):
        ids = np.arange(start, min(start+BATCH, len(bank.rows)))
        people = np.full(len(ids), person, dtype=np.int64)
        pieces.append(model(*inputs_for(fold, bank, ids, people)).flatten(1) @ bank.audio.T)
    return torch.cat(pieces)


def fit_epoch(fold, model, optimization, bank, rng):
    loss_log = []
    for _ in range(STEPS):
        chosen = rng.choice(len(bank.rows), TRAIN_BATCH, replace=False)
        people = rng.integers(len(fold.inputs.roster), size=len(chosen))
        similar = np.take_along_axis(bank.hard[chosen],
                                     rng.integers(HARD_SIZE-1, size=(len(chosen), HARD_TRAIN)), axis=1)
        candidates = np.unique(np.r_[chosen, similar.ravel()])
        shortlist = torch.as_tensor(candidates, device=fold.device)
        target = torch.as_tensor(np.searchsorted(candidates, chosen), device=fold.device)
        logits = model(*inputs_for(fold, bank, chosen, people)).flatten(1) @ bank.audio[shortlist].T
        relevant = bank.labels[shortlist]
        same = relevant[target, None] == relevant[None, :]
        grouped = (logits.logsumexp(1)-logits.masked_fill(~same, -torch.inf).logsumexp(1)).mean()
        loss = .75*F.cross_entropy(logits, target)+.25*grouped
        optimization.zero_grad(set_to_none=True)
        loss.backward()
        optimization.step()
        loss_log.append(loss.detach())
    value = torch.stack(loss_log).mean().item()
    if not np.isfinite(value):
        raise FloatingPointError(f'Nonfinite training loss for {fold.held}/{model.variant}')
    return value


@torch.no_grad()
def score_bank(fold, models, bank, people, pooling, novel=None):
    ranker = WordScores(bank.labels, bank.indicator)
    results = {name:[] for name in models}
    for p in people:
        for name, model in models.items():
            raw = score_person(fold, model, bank, p)
            results[name].append(measure(raw, bank, ranker, (pooling,), novel)[0])
    return {name:np.array(s) for name, s in results.items()}


def validation(fold, model, groups, pooling):
    return np.mean([score_bank(fold, {'model':model}, bank, people, pooling)['model'].mean(0)
                    for bank, people in groups], axis=0)


def learn(fold, family, baseline, train, checks, pooling, make_model, supports, path, protocol):
    baseline_scores = validation(fold, baseline, checks, pooling)
    variants = {}
    for name in FAMILIES[family]:
        torch.manual_seed(SEED)
        model = make_model(name, supports.get(name))
        optimizer = torch.optim.AdamW(model.update.parameters(), lr=LR[family])
        rng = np.random.default_rng(SEED)
        learned = (int(np.count_nonzero(supports[name])) if family == 'spatial'
                   else sum(p.numel() for p in model.update.parameters()))
        best = float(baseline_scores.mean())
        selected = {'epoch':0, 'validation':baseline_scores.tolist(), 'parameters':learned}
        history = [{'epoch':0, 'score':baseline_scores.tolist()}]
        for epoch in range(1, EPOCHS+1):
            error = fit_epoch(fold, model, optimizer, train, rng)
            score = validation(fold, model, checks, pooling)
            history.append({'epoch':epoch, 'score':score.tolist(), 'loss':error})
            print(f'{fold.held}/{name}/{epoch}: validation {100*score} vs {100*baseline_scores}', flush=True)
            if float(score.mean()) > best+1e-8:
                best = float(score.mean())
                weight = path/f'{name}.pt'
                save_checkpoint(weight, {'update':cpu_weights(model.update),
                                         'protocol':protocol, 'epoch':epoch, 'variant':name})
                selected.update(epoch=epoch, validation=score.tolist(), sha256=sha(weight))
        variants[name] = {**selected, 'history':history}
        publish_json(path/'validation.json', {'baseline':baseline_scores.tolist(), 'variants':variants})
        del model, optimizer
        clear_device_cache()
    return variants


def run(family, stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials, tracks, _, annotations, phones = source_trials(inputs)
    metadata = align_metadata(trials)
    forms = {(s, t):word for rows in trials.values() for s, t, word in rows}
    supports, geo = sensor_supports(inputs) if family == 'spatial' else ({}, None)
    if geo:
        print(geo, flush=True)
    area = OUT/family
    area.mkdir(parents=True, exist_ok=True)
    with run_lock_path(area).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for held in stories:
            folded = read_json(JOINT/held/'comparison.json')
            joint = folded['protocol']
            if (joint['input'] != inputs.fingerprint or joint['annotations'] != annotations
                    or joint['phone_files'] != phones or joint['participants'] != inputs.roster
                    or folded['selection'] != 'joint'):
                raise ValueError(f'{held}: strongest BrainMagick settings failed provenance checks')
            parent = ARCHITECTURE/held/'compact_after_finetuning'/'rank16.pt'
            ad = ADAPTER/held/f'{joint["adapter"]}.pt'
            if sha(parent) != joint['weights'] or sha(ad) != joint['adapter_weights']:
                raise ValueError(f'{held}: existing model weights changed')
            protocol = {'parent':joint, 'geometry':geo, 'family':family, 'variants':list(FAMILIES[family]),
                        'epochs':EPOCHS, 'steps':STEPS, 'train_batch':TRAIN_BATCH, 'seed':SEED,
                        'hard_train':HARD_TRAIN, 'lr':LR[family], 'code':sha(Path(__file__))}
            path = area/held
            path.mkdir(exist_ok=True)
            target = path/'comparison.json'
            if target.exists():
                result = read_json(target)
                if protocol != result['protocol'] or any(
                        row['epoch'] and sha(path/f'{name}.pt') != row['sha256']
                        for name, row in result['variants'].items()):
                    raise ValueError(f'{held}: incompatible previous run')
                continue
            fold = ContentFold(inputs, held, trials, tracks)
            fold.device = device
            box = torch.load(parent, map_location='cpu', weights_only=True)
            fold.median, fold.scale, fold.y_mean, fold.y_scale = (box['normalization'][k].numpy() for k in NORMALIZATION)
            old = torch.load(ad, map_location='cpu', weights_only=True)
            established = TemporalAdapter(old['dilations']).to(device).requires_grad_(False).eval()
            established.load_state_dict(old['adapter'])
            people = np.array([inputs.roster.index(p) for p in joint['validation_people']])
            pooling = Rule(**joint['pooling'])

            def make_model(name=None, support=None):
                return ModifiedBrainMagick(fold, box['model'], established, name, support).to(device)

            baseline = make_model()
            checks = [(CandidateBank(fold, [(s, t, forms[s,t]) for s, t in fold.validation if s == story], metadata),
                       people) for story in fold.split_counts]
            train = CandidateBank(fold, [(s, t, forms[s,t]) for s, t in fold.train], metadata)
            print(f'{held}/{family}: training on {len(train.rows)} windows', flush=True)
            variants = learn(fold, family, baseline, train, checks, pooling, make_model, supports, path, protocol)
            del train, checks
            clear_device_cache()
            models = {'baseline':baseline}
            for name, row in variants.items():
                if row['epoch']:
                    stored = torch.load(path/f'{name}.pt', map_location='cpu', weights_only=True)
                    models[name] = make_model(name, supports.get(name))
                    models[name].update.load_state_dict(stored['update'])
            train_forms = {forms[row] for row in fold.train}
            novel = np.array([form not in train_forms for _, _, form in fold.test])
            test = CandidateBank(fold, fold.test, metadata)
            values = score_bank(fold, models, test, range(len(inputs.roster)), pooling, novel)
            established_scores = np.array([[folded['test']['joint'][p][k] for k in METRICS] for p in inputs.roster])
            if not np.allclose(values['baseline'], established_scores, rtol=0, atol=1e-6):
                raise ValueError(f'{held}: the model with a temporal block and repeat correction failed to reproduce')
            for name in variants:
                if not variants[name]['epoch']:
                    values[name] = values['baseline']
            result = {name:{p:dict(zip(METRICS,map(float, row),strict=True))
                            for p, row in zip(inputs.roster, scores, strict=True)} for name, scores in values.items()}
            best = max(variants, key=lambda n:(np.mean(variants[n]['validation']), -variants[n]['epoch']))
            publish_json(target, {'protocol':protocol, 'variants':variants, 'test':result, 'choice':best,
                                  'test_windows':len(fold.test)})
            print(f'{held}/{family}: test',
                  {name:(100*scores.mean(0)[:2]).round(3).tolist() for name,scores in values.items()}, flush=True)
            del baseline, models, test, established
            clear_device_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family', choices=FAMILIES)
    parser.add_argument('--held', choices=STORIES, nargs='+', default=list(BIRCH_TRAIN))
    args = parser.parse_args()
    run(args.family, args.held)
