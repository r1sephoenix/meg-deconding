"""Fine-tune two temporal architectures inside the BrainMagick encoder."""

from study_paths import clear_device_cache

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from brainmagick_compact_subject import CompactBrainEncoder, OUT as ARCHITECTURE
from brainmagick_content import ContentFold, OUT as CONTENT, source_trials
from brainmagick_dual_window import HARD_SIZE, align_metadata, hard_candidates
from brainmagick_mps import (BATCH, ROOT, Inputs, cpu_weights, publish_json, read_json,
                             run_lock_path, save_checkpoint)
from brainmagick_word_finetune import SEED, VALIDATION_PEOPLE, bank_for, compare_top
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN, STORIES
from retest_phone_qc import sha


OUT = ROOT/'brainmagick_temporal_adapter'
VARIANTS = {'near':(1, 1), 'multiscale':(1, 6)}
METRICS = ('top1', 'top10', 'similar_top1', 'novel_top10')
EPOCHS, STEPS, LR = 2, 48, 2e-4
WIDTH, KERNEL = 64, 11
HARD_TRAIN = 3
NORMALIZATION = ('input_median', 'input_iqr', 'output_mean', 'output_scale')


class TemporalAdapter(nn.Module):
    def __init__(self, dilations):
        super().__init__()
        self.norm = nn.LayerNorm(320)
        self.reduce = nn.Conv1d(320, WIDTH, 1)
        self.paths = nn.ModuleList(nn.Conv1d(WIDTH//2, WIDTH//2, KERNEL,
                                             padding=d*(KERNEL//2), dilation=d, groups=WIDTH//2)
                                   for d in dilations)
        self.expand = nn.Conv1d(WIDTH, 320, 1)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, x):
        features = self.reduce(self.norm(x.transpose(1, 2)).transpose(1, 2))
        temporal = torch.cat([path(band.contiguous()) for path, band in
                              zip(self.paths, features.chunk(2, dim=1), strict=True)], dim=1)
        update = self.expand(F.gelu(temporal))
        return x+update


class CandidateBank:
    def __init__(self, fold, entries, metadata):
        self.rows, self.labels, self.indicator, self.weights, self.audio = bank_for(fold, entries)
        forms = [row[2] for row in entries]
        phones = [metadata[row]['phones'] for row in self.rows]
        self.hard = hard_candidates(self.rows, forms, phones, HARD_SIZE-1)
        self.device = fold.device

    def measure(self, scores, novel=None):
        successes = compare_top(scores, self.labels, self.indicator, self.device)
        word_match = successes @ self.weights
        if novel is None:
            return word_match
        hard = torch.as_tensor(self.hard, device=self.device)
        best = (scores.diagonal()[:, None] > scores.gather(1, hard)).all(1).cpu().numpy()
        weights = self.weights[novel]/self.weights[novel].sum()
        return [*word_match, best @ self.weights, successes[1, novel] @ weights]


def fit_epoch(fold, model, adapter, optimizer, bank, rng):
    losses = []
    for _ in range(STEPS):
        ids = rng.choice(len(bank.rows), BATCH, replace=False)
        people = rng.integers(len(fold.inputs.roster), size=BATCH)
        hard = np.take_along_axis(bank.hard[ids], rng.integers(HARD_SIZE-1, size=(BATCH, HARD_TRAIN)), axis=1)
        candidates = np.unique(np.r_[ids, hard.ravel()])
        rows = [bank.rows[i] for i in ids]
        with torch.no_grad():
            hidden = model.encode(fold.x(rows, people), torch.as_tensor(people, device=fold.device))
        selected = torch.as_tensor(candidates, device=fold.device)
        labels = torch.as_tensor(np.searchsorted(candidates, ids), device=fold.device)
        source = torch.as_tensor(ids, device=fold.device)
        latent = adapter(hidden)
        scores = model.output(latent).flatten(1) @ bank.audio[selected].T
        same_word = bank.labels[source, None] == bank.labels[selected][None, :]
        word_loss = (scores.logsumexp(1)-scores.masked_fill(~same_word, -torch.inf).logsumexp(1)).mean()
        loss = .75*F.cross_entropy(scores, labels)+.25*word_loss+.05*(latent-hidden).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    value = torch.stack(losses).mean().item()
    if not np.isfinite(value):
        raise FloatingPointError(f'{fold.held}: adapter training produced a nonfinite loss')
    return value


@torch.no_grad()
def input_features(fold, model, bank, people):
    for p in people:
        chunks = []
        for start in range(0, len(bank.rows), BATCH):
            rows = bank.rows[start:start+BATCH]
            ids = np.full(len(rows), p, dtype=np.int64)
            chunks.append(model.encode(fold.x(rows, ids), torch.as_tensor(ids, device=fold.device)))
        yield chunks


@torch.no_grad()
def predict(model, adapter, bank, features):
    pieces = []
    for hidden in features:
        signal = hidden if adapter is None else adapter(hidden)
        pieces.append(model.output(signal).flatten(1) @ bank.audio.T)
    return torch.cat(pieces)


def validate(model, adapter, banks):
    return np.mean([np.mean([bank.measure(predict(model, adapter, bank, features)) for features in people], axis=0)
                    for bank, people in banks], axis=0)


def fit(fold, model, train, validation, protocol, work):
    initial = validate(model, None, validation)
    selected = {}
    for name, dilations in VARIANTS.items():
        torch.manual_seed(SEED)
        adapter = TemporalAdapter(dilations).to(fold.device)
        parameters = sum(p.numel() for p in adapter.parameters())
        rng = np.random.default_rng(SEED)
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=LR)
        best = float(initial.mean())
        history = [{'epoch':0, 'accuracy':initial.tolist(), 'loss':None}]
        selected[name] = {'epoch':0, 'accuracy':initial.tolist(), 'parameters':parameters}
        for epoch in range(1, EPOCHS+1):
            loss = fit_epoch(fold, model, adapter, optimizer, train, rng)
            value = validate(model, adapter, validation)
            history.append({'epoch':epoch, 'accuracy':value.tolist(), 'loss':loss})
            print(f'{fold.held}/{name} epoch {epoch}: val {(100*value).round(3)} '
                  f'vs {(100*initial).round(3)}', flush=True)
            if float(value.mean()) > best+1e-8:
                best = float(value.mean())
                path = work/f'{name}.pt'
                save_checkpoint(path, {'adapter':cpu_weights(adapter), 'dilations':dilations,
                                       'protocol':protocol, 'epoch':epoch})
                selected[name] = {'epoch':epoch, 'accuracy':value.tolist(), 'parameters':parameters,
                                  'sha256':sha(path)}
        selected[name]['history'] = history
        publish_json(work/'validation.json', {'baseline':initial.tolist(), 'variants':selected})
    return selected


def test(fold, model, entries, metadata, work, selected, baseline, train_forms):
    bank = CandidateBank(fold, entries, metadata)
    novel = np.array([word not in train_forms for _, _, word in entries], dtype=bool)
    if not novel.any():
        raise ValueError('No unseen word forms remain')
    adapters = {}
    for name, params in selected.items():
        if params['epoch']:
            path = work/f'{name}.pt'
            if sha(path) != params['sha256']:
                raise ValueError(f'{fold.held}/{name}: unexpected adapter checkpoint')
            saved = torch.load(path, map_location='cpu', weights_only=True)
            adapter = TemporalAdapter(saved['dilations']).to(fold.device)
            adapter.load_state_dict(saved['adapter'])
            adapters[name] = adapter.eval()
    result = {name:{} for name in ('baseline', *VARIANTS)}
    for person, features in zip(fold.inputs.roster, input_features(fold, model, bank, range(len(fold.inputs.roster))),
                                strict=True):
        primary = bank.measure(predict(model, None, bank, features), novel)
        if not np.allclose(primary[:2], [baseline[person][f'words_balanced_top{k}'] for k in (1, 10)],
                           rtol=0., atol=1e-6):
            raise ValueError(f'{fold.held}: baseline does not reproduce for {person}')
        result['baseline'][person] = dict(zip(METRICS, map(float, primary), strict=True))
        for name in VARIANTS:
            value = primary if name not in adapters else bank.measure(predict(model, adapters[name], bank, features), novel)
            result[name][person] = dict(zip(METRICS, map(float, value), strict=True))
    return result


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials, tracks, _, annotations, phone_hash = source_trials(inputs)
    previous = read_json(CONTENT/'dataset.json')
    if previous['protocol']['inputs'] != inputs.fingerprint or previous['test_trials'] != {
            s:[list(x) for x in entries] for s, entries in trials.items()}:
        raise ValueError('Temporal adapters require the identical BrainMagick content-word trials')
    metadata = align_metadata(trials)
    people = np.sort(np.random.default_rng(SEED).choice(len(inputs.roster), VALIDATION_PEOPLE, replace=False))
    forms = {(s, time):form for rows in trials.values() for s, time, form in rows}
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for held in stories:
            old = ARCHITECTURE/held/'compact_after_finetuning'
            packed = old/'rank16.pt'
            baseline = read_json(old/'comparison.json')
            if sha(packed) != baseline['weights_sha256']:
                raise ValueError(f'{held}: existing BrainMagick weights changed')
            plan = {'data':inputs.fingerprint, 'held':held, 'annotations':annotations,
                    'phone_files':phone_hash, 'parent':baseline['weights_sha256'], 'script':sha(Path(__file__)),
                    'participants':inputs.roster, 'validation_people':[inputs.roster[p] for p in people],
                    'epochs':EPOCHS, 'steps':STEPS, 'lr':LR, 'hard_per_query':HARD_TRAIN,
                    'validation_protocol':'same-story banks, equal weight across stories',
                    'selection':'average of top1 and top10, epoch 0 represents bypass',
                    'kernel':KERNEL, 'width':WIDTH, 'dilations':{k:list(v) for k, v in VARIANTS.items()}}
            work = OUT/held
            work.mkdir(exist_ok=True)
            record = work/'comparison.json'
            if record.exists():
                found = read_json(record)
                if found['protocol'] != plan or any(
                        setup['epoch'] and sha(work/f'{name}.pt') != setup['sha256']
                        for name, setup in found['selected'].items()):
                    raise ValueError(f'{held}: existing adapter result is inconsistent')
                continue
            fold = ContentFold(inputs, held, trials, tracks)
            fold.device = device
            saved = torch.load(packed, map_location='cpu', weights_only=True)
            fold.median, fold.scale, fold.y_mean, fold.y_scale = (saved['normalization'][k].numpy()
                                                                 for k in NORMALIZATION)
            model = CompactBrainEncoder(inputs, saved['model']).to(device).eval().requires_grad_(False)
            train_rows = [(s, t, forms[s,t]) for s, t in fold.train]
            train = CandidateBank(fold, train_rows, metadata)
            validation = []
            for story in fold.split_counts:
                entries = [(s, t, forms[s,t]) for s, t in fold.validation if s == story]
                bank = CandidateBank(fold, entries, metadata)
                features = list(input_features(fold, model, bank, people))
                validation.append((bank, features))
            print(f'{held}: training temporal adapters on {len(train_rows)} distinct windows', flush=True)
            selected = fit(fold, model, train, validation, plan, work)
            del train, validation, features, bank
            clear_device_cache()
            main = max(VARIANTS, key=lambda key: (np.mean(selected[key]['accuracy']), -selected[key]['epoch']))
            result = test(fold, model, fold.test, metadata, work, selected, baseline['test']['people'],
                          {row[2] for row in train_rows})
            publish_json(record, {'protocol':plan, 'selected':selected, 'validation_choice':main, 'test':result,
                                  'test_windows':len(fold.test), 'word_forms':len({row[2] for row in fold.test})})
            print(f'{held}: test', {name:[round(100*np.mean([r[k] for r in by_person.values()]),3) for k in METRICS]
                                   for name, by_person in result.items()}, flush=True)
            del model
            clear_device_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held', nargs='+', choices=STORIES, default=list(BIRCH_TRAIN))
    run(parser.parse_args().held)
