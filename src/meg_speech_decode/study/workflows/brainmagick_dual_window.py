"""Test a short word branch alongside the validation-selected BrainMagick."""

from study_paths import clear_device_cache

import argparse
import fcntl
from pathlib import Path

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
import torch
from torch import nn
from torch.nn import functional as F

from brainmagick_compact_subject import CompactBrainEncoder, OUT as ARCHITECTURE, fitted_checkpoint
from brainmagick_content import ContentFold, OUT as CONTENT, source_trials
from brainmagick_mps import (BATCH, PRE, RATE, ROOT, SHIFT, WIN, Inputs, cpu_weights,
                             publish_json, read_json, run_lock_path, save_checkpoint)
from brainmagick_word_finetune import SEED, VALIDATION_PEOPLE, bank_for, compare_top, initial
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN, STORIES, corpus
from retest_phone_qc import sha


OUT = ROOT/'brainmagick_dual_window'
LOCAL = slice(PRE-12, PRE+96)
HARD_SIZE = 16
EPOCHS, STEPS, LR = 2, 80, 1.5e-4
PHONE_WEIGHT, TEMPERATURE = .35, .10
STATS = ('words_balanced_top1', 'words_balanced_top10', 'similar_top1', 'similar_top3')
MIXES = ((0., 0.), *[(a, b) for a in (.0, .10, .25, .50) for b in (.0, .10, .25)
                      if a or b])


class ShortEncoder(nn.Module):
    def __init__(self, inputs, state, phone_state):
        super().__init__()
        self.core = CompactBrainEncoder(inputs, state).requires_grad_(False)
        self.core.layers[5:].requires_grad_(True)
        for index in ('5', '7', '9'):
            self.core.gates[index].requires_grad_(True)
        self.core.output.requires_grad_(True)
        self.phone = nn.Conv1d(320, len(phone_state['bias']), 1)
        self.phone.load_state_dict(phone_state)
        self.eval()

    def forward(self, signal, people):
        hidden = self.core.encode(signal[:, :, LOCAL], people)
        return self.core.output(hidden), self.phone(hidden)


def align_metadata(trials):
    metadata, _ = corpus()
    result = {}
    for story, entries in trials.items():
        offsets = {}
        for word in metadata[story]:
            key = (round(word['start']*RATE)-PRE, word['word'])
            if word['lemma'] is not None:
                if key in offsets:
                    raise ValueError(f'Duplicate content marker for {story}/{key}')
                offsets[key] = word
        for _, start, word in entries:
            result[story, start] = offsets[start, word]
    return result


def hard_candidates(rows, words, phonetic, limit):
    distance = process.cdist(phonetic, phonetic, scorer=Levenshtein.normalized_distance)
    starts = np.array([start for _, start in rows])
    stories = np.array([story for story, _ in rows])
    words = np.asarray(words)
    result = np.empty((len(rows), limit), dtype=np.int64)
    for i, phones in enumerate(phonetic):
        # Close pronunciations, preferring the same first phoneme for tied distances.
        same_onset = np.array([bool(phones and seq and phones[0] == seq[0]) for seq in phonetic])
        forbidden = ((stories == stories[i]) & (abs(starts-starts[i]) < WIN)) | (words == words[i])
        order = np.lexsort((abs(starts-starts[i]), ~same_onset, distance[i]))
        found = {words[i]}
        selected = []
        for other in order[~forbidden[order]]:
            if words[other] in found:
                continue
            selected.append(other)
            found.add(words[other])
            if len(selected) == limit:
                break
        if len(selected) != limit:
            raise ValueError(f'Not enough different nonoverlapping alternatives for {rows[i]}')
        result[i] = selected
    return result


class LocalBank:
    def __init__(self, fold, entries, metadata, tracks, alternatives):
        self.rows = [(s, start) for s, start, _ in entries]
        words = [w for _, _, w in entries]
        marked = [metadata[row] for row in self.rows]
        supported = np.stack([tracks[row][0][LOCAL] for row in self.rows])
        symbols = fold.phone_symbols
        indexes = np.searchsorted(symbols, supported).clip(0, len(symbols)-1)
        indexes = np.where(symbols[indexes] == supported, indexes, -1)
        self.phones = torch.as_tensor(indexes, device=fold.device)
        self.hard = hard_candidates(self.rows, words, [word['phones'] for word in marked], alternatives)
        self.labels = torch.as_tensor(np.unique(words, return_inverse=True)[1], device=fold.device)
        frames = (np.array([entry[1] for entry in entries])[:, None]
                  + np.arange(LOCAL.start, LOCAL.stop))/RATE
        starts = np.array([word['start'] for word in marked])
        ends = np.array([word['end'] for word in marked])
        mask = (frames >= starts[:, None]-1e-7) & (frames < ends[:, None]-1e-7)
        if not mask.any(1).all():
            raise ValueError('A candidate has no audio inside the local window')
        self.mask = torch.as_tensor(mask, dtype=torch.float32, device=fold.device)
        self.audio = torch.empty((len(self.rows), 1024*self.mask.shape[1]), device=fold.device)
        for offset in range(0, len(entries), 64):
            batch = self.rows[offset:offset+64]
            region = slice(offset, offset+len(batch))
            audio = fold.y(batch)[:, :, LOCAL] * self.mask[region, None, :]
            self.audio[region] = F.normalize(audio.flatten(1), dim=1)
        symbols_at_time = F.one_hot(self.phones.clamp_min(0), len(symbols)).float()
        symbols_at_time = symbols_at_time * (self.phones >= 0)[:, :, None]
        self.transcripts = (symbols_at_time.transpose(1, 2) /
                            (self.phones >= 0).sum(1).clamp_min(1)[:, None, None]).flatten(1)

    def audio_scores(self, predicted, candidates=slice(None)):
        matched = predicted.flatten(1) @ self.audio[candidates].T
        norm = predicted.square().sum(1) @ self.mask[candidates].T
        return matched/norm.clamp_min(1e-8).sqrt()

    def phone_scores(self, predicted):
        return predicted.log_softmax(dim=1).flatten(1) @ self.transcripts.T


def training_epoch(fold, model, bank, optim, rng):
    losses = []
    for _ in range(STEPS):
        chosen = rng.choice(len(bank.rows), BATCH, replace=False)
        people = rng.integers(len(fold.inputs.roster), size=BATCH)
        hard = np.take_along_axis(bank.hard[chosen],
                                  rng.integers(bank.hard.shape[1], size=(BATCH, 3)), axis=1)
        candidates = torch.as_tensor(np.unique(np.r_[chosen, hard.ravel()]), device=fold.device)
        ids = torch.as_tensor(chosen, device=fold.device)
        query = fold.x([bank.rows[i] for i in chosen], people)
        prediction, phones = model(query, torch.as_tensor(people, device=fold.device))
        audio = bank.audio_scores(prediction, candidates)/TEMPERATURE
        matching = bank.labels[ids, None] == bank.labels[candidates][None, :]
        matched = audio.masked_fill(~matching, -torch.inf).logsumexp(1)
        phonetic = F.cross_entropy(phones, bank.phones[ids], ignore_index=-1,
                                  reduction='sum')/(bank.phones[ids] >= 0).sum().clamp_min(1)
        loss = (audio.logsumexp(1)-matched).mean()+PHONE_WEIGHT*phonetic
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        losses.append(loss.detach())
    return float(torch.stack(losses).mean().item())


@torch.inference_mode()
def collect(fold, people, local, bank=None, long_model=None, short_model=None):
    for person in people:
        full, word, phone = [], [], []
        for start in range(0, len(local.rows), BATCH):
            rows = local.rows[start:start+BATCH]
            indices = np.full(len(rows), person, dtype=np.int64)
            person_ids = torch.as_tensor(indices, device=fold.device)
            signal = fold.x(rows, indices)
            if long_model is not None:
                full.append(long_model(signal, person_ids).flatten(1) @ bank.T)
            if short_model is not None:
                acoustic, phonetic = short_model(signal, person_ids)
                word.append(local.audio_scores(acoustic))
                phone.append(local.phone_scores(phonetic))
        yield tuple(torch.cat(parts) if parts else None for parts in (full, word, phone))


def standard(scores):
    return (scores-scores.mean(1, keepdim=True))/scores.std(1, keepdim=True).clamp_min(1e-5)


def tally(full, short, local, labels, indicator, weights, mixes):
    scale = full.std(1, keepdim=True)
    acoustic, phonetic = [standard(scores)*scale for scores in short]
    targets = torch.arange(len(local.rows), device=full.device)[:, None]
    alternatives = torch.as_tensor(local.hard, device=full.device)
    result = []
    for a, b in mixes:
        scores = full+a*acoustic+b*phonetic
        words = compare_top(scores, labels, indicator, full.device) @ weights
        alternative_scores = scores.gather(1, alternatives)
        higher = (alternative_scores >= scores.gather(1, targets)).sum(1).cpu().numpy()
        result.append([*words, (higher == 0) @ weights, (higher < 3) @ weights])
    return np.asarray(result)


@torch.inference_mode()
def check_future(fold, local, short):
    n = min(len(local.rows), 4)
    indices = np.arange(n)
    tag = torch.as_tensor(indices, device=fold.device)
    signal = fold.x(local.rows[:n], indices)
    changed = signal.clone()
    changed[:, :, LOCAL.stop:] = changed.roll(1, dims=0)[:, :, LOCAL.stop:]
    delta = max((base-counterfactual).abs().max().item()
                for base, counterfactual in zip(short(signal, tag), short(changed, tag), strict=True))
    if delta != 0:
        raise ValueError('The short encoder received information beyond the cutoff')
    return delta


def fit_and_select(fold, work, long, short, train, valid, valid_bank, people, protocol):
    _, labels, indicator, weights, audio = valid_bank
    baseline = [full for full, _, _ in collect(fold, people, valid, audio, long_model=long)]
    optimizer = torch.optim.AdamW((p for p in short.parameters() if p.requires_grad), lr=LR)
    rng = np.random.default_rng(SEED)
    histories = []
    picked = {}
    for epoch in range(EPOCHS+1):
        loss = training_epoch(fold, short, train, optimizer, rng) if epoch else None
        validation = []
        for long_scores, (_, acoustic, phones) in zip(
                baseline, collect(fold, people, valid, short_model=short), strict=True):
            validation.append(tally(long_scores, (acoustic, phones), valid, labels, indicator, weights, MIXES))
        values = np.mean(validation, axis=0)
        histories.append({'epoch':epoch, 'train_loss':loss, 'mixes':[
            {'audio':a, 'phone':b, **dict(zip(STATS, map(float, val), strict=True))}
            for (a, b), val in zip(MIXES, values, strict=True)]})
        for name, columns in (('primary', slice(0, 2)), ('similar', slice(2, 4))):
            means = values[:, columns].mean(1)
            idx = int(means.argmax())
            if name not in picked or means[idx] > picked[name]['criterion']+1e-8:
                saved = work/f'{name}.pt'
                save_checkpoint(saved, {'protocol':protocol, 'epoch':epoch, 'mix':MIXES[idx],
                                        'phone_symbols':fold.phone_symbols.tolist(), 'model':cpu_weights(short)})
                picked[name] = {'epoch':epoch, 'mix':MIXES[idx], 'criterion':float(means[idx]),
                                'weights_sha256':sha(saved)}
        print(f'{fold.held} epoch {epoch}: validation baseline {100*values[0, :2]} '
              f'best full {picked["primary"]["mix"]}, best similar {picked["similar"]["mix"]}', flush=True)
        publish_json(work/'validation.json', {'history':histories, 'selected':picked})
    return picked


def evaluate(fold, test, test_bank, long, short, picked, work, earlier):
    _, labels, indicator, weights, audio = test_bank
    people = list(range(len(fold.inputs.roster)))
    # Store only the score matrices to keep the expensive long forward pass paired.
    long_scores = [full for full, _, _ in collect(fold, people, test, audio, long_model=long)]
    results = {}
    for name, setup in picked.items():
        saved = torch.load(work/f'{name}.pt', map_location='cpu', weights_only=True)
        short.load_state_dict(saved['model'])
        scores_by_person = []
        for full, (_, acoustic, phones) in zip(
                long_scores, collect(fold, people, test, short_model=short), strict=True):
            scores_by_person.append(tally(full, (acoustic, phones), test, labels, indicator, weights,
                                          ((0., 0.), setup['mix'])))
        base, selected = np.asarray(scores_by_person).transpose(1, 0, 2)
        for i, participant in enumerate(fold.inputs.roster):
            reference = [earlier[participant][key] for key in STATS[:2]]
            if not np.allclose(base[i, :2], reference, atol=1e-6, rtol=0):
                raise ValueError(f'{fold.held}: baseline is not reproduced for {participant}')
        for key, data in (('baseline', base), (name, selected)):
            results[key] = {p:dict(zip(STATS, map(float, row), strict=True))
                            for p, row in zip(fold.inputs.roster, data, strict=True)}
        print(f'{fold.held}/{name}: test baseline {100*base.mean(0)} '
              f'new {100*selected.mean(0)}', flush=True)
    return results


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    OUT.mkdir(exist_ok=True)
    inputs = Inputs()
    trials, tracks, _, annotation, phone_hash = source_trials(inputs)
    prior = read_json(CONTENT/'dataset.json')
    if prior['protocol']['inputs'] != inputs.fingerprint or prior['test_trials'] != {
            key:[list(v) for v in rows] for key, rows in trials.items()}:
        raise ValueError('The BrainMagick content windows changed')
    metadata = align_metadata(trials)
    forms = {(s, start):form for rows in trials.values() for s, start, form in rows}
    people = np.sort(np.random.default_rng(SEED).choice(len(inputs.roster), VALIDATION_PEOPLE, replace=False))
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for held in stories:
            work = OUT/held
            work.mkdir(exist_ok=True)
            old = ARCHITECTURE/held/'compact_after_finetuning'
            full_path, mode = fitted_checkpoint(held)
            earlier = read_json(old/'comparison.json')
            compact_path = old/'rank16.pt'
            if earlier['protocol']['original_sha256'] != sha(full_path) or earlier['weights_sha256'] != sha(compact_path):
                raise ValueError(f'Incompatible compact checkpoint in {held}')
            protocol = {'input':inputs.fingerprint, 'annotations':annotation, 'phoneme_files':phone_hash,
                        'long_weights':earlier['weights_sha256'], 'parent':mode, 'seed':SEED,
                        'code':sha(Path(__file__)), 'epochs':EPOCHS, 'steps':STEPS, 'learning_rate':LR,
                        'short_frames':[LOCAL.start, LOCAL.stop], 'additional_hard_train':3,
                        'hard_test_size':HARD_SIZE, 'held':held,
                        'validation_people':[inputs.roster[i] for i in people],
                        'participants':inputs.roster}
            path = work/'comparison.json'
            if path.exists():
                result = read_json(path)
                if result['protocol'] != protocol or any(
                        sha(work/f'{name}.pt') != setup['weights_sha256'] for name, setup in result['selected'].items()):
                    raise ValueError(f'Existing results do not match in {held}')
                continue
            fold = ContentFold(inputs, held, trials, tracks)
            initial_model, full = initial(fold, full_path, device)
            phone_state = cpu_weights(initial_model.phone)
            del initial_model, full
            state = torch.load(compact_path, map_location='cpu', weights_only=True)['model']
            long = CompactBrainEncoder(inputs, state).to(device).eval()
            short = ShortEncoder(inputs, state, phone_state).to(device)
            del state
            train_entries = [(s, j, forms[s, j]) for s, j in fold.train]
            valid_entries = [(s, j, forms[s, j]) for s, j in fold.validation]
            train = LocalBank(fold, train_entries, metadata, tracks, alternatives=HARD_SIZE-1)
            valid = LocalBank(fold, valid_entries, metadata, tracks, alternatives=HARD_SIZE-1)
            valid_bank = bank_for(fold, valid_entries)
            picked = fit_and_select(fold, work, long, short, train, valid, valid_bank, people, protocol)
            del train, valid, valid_bank
            clear_device_cache()
            test = LocalBank(fold, fold.test, metadata, tracks, alternatives=HARD_SIZE-1)
            test_bank = bank_for(fold, fold.test)
            outcomes = evaluate(fold, test, test_bank, long, short, picked, work, earlier['test']['people'])
            result = {'protocol':protocol, 'selected':picked, 'test':outcomes, 'test_windows':len(fold.test),
                      'test_word_forms':int(test_bank[2].shape[1]), 'test_split':fold.split_counts,
                      'short_tail_max_change':check_future(fold, test, short)}
            publish_json(path, result)
            del test, test_bank, long, short
            clear_device_cache()
    print('Completed paired dual-window BrainMagick comparison', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held', nargs='+', choices=STORIES, default=list(BIRCH_TRAIN))
    run(parser.parse_args().held)
