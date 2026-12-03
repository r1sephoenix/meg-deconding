"""Test a new story and a new listener with and without the test soundtrack."""

from study_paths import WORKSPACE, clear_device_cache

import argparse
import fcntl
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn import functional as F

from brainmagick_content import ContentFold, source_trials
from brainmagick_mps import (
    BATCH, PRE, RATE, ROOT, WIN, BrainEncoder, Inputs, publish_json, read_json, run_lock_path,
)
from followup_fixed import OUT as PRETRAINED
from followup_transfer import CAL_BATCH, CAL_SECONDS, SharedFold, calibrate
from gpu_backend import requested_device, solve_ridge
from linguistic_inputs import BIRCH_TRAIN
from retest_phone_qc import sha


OUT = ROOT / 'meg_portable_transfer'
TEXT_MODEL = WORKSPACE / 'models/rubert-tiny2'
COMMON_SIZE = 5000
CONTEXT = {3: (), 5: (-1., 1.), 9: (-3., -1.5, 1.5, 3.)}
OFFSETS = sorted({0., *(offset for offsets in CONTEXT.values() for offset in offsets)})
CONTEXT_WEIGHT = .55
RANK, TICKS, PICK, SEED = 64, 6, 2, 291191
MODES = ('no_calibration', 'calibration_60s')


class Words:
    def __init__(self, forms, device, vocab=None):
        forms = np.asarray(forms)
        if vocab is None:
            vocab = np.unique(forms)
        index = {s:i for i,s in enumerate(vocab)}
        labels = np.asarray([index.get(s, -1) for s in forms])
        _, inverse, repeats = np.unique(forms, return_inverse=True, return_counts=True)
        self.w = 1. / (len(repeats) * repeats[inverse])
        self.present = labels >= 0
        self.truth = torch.as_tensor(labels, device=device)
        self.forms = len(vocab)

    @property
    def coverage(self):
        return float(self.w[self.present].sum())

    def rank(self, logits):
        order = logits.topk(min(10, logits.shape[-1]), dim=-1).indices
        return self.hits(order == self.truth[:, None])

    def hits(self, right):
        right = right.cpu().numpy()
        first, ten = right[..., 0], right.any(-1)
        return np.stack((first @ self.w, ten @ self.w), axis=-1).tolist()

    def conditional(self, logits):
        order = logits.topk(min(10, logits.shape[-1]), dim=-1).indices
        hit = (order == self.truth[:, None]).cpu().numpy()
        w = self.w[self.present] / self.coverage
        return [float(hit[self.present, 0] @ w), float(hit[self.present].any(-1) @ w)]


class TextEncoder:
    def __init__(self):
        from transformers import AutoModel, AutoTokenizer
        from wordfreq import top_n_list

        self.vocab = [w for w in top_n_list('ru', 2*COMMON_SIZE)
                      if re.fullmatch(r'[а-яё]+(?:-[а-яё]+)*', w)][:COMMON_SIZE]
        if len(set(self.vocab)) != COMMON_SIZE:
            raise ValueError('The independent word-frequency list is incomplete')
        self.tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL, trust_remote_code=False, local_files_only=True)
        self.model = AutoModel.from_pretrained(TEXT_MODEL, trust_remote_code=False, local_files_only=True,
                                               use_safetensors=True).eval()
        self.common = self.encode(self.vocab)

    @torch.inference_mode()
    def encode(self, forms):
        batches = []
        for at in range(0, len(forms), 96):
            tokens = self.tokenizer([[w] for w in forms[at:at+96]], is_split_into_words=True,
                                    padding=True, return_tensors='pt')
            hidden = self.model(**tokens).last_hidden_state
            for i in range(len(hidden)):
                which = tokens.token_to_word(i, 0)
                if which is not None:
                    raise ValueError('Unexpected initial token in the isolated text model')
                select = [j for j, word in enumerate(tokens.word_ids(i)) if word == 0]
                if not select:
                    raise ValueError('The text encoder produced an empty word')
                batches.append(hidden[i, select].mean(0))
        return torch.stack(batches)


def restore(inputs, held, device):
    work = PRETRAINED / f'transfer_{held}'
    source = work / 'best.pt'
    package = torch.load(source, map_location='cpu', weights_only=True)
    protocol = package['protocol']
    if protocol['inputs'] != inputs.fingerprint or protocol['held_out'] != held:
        raise ValueError('Frozen portable model uses a different dataset')
    training = [inputs.roster.index(p) for p in protocol['train_participants']]
    novel = [inputs.roster.index(p) for p in protocol['test_participants']]
    if len(training) != 28 or len(novel) != 7 or set(training) & set(novel):
        raise ValueError('Expected the original disjoint 28/7 listener split')
    if protocol['calibration_story'] == held or protocol['calibration_seconds'] != CAL_SECONDS:
        raise ValueError('Calibration includes the test stimulus')
    fold = SharedFold(inputs, held, training)
    fold.device = device
    fold.median = package['input_median'].numpy()
    fold.scale = package['input_iqr'].numpy()
    fold.y_mean = package['output_mean'].numpy()
    fold.y_scale = package['output_scale'].numpy()
    net = BrainEncoder(inputs.xy, 1).to(device)
    net.load_state_dict(package['weights'])
    net.eval().requires_grad_(False)
    net.subject.requires_grad_(True)
    return fold, net, training, novel, protocol['calibration_story'], source


@torch.inference_mode()
def predicted(fold, model, rows, person, transform):
    collected = []
    for point in range(0, len(rows), BATCH):
        burst = rows[point:point+BATCH]
        x = fold.x(burst, np.full(len(burst), person, dtype=np.int64))
        labels = torch.zeros(len(burst), dtype=torch.long, device=fold.device)
        collected.append(transform(model(x, labels)))
    return torch.cat(collected)


def sound(fold, rows, transform):
    return torch.cat([transform(fold.y(rows[i:i+BATCH])) for i in range(0, len(rows), BATCH)])


def word_part(value):
    return F.adaptive_avg_pool1d(value[:, :, PRE:PRE+96], TICKS).transpose(1, 2)


def compact(value):
    return F.normalize(F.avg_pool1d(value, kernel_size=6, stride=6).flatten(1), dim=-1)


def standard(value):
    return (value - value.mean(-1, keepdim=True)) / value.std(-1, keepdim=True).clamp_min(1e-5)


def gram_ridge(x, y, penalty):
    gram = x.T @ x / len(x)
    return solve_ridge(gram, x.T @ y / len(x), penalty*gram.diagonal().mean().item(), unpenalized_last=False)


class Lexical:
    def __init__(self, fold, net, train, known, encoder):
        rows = [(s, t) for s, t, _ in train]
        self.vocab, labels, counts = np.unique([w for _, _, w in train], return_inverse=True, return_counts=True)
        acoustic = sound(fold, rows, word_part)
        raw = acoustic.flatten(0, 1)
        self.center = raw.mean(0)
        raw = raw - self.center
        covariance = (raw.T @ raw / len(raw)).cpu().numpy().astype(np.float64)
        from scipy.linalg import eigh
        size = covariance.shape[0]
        _, axes = eigh((covariance+covariance.T)/2, subset_by_index=(size-RANK, size-1))
        self.axis = torch.as_tensor(axes.astype(np.float32), device=fold.device)
        z = self.project(acoustic)
        self.acoustic = F.normalize(z, dim=-1)
        label = torch.as_tensor(labels, device=fold.device)
        self.group = F.one_hot(label, num_classes=len(self.vocab)).float()
        self.count = self.group.sum(0)
        texts = encoder.encode(self.vocab.tolist()).to(fold.device)
        self.origin = texts.mean(0)
        self.text = F.normalize(texts - self.origin, dim=-1)
        self.frequent = F.normalize(encoder.common.to(fold.device) - self.origin, dim=-1)
        self.from_audio = gram_ridge(self.acoustic, self.text[label], .18)
        rng = np.random.default_rng(SEED)
        participants = rng.choice(known, PICK, replace=False)
        known_signals = []
        for person in participants:
            known_signals.append(predicted(fold, net, rows, person,
                                           lambda signal: F.normalize(self.project(word_part(signal)), dim=-1)))
        self.from_meg = gram_ridge(torch.cat(known_signals), self.text[label].repeat(PICK, 1), .23)
        self.prior = counts

    def project(self, sequence):
        return ((sequence - self.center) @ self.axis).flatten(1)

    def evaluate(self, sequence, standard_words, common_words):
        z = F.normalize(self.project(sequence), dim=-1)
        isolated = z @ self.acoustic.T
        weigh = (isolated / .12).softmax(-1) @ self.group / self.count
        acoustic = weigh.clamp_min(1e-20).log()
        audio = F.normalize(z @ self.from_audio, dim=-1)
        learned = F.normalize(z @ self.from_meg, dim=-1)
        right = {
            'training_templates': acoustic,
            'training_audio_to_text': audio @ self.text.T,
            'training_meg_to_text': learned @ self.text.T,
            'training_combined': .50 * standard(acoustic) + .25 * standard(audio @ self.text.T)
                                 + .25 * standard(learned @ self.text.T),
            'training_frequency': torch.as_tensor(self.prior, device=sequence.device).expand(len(z), -1),
            'common_audio_to_text': audio @ self.frequent.T,
            'common_meg_to_text': learned @ self.frequent.T,
            'common_combined': .50 * standard(audio @ self.frequent.T) + .50 * standard(learned @ self.frequent.T),
        }
        result = {}
        for key, values in right.items():
            words = common_words if key.startswith('common') else standard_words
            result[key] = {'all': words.rank(values), 'in_vocabulary': words.conditional(values)}
        return result


class Context:
    def __init__(self, fold, entries, roster):
        self.fold = fold
        self.rows = [(s, t) for s,t,_ in entries]
        self.stem = np.asarray([t for _,t in self.rows])
        self.allowed = {}
        self.audio = {}
        story = fold.held
        inputs = fold.inputs
        for offset in OFFSETS:
            start = self.stem + round(offset*RATE)
            valid = (start >= 0) & (start + WIN <= len(inputs.audio[story]))
            for p in roster:
                name = inputs.roster[p]
                clock = inputs.clocks[name, story]
                first = np.rint(RATE*(clock['offset_s']+clock['scale']*start/RATE))
                valid &= (first >= 0) & (first + WIN <= len(inputs.meg[name, story]))
            ids = np.flatnonzero(valid)
            if offset == 0. and len(ids) != len(self.stem):
                raise ValueError('The base content-word benchmark changed')
            self.allowed[offset] = (torch.as_tensor(ids, device=fold.device),
                                    [(story, int(t)) for t in start[ids]])
            self.audio[offset] = sound(fold, self.allowed[offset][1], compact)
        self.words = Words([w for _,_,w in entries], fold.device)
        names, index = np.unique([w for _,_,w in entries], return_inverse=True)
        self.group = F.one_hot(torch.as_tensor(index, device=fold.device), num_classes=len(names)).float()

    def score(self, net, person, base):
        raw = {0.: standard(base @ self.audio[0.].T)}
        for offset, (ids, rows) in self.allowed.items():
            if offset == 0.:
                continue
            guess = predicted(self.fold, net, rows, person, compact)
            value = standard(guess @ self.audio[offset].T)
            rows = torch.zeros((len(ids), len(self.stem)), device=self.fold.device)
            rows.index_copy_(1, ids, value)
            table = torch.zeros_like(raw[0.])
            table.index_copy_(0, ids, rows)
            raw[offset] = table
        result = {}
        for length, offsets in CONTEXT.items():
            values = raw[0.] + CONTEXT_WEIGHT*sum(raw[o] for o in offsets)
            types = (values / .7).softmax(-1) @ self.group / self.group.sum(0)
            segments = values.topk(10, dim=-1).indices
            index = torch.arange(len(self.stem), device=self.fold.device)
            result[str(length)] = {'words': self.words.rank(types),
                                   'clips': self.words.hits(segments == index[:, None])}
        return result


def run(stories, out=OUT):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials, tracks, _, annotations, phones = source_trials(inputs)
    encoder = TextEncoder()
    out.mkdir(parents=True, exist_ok=True)
    labels = {(s,t): w for entries in trials.values() for s,t,w in entries}
    text_hash = sha(TEXT_MODEL / 'model.safetensors')
    with run_lock_path(out).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for held in stories:
            fold, model, known, novel, calibration_story, source = restore(inputs, held, device)
            path = out / f'{held}.json'
            protocol = {'code': sha(Path(__file__)), 'weights': sha(source), 'annotations': annotations,
                        'phones': phones, 'text': text_hash, 'calibration_story': calibration_story,
                        'context_weight': CONTEXT_WEIGHT, 'common_vocabulary': COMMON_SIZE}
            if path.exists():
                if read_json(path)['protocol'] != protocol:
                    raise ValueError(f'{held}: incompatible prior experiment')
                continue
            split = ContentFold(inputs, held, trials, tracks)
            train = [(s,t,labels[s,t]) for s,t in split.train]
            test = trials[held]
            text = Lexical(fold, model, train, known, encoder)
            forms = [w for _,_,w in test]
            head = Words(forms, device, text.vocab)
            broad = Words(forms, device, encoder.vocab)
            print(f'{held}: fixed vocabulary coverage {100*head.coverage:.1f}% / '
                  f'{100*broad.coverage:.1f}%', flush=True)
            if min(head.coverage, broad.coverage) <= 0.:
                raise ValueError('No covered words for the text-only test')
            bank = Context(fold, test, novel)
            calibration = [(s,t) for s,t in fold.train if s == calibration_story and t + WIN <= RATE*CAL_SECONDS]
            if len(calibration) < CAL_BATCH:
                raise ValueError('Insufficient synchronized calibration data')
            subject = model.subject.detach().clone()
            rows = [(s,t) for s,t,_ in test]

            def encode_both(value):
                return torch.cat((compact(value), word_part(value).flatten(1)), dim=-1)

            record, losses = {}, {}
            for p in novel:
                name = inputs.roster[p]
                person = {}
                with torch.no_grad():
                    model.subject.copy_(subject)
                for mode in MODES:
                    if mode == 'calibration_60s':
                        losses[name] = calibrate(fold, model, p, calibration)
                    q = predicted(fold, model, rows, p, encode_both)
                    width = bank.audio[0.].shape[-1]
                    clip, word = q.split((width, q.shape[1]-width), dim=-1)
                    lexical = text.evaluate(word.reshape(len(q), TICKS, -1), head, broad)
                    context = bank.score(model, p, clip)
                    person[mode] = {'waveform_available': context, 'waveform_unavailable': lexical}
                record[name] = person
                print(f'{held}: finished two conditions for {len(record)}/{len(novel)} novel listeners', flush=True)
            publish_json(path, {'protocol': protocol, 'held': held, 'listeners_excluded': list(record),
                               'training_listeners': len(known), 'test_windows': len(test),
                               'training_vocabulary': head.forms, 'training_coverage': head.coverage,
                               'common_vocabulary': broad.forms, 'common_coverage': broad.coverage,
                               'offset_support': {str(k): len(v[1]) for k,v in bank.allowed.items()},
                               'calibration_seconds': CAL_SECONDS, 'calibration_windows': len(calibration),
                               'calibration_loss': losses, 'results': record})
            del text, bank, model, fold, split
            clear_device_cache()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--held', nargs='+', choices=BIRCH_TRAIN, default=list(BIRCH_TRAIN))
    ap.add_argument('--output', type=Path, default=OUT)
    args = ap.parse_args()
    run(args.held, args.output)
