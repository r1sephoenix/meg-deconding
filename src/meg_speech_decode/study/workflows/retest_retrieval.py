"""Re-score fixed BrainMagick checkpoints with matched banks and displaced MEG."""

from study_paths import clear_device_cache

import argparse
import fcntl
import hashlib

import numpy as np
from scipy.stats import hypergeom
import torch
from torch.nn import functional as F

from brainmagick_mps import (BATCH, RATE, SHIFT, WIN, WAVS, ROOT, BrainEncoder,
                             Inputs, Fold, publish_json, read_json, run_lock_path)
from gpu_backend import requested_device


OUT = ROOT / 'retests'
CHECKPOINTS = ROOT / 'brainmagick_mps_30'
BANK_SIZE = 256
OFFSETS = (-60, -45, -30, -15, 0, 15, 30, 45, 60)
K = (1, 10)


def common_query_ids(fold, starts, offsets_samples=None):
    data = fold.inputs
    observed = np.ones(len(starts), dtype=bool)
    if offsets_samples is None:
        offsets_samples = [offset * RATE for offset in OFFSETS]
    for offset in offsets_samples:
        shifted = starts + offset
        observed &= (shifted >= 0) & (shifted + WIN <= len(data.audio[fold.held]))
        for person in data.roster:
            clock = data.clocks[person, fold.held]
            first = np.rint(RATE * (clock['offset_s'] + clock['scale'] * (shifted / RATE)))
            observed &= (first >= 0) & (first + WIN <= len(data.meg[person, fold.held]))
    if not observed.any():
        raise ValueError(f'{fold.held}: no queries remain for all time shifts')
    return np.flatnonzero(observed)


class Banks:
    """Expected retrieval across every uniform bank of the requested size."""

    def __init__(self, starts):
        separation = np.abs(starts[:, None] - starts)
        admissible = separation >= WIN
        np.fill_diagonal(admissible, True)
        self.admissible = admissible
        self.no_overlap_size = admissible.sum(axis=1)
        sizes = np.unique(np.append(self.no_overlap_size, len(starts)))
        if sizes.min() < BANK_SIZE:
            raise ValueError('Matched bank size exceeds the eligible bank')
        self.lookup = {
            (int(n), k): hypergeom.cdf(k - 1, n - 1, np.arange(n), BANK_SIZE - 1)
            for n in sizes for k in K
        }

    def expected(self, sizes, better):
        values = {}
        for k in K:
            probabilities = np.empty(len(better))
            for n in np.unique(sizes):
                subset = sizes == n
                probabilities[subset] = self.lookup[int(n), k][better[subset]]
            values[f'segments_top{k}'] = float(probabilities.mean())
        return values

    def compare(self, order):
        n = len(order)
        target = np.arange(n)[:, None]
        better_position = (order == target).argmax(axis=1)
        before_target = np.arange(n)[None, :] < better_position[:, None]
        better_admissible = (before_target & self.admissible[target, order]).sum(axis=1)
        every = np.full(n, n)
        return {
            'uniform_256': self.expected(every, better_position),
            'non_overlapping_256': self.expected(self.no_overlap_size, better_admissible),
            'all_non_overlapping': {f'segments_top{k}': float(np.mean(better_admissible < k)) for k in K},
        }


class Retrieval:
    def __init__(self, fold, device, checkpoint=None, *, model=None):
        self.fold, self.device = fold, device
        data = fold.inputs
        fold.device = device
        if (checkpoint is None) == (model is None):
            raise ValueError('Pass either a saved checkpoint or a model with fitted normalization')
        if model is None:
            params = torch.load(checkpoint, map_location='cpu', weights_only=True)
            if (params['held'] != fold.held or params['subjects'] != data.roster
                    or params['channels'] != data.channels):
                raise ValueError(f'Checkpoint does not match {fold.held}')
            fold.median, fold.scale = [params[key].numpy() for key in ('input_median', 'input_iqr')]
            fold.y_mean, fold.y_scale = [params[key].numpy() for key in ('output_mean', 'output_scale')]
            model = BrainEncoder(data.xy, len(data.roster)).to(device)
            weights = params['model']
            if params.get('phone_symbols'):
                auxiliary = {'phone.weight', 'phone.bias', 'traits.weight', 'traits.bias'}
                if not auxiliary.issubset(weights):
                    raise ValueError('Incomplete phoneme-supervision checkpoint')
                weights = {name: value for name, value in weights.items() if name not in auxiliary}
            model.load_state_dict(weights)
        self.model = model
        self.model.eval()
        self.starts = np.array([start for _, start, _ in fold.test])
        vocab, words = np.unique([word for _, _, word in fold.test], return_inverse=True)
        self.words = torch.as_tensor(words, device=device)
        self.indicator = F.one_hot(torch.from_numpy(words), num_classes=len(vocab)).float().to(device)
        self.candidates = torch.empty((len(self.starts), 1024 * (WIN - SHIFT)), device=device)
        for i in range(0, len(self.starts), 128):
            rows = [(fold.held, int(t)) for t in self.starts[i:i + 128]]
            self.candidates[i:i + len(rows)] = F.normalize(fold.y(rows).flatten(1), dim=1)

    @torch.inference_mode()
    def scores(self, person, indices, offset=0, *, offset_samples=None, model_index=None):
        result = []
        displacement = round(offset * RATE) if offset_samples is None else offset_samples
        starts = self.starts[indices] + displacement
        for at in range(0, len(starts), BATCH):
            rows = [(self.fold.held, int(t)) for t in starts[at:at + BATCH]]
            people = np.full(len(rows), person, dtype=np.int64)
            model_people = people if model_index is None else np.full_like(people, model_index)
            encoded = self.model(self.fold.x(rows, people), torch.as_tensor(model_people, device=self.device))
            result.append(encoded.flatten(1) @ self.candidates.T)
        scores = torch.cat(result)
        if not torch.isfinite(scores).all().item():
            raise FloatingPointError('Nonfinite retrieval scores')
        return scores

    def metrics(self, scores, indices, order=None, *, balanced_words=False):
        target = torch.as_tensor(indices, device=self.device)
        word = self.words[target]
        if order is None:
            order = torch.argsort(scores, dim=1, descending=True)
        ranked_words = torch.argsort(scores.softmax(1) @ self.indicator, dim=1, descending=True)
        result = {}
        for name, ranking, truth in (('segments', order, target), ('words', ranked_words, word)):
            matches = ranking[:, :max(K)] == truth[:, None]
            if balanced_words and name == 'words':
                labels = truth.cpu().numpy()
                appearances = np.bincount(labels)
                present = appearances > 0
            for k in K:
                hits = matches[:, :k].any(1).float()
                result[f'{name}_top{k}'] = float(hits.mean().item())
                if balanced_words and name == 'words':
                    correct = np.bincount(labels, weights=hits.cpu().numpy())
                    result[f'words_balanced_top{k}'] = float((correct[present] / appearances[present]).mean())
        return result


def run(inputs, story, device, banks_only):
    fold = Fold(inputs, story)
    prior = read_json(CHECKPOINTS / story / 'report.json')
    checkpoint = CHECKPOINTS / story / 'best.pt'
    if prior['protocol']['inputs'] != inputs.fingerprint:
        raise ValueError(f'The original inputs have changed for {story}')
    metadata = {
        'story': story, 'inputs': inputs.fingerprint,
        'weights_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'epoch': prior['extended']['epoch'], 'shift_s': list(OFFSETS),
        'bank_size': BANK_SIZE, 'device': str(device),
    }
    output = OUT / f'retrieval_{story}.json'
    consumer = Retrieval(fold, device, checkpoint)
    complete = np.arange(len(consumer.starts))
    common = common_query_ids(fold, consumer.starts)
    banks = Banks(consumer.starts)
    if output.exists():
        report = read_json(output)
        if report['protocol'] != metadata or report['common_query_ids'] != common.tolist():
            raise ValueError(f'Cannot resume outputs from an incompatible run: {output}')
    else:
        report = {
            'protocol': metadata, 'queries_full': len(complete),
            'common_query_ids': common.tolist(),
            'non_overlapping_pool_range': [int(banks.no_overlap_size.min()), int(banks.no_overlap_size.max())],
            'participants': {},
        }
    reference = {row['participant']: row for row in prior['extended']['results']}
    for i, person in enumerate(inputs.roster):
        result = report['participants'].get(person, {})
        if 'banks' not in result:
            aligned = consumer.scores(i, complete)
            ranks = torch.argsort(aligned, dim=1, descending=True)
            full_metrics = consumer.metrics(aligned, complete, order=ranks)
            for key, value in full_metrics.items():
                if abs(reference[person][key] - value) > 1.1 / len(complete):
                    raise ValueError(f'Re-scoring differs by over one event for {story}/{person}/{key}')
            result['banks'] = {'full': full_metrics, **banks.compare(ranks.cpu().numpy())}
            query = torch.as_tensor(common, device=device)
            result['alignment'] = {'0': consumer.metrics(aligned[query], common, ranks[query])}
            report['participants'][person] = result
            publish_json(output, report)
        if not banks_only:
            for offset in (s for s in OFFSETS if str(s) not in result['alignment']):
                shifted = consumer.scores(i, common, offset)
                result['alignment'][str(offset)] = consumer.metrics(shifted, common)
            publish_json(output, report)
        if (i + 1) % 5 == 0 or i == 0:
            print(f'{story} {i + 1}/{len(inputs.roster)} valid fixed-checkpoint results', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held', choices=WAVS)
    parser.add_argument('--banks-only', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = requested_device('mps')
        print(f'Backend: {device}', flush=True)
        inputs = Inputs()
        for story in [args.held] if args.held else WAVS:
            run(inputs, story, device, args.banks_only)
            clear_device_cache()
    print('Retrieval re-scoring complete', flush=True)


if __name__ == '__main__':
    main()
