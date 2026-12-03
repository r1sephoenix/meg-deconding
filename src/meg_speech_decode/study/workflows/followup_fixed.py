"""Fixed-checkpoint controls for matched audio banks, pooling and short offsets."""

from study_paths import WORKSPACE, clear_device_cache

import argparse
import fcntl
import hashlib
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.stats import hypergeom
import torch

from brainmagick_mps import PRE, RATE, WIN, WAVS, ROOT, Fold, Inputs, publish_json, read_json, run_lock_path
from gpu_backend import requested_device
from retest_phone_qc import SOURCE
from retest_retrieval import CHECKPOINTS, Retrieval, common_query_ids


OUT = ROOT / 'followups'
CACHE = WORKSPACE / 'cache/MEG_followups_fixed_scores'
BANK = 32
SIZES = (1, 2, 4, 8, 16, 35)
REPEATS = 120
OFFSETS_MS = (-600, -400, -200, -100, -50, 0, 50, 100, 200, 400, 600)
OFFSETS = tuple(round(ms * RATE / 1000) for ms in OFFSETS_MS)
FINE_OFFSETS = (-4, -2, 2, 4)
FINE_OFFSETS_MS = tuple(round(sample * 1000 / RATE, 1) for sample in FINE_OFFSETS)
ALL_OFFSETS_MS = tuple(sorted(OFFSETS_MS + FINE_OFFSETS_MS))
K = (1, 10)


def paths(story):
    return CHECKPOINTS / story / 'best.pt', CHECKPOINTS / story / 'report.json'


def fixed_report(inputs, story):
    checkpoint, source = paths(story)
    report = read_json(source)
    if report['protocol']['inputs'] != inputs.fingerprint:
        raise ValueError(f'Original BrainMagick inputs have changed: {story}')
    return checkpoint, report, {'weights_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                                'inputs': inputs.fingerprint, 'epoch': report['extended']['epoch']}


def get_scores(inputs, story, device):
    file = CACHE / f'{story}.npy'
    meta = file.with_suffix('.json')
    checkpoint, prior, key = fixed_report(inputs, story)
    fold = Fold(inputs, story)
    starts = np.array([start for _, start, _ in fold.test])
    n = len(starts)
    if file.exists() and meta.exists() and read_json(meta) == key:
        return fold, starts, np.load(file, mmap_mode='r'), key
    reader = Retrieval(fold, device, checkpoint)
    pending = file.with_suffix('.pending.npy')
    result = np.lib.format.open_memmap(pending, mode='w+', dtype=np.float32,
                                      shape=(len(inputs.roster), n, n))
    known = {row['participant']: row for row in prior['extended']['results']}
    rows = np.arange(n)
    for i, person in enumerate(inputs.roster):
        scores = reader.scores(i, rows)
        measured = reader.metrics(scores, rows)
        if any(abs(val - known[person][name]) > 1.1 / n for name, val in measured.items()):
            raise ValueError(f'{story}/{person}: re-scoring deviates by more than one event')
        result[i] = scores.cpu().numpy()
        if i == 0 or (i + 1) % 10 == 0:
            print(f'{story}: scored {i+1}/{len(inputs.roster)} participants', flush=True)
    result.flush()
    del result
    pending.replace(file)
    publish_json(meta, key)
    return fold, starts, np.load(file, mmap_mode='r'), key


def descriptors(fold, starts):
    ordered = sorted((r for r in fold.inputs.events if r['story_id'] == fold.held),
                     key=lambda r: float(r['audio_start_s']))
    onset = np.array([float(r['audio_start_s']) for r in ordered])
    ends = np.array([float(r['audio_end_s']) for r in ordered])
    keys = np.rint(onset * RATE).astype(int) - PRE
    locate = {key: i for i, key in enumerate(keys)}
    ix = np.array([locate[s] for s in starts])
    if [ordered[i]['word'].casefold() for i in ix] != [word for _, _, word in fold.test]:
        raise ValueError(f'{fold.held}: word timings do not match BrainMagick candidates')
    timings = np.column_stack((ends - onset, np.r_[0., np.maximum(onset[1:] - ends[:-1], 0.)],
                              np.r_[np.maximum(onset[1:] - ends[:-1], 0.), 0.]))[ix]
    transformed = np.log1p(np.maximum(timings, 0.) * 100)
    span = np.quantile(transformed, .75, axis=0) - np.quantile(transformed, .25, axis=0)
    timing_features = transformed / np.maximum(span, .5)
    sr, wav = wavfile.read(SOURCE[fold.held])
    pcm = wav.astype(np.float32)
    if np.issubdtype(wav.dtype, np.integer):
        pcm /= max(abs(np.iinfo(wav.dtype).min), np.iinfo(wav.dtype).max)
    if pcm.ndim == 2:
        pcm = pcm.mean(1)
    cumulative = np.r_[0., np.cumsum(pcm**2, dtype=np.float64)]
    bins = np.rint((starts[:, None] / RATE + np.arange(31) / 10) * sr).astype(int)
    bins = bins.clip(0, len(pcm))
    means = np.diff(cumulative[bins], axis=1) / np.maximum(np.diff(bins, axis=1), 1)
    envelope = np.log(np.sqrt(np.maximum(means, 0.)) + 1e-5)
    envelope = (envelope - envelope.mean(axis=1, keepdims=True)) / envelope.std(axis=1, keepdims=True).clip(.25)
    return timings, timing_features, envelope


def ranks_from_scores(scores, target, columns=None):
    value = np.take_along_axis(scores, target[:, None], axis=1)
    columns = np.arange(scores.shape[1]) if columns is None else columns
    return (scores > value) | ((scores == value) & (columns < target[:, None]))


def match_banks(fold, starts, scores):
    times_s, timing, env = descriptors(fold, starts)
    td = ((timing[:, None] - timing[None, :]) ** 2).mean(2)
    ed = np.maximum(0, (env**2).mean(1)[:, None] + (env**2).mean(1)[None, :]
                    - 2 * (env @ env.T) / env.shape[1])
    distance = (td + ed) / 2
    allowed = np.abs(starts[:, None] - starts[None, :]) >= WIN
    count = allowed.sum(1)
    if count.min() < BANK - 1:
        raise ValueError('Too few eligible nonoverlapping alternatives')
    matched = np.argsort(np.where(allowed, distance, np.inf), axis=1, stable=True)[:, :BANK-1]
    n = len(starts)
    q = np.arange(n)
    table = {(int(size), k): hypergeom.cdf(k-1, size, np.arange(size+1), BANK-1)
             for size in np.unique(count) for k in K}
    people = {}
    for i, name in enumerate(fold.inputs.roster):
        before = ranks_from_scores(scores[i], q)
        bmatched = before[q[:, None], matched].sum(1)
        bevery = (before & allowed).sum(1)
        people[name] = {
            'matched': {str(k): float((bmatched < k).mean()) for k in K},
            'uniform': {str(k): float(np.mean([table[int(c),k][b] for c,b in zip(count, bevery, strict=True)]))
                        for k in K},
        }
    features = {}
    for j, name in enumerate(('duration', 'pause_before', 'pause_after')):
        diffs = np.abs(times_s[:, None, j] - times_s[None, :, j]) * 1000
        features[name + '_absolute_difference_ms'] = {
            'matched': float(diffs[q[:, None], matched].mean()),
            'uniform': float(((diffs * allowed).sum(1) / count).mean()),
        }
    features['envelope_mean_square_distance'] = {
        'matched': float(ed[q[:, None], matched].mean()),
        'uniform': float(((ed * allowed).sum(1) / count).mean()),
    }
    return {'candidates_per_query': BANK, 'query_count': n, 'participants': people,
            'acoustic_balance': features, 'eligible_alternatives': [int(count.min()), int(count.max())]}


def draw_groups(n):
    rng = np.random.default_rng(271126)
    groups = {}
    for size in SIZES:
        if size == 1:
            groups[size] = [[i] for i in range(n)]
        elif size == n:
            groups[size] = [list(range(n))]
        else:
            selected = set()
            while len(selected) < REPEATS:
                selected.add(tuple(sorted(rng.choice(n, size, replace=False).tolist())))
            groups[size] = [list(group) for group in sorted(selected)]
    return groups


def pooled_scores(scores, device):
    people, n, _ = scores.shape
    flat = torch.tensor(np.asarray(scores).reshape(people, -1), device=device)
    q = torch.arange(n, device=device)
    summaries = {}
    for size, groups in draw_groups(people).items():
        indices = torch.tensor(groups, device=device)
        weights = torch.zeros(len(groups), people, device=device)
        weights.scatter_(1, indices, 1. / size)
        results = {str(k): [] for k in K}
        for w in weights.split(10):
            pooled = (w @ flat).reshape(len(w), n, n)
            target = pooled[:, q, q][:, :, None]
            better = (pooled > target) | ((pooled == target) & (q[None, :] < q[:, None]))
            rank = better.sum(2, dtype=torch.int32)
            for k in K:
                results[str(k)].extend((rank < k).float().mean(1).cpu().tolist())
        summaries[str(size)] = {'groups': groups, 'scores': results}
    return {'scores': summaries, 'uncertainty': 'descriptive spread of reused random groups, not a population interval'}


def aligned(inputs, story, device):
    fold, starts, scores, key = get_scores(inputs, story, device)
    output = OUT / f'aligned_{story}.json'
    if output.exists() and read_json(output)['protocol'] == key:
        print(f'{story}: aligned controls already complete', flush=True)
        return
    matched = match_banks(fold, starts, scores)
    pooled = pooled_scores(scores, device)
    publish_json(output, {'protocol': key, 'matching': matched, 'pooling': pooled})
    print(f'{story}: completed matched banks and participant pooling', flush=True)


def shifts(inputs, story, device, fine=False):
    checkpoint, _, key = fixed_report(inputs, story)
    fold = Fold(inputs, story)
    reader = Retrieval(fold, device, checkpoint)
    selected = common_query_ids(fold, reader.starts, OFFSETS)
    prefix = 'fine' if fine else 'millisecond'
    samples = FINE_OFFSETS if fine else OFFSETS
    milliseconds = FINE_OFFSETS_MS if fine else OFFSETS_MS
    output = OUT / f'{prefix}_{story}.json'
    key = {**key, 'offset_ms': list(milliseconds), 'offset_samples': list(samples)}
    if output.exists():
        report = read_json(output)
        if report['protocol'] != key:
            raise ValueError(f'Incompatible offset report: {story}')
        if report['query_indices'] != selected.tolist():
            raise ValueError(f'Different query support: {story}')
    else:
        report = {'protocol': key, 'query_indices': selected.tolist(), 'participants': {}}
    baseline = np.load(CACHE / f'{story}.npy', mmap_mode='r')
    if read_json((CACHE / f'{story}.npy').with_suffix('.json')) != fixed_report(inputs, story)[2]:
        raise ValueError('Stale aligned cache')
    for i, name in enumerate(inputs.roster):
        results = report['participants'].setdefault(name, {})
        for ms, sample in zip(milliseconds, samples, strict=True):
            if str(ms) in results:
                continue
            values = (reader.scores(i, selected, offset_samples=sample) if sample
                      else torch.as_tensor(np.array(baseline[i][selected]), device=device))
            results[str(ms)] = reader.metrics(values, selected)
        publish_json(output, report)
        if i == 0 or (i+1) % 5 == 0:
            print(f'{story}: {prefix} offsets {i+1}/{len(inputs.roster)}', flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('aligned', 'shifts', 'refine'))
    parser.add_argument('--held', choices=WAVS)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    print(f'Fixed-checkpoint {args.mode} ready, waiting for MPS', flush=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        device = requested_device('mps')
        data = Inputs()
        for story in [args.held] if args.held else WAVS:
            if args.mode == 'aligned':
                aligned(data, story, device)
            else:
                shifts(data, story, device, fine=args.mode == 'refine')
            clear_device_cache()
    print(f'Completed fixed-checkpoint {args.mode} controls', flush=True)


if __name__ == '__main__':
    main()
