"""Measure held-out MEG prediction gain from word embeddings after acoustic/phone controls."""

from study_paths import WORKSPACE, clear_device_cache

import csv
import fcntl
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile
import torch

from brainmagick_mps import EVENTS, WAVS, publish_json, read_json, run_lock_path
from gpu_backend import requested_device
from retest_phone_qc import (ANCHORED_INTERVALS, ANCHORED_MANIFEST, MANNERS, REFERENCE, SOURCE,
                             anchored_grids, original_phones, phone, sha)
from retest_retrieval import OUT
from retest_word_timing import augment, fit, split_stats
from word_decode import Data, QC, TARGETS


RATE = 25
AUDIO_RATE = 16_000
LAGS = np.arange(-2, 16)
N_EMBEDDING = 24
N_BANDS = 12
ALPHAS = (1e-3, 1e-2, 1e-1, 1., 10.)
PHONES = [p for values in MANNERS.values() for p in values.split()]
STORIES = tuple(WAVS)
KINDS = ('original', 'anchored_cv')
CACHE = WORKSPACE / 'cache/MEG_mtrf_study_25hz'


def acoustic_features(wav, grid):
    rate, raw = wavfile.read(wav)
    samples = raw.astype(np.float32)
    if np.issubdtype(raw.dtype, np.integer):
        samples /= max(abs(np.iinfo(raw.dtype).min), np.iinfo(raw.dtype).max)
    if samples.ndim == 2:
        samples = samples.mean(1)
    from math import gcd
    common = gcd(rate, AUDIO_RATE)
    samples = signal.resample_poly(samples, AUDIO_RATE // common, rate // common)
    frequencies, times, frames = signal.stft(samples, fs=AUDIO_RATE, nperseg=400, noverlap=240,
                                             nfft=512, boundary='zeros', padded=True)
    mel = 2595 * np.log10(1 + frequencies / 700)
    edges = np.linspace(*(2595 * np.log10(1 + np.array([60, 7800]) / 700)), N_BANDS + 2)
    weights = np.maximum(0., np.minimum((mel[None, :] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None],
                                      (edges[2:, None] - mel[None, :]) / (edges[2:] - edges[1:-1])[:, None]))
    power = weights @ np.abs(frames) ** 2
    bands = np.log(power + 1e-8)
    change = np.maximum(0., np.diff(bands, axis=1, prepend=bands[:, :1]))
    envelope = np.log(np.abs(frames).sum(axis=0) + 1e-6)
    values = np.vstack((bands, change, envelope))
    return np.column_stack([np.interp(grid, times, component) for component in values]).astype(np.float32)


def phone_features(phones, n):
    occupation = np.zeros((n, len(PHONES) + 1), dtype=np.float32)
    onsets = np.zeros((n, len(MANNERS)), dtype=np.float32)
    manners = list(MANNERS)
    for start, end, label in phones:
        base, manner, soft = phone(label)
        a, b = start * RATE, end * RATE
        ix = np.arange(max(0, int(np.floor(a))), min(n, int(np.ceil(b))))
        portion = np.maximum(0., np.minimum(ix + 1, b) - np.maximum(ix, a))
        occupation[ix, PHONES.index(base)] += portion
        if soft:
            occupation[ix, -1] += portion
        onset = int(np.floor(a))
        if 0 <= onset < n:
            onsets[onset, manners.index(manner)] += 1
    return np.column_stack((occupation, onsets))


def lexical_features(rows, targets, directions, n):
    control = np.zeros((n, 3), dtype=np.float32)
    embeddings = np.zeros((n, N_EMBEDDING), dtype=np.float32)
    for row in rows:
        a, b = float(row['audio_start_s']), float(row['audio_end_s'])
        sample = int(np.floor(a * RATE))
        if not 0 <= sample < n:
            raise ValueError('Word onset outside audio')
        control[sample] += (1., b - a, len(row['word']))
        embeddings[sample] += targets[row['story_id'], row['token_id']] @ directions
    return control, embeddings


def audio_inputs():
    quality = read_json(OUT / 'phone_boundary_check_anchored.json')
    original_reference = read_json(REFERENCE)['stories']
    manifest = read_json(ANCHORED_MANIFEST)
    intervals = read_json(ANCHORED_INTERVALS)
    alignment_hash = sha(ANCHORED_INTERVALS)
    with EVENTS.open(encoding='utf-8-sig', newline='') as f:
        table = list(csv.DictReader(f))
    with np.load(TARGETS, allow_pickle=False) as data:
        keys = zip(data['story_id'].tolist(), data['token_id'].tolist(), strict=True)
        targets = dict(zip(keys, data['embedding'], strict=True))
        revision = data['revision'].item()
    # The projection is fixed independently of all MEG and test stories.
    random = np.random.default_rng(271126)
    directions = np.linalg.qr(random.standard_normal((len(next(iter(targets.values()))), N_EMBEDDING)))[0]
    signals = {}
    for story in STORIES:
        rows = [r for r in table if r['story_id'] == story]
        wav = SOURCE[story]
        if sha(wav) != quality['stories'][story]['source_audio_sha256']:
            raise ValueError(f'{story}: source waveform changed after phone audit')
        duration = original_reference[story]['stimulus_duration_s']
        grid = np.arange(int(np.floor(duration * RATE))) / RATE
        original, refs = original_phones(story, rows, original_reference[story])
        grids = list(anchored_grids(story, refs, manifest, intervals))
        if (len(grids) != quality['stories'][story]['chunks_aligned']
                or alignment_hash != quality['stories'][story]['alternate_alignment_sha256']):
            raise ValueError(f'{story}: the available acoustic alignments changed after QC')
        alternate = sorted(interval for _, phones, _ in grids for interval in phones)
        shared = acoustic_features(wav, grid)
        timing, lexical = lexical_features(rows, targets, directions, len(grid))
        signals[story] = {
            kind: np.column_stack((shared, phone_features(phones, len(grid)), timing, lexical))
            for kind, phones in zip(KINDS, (original, alternate), strict=True)
        }
        print(f'{story}: acoustic, timing, phonetic and word features constructed', flush=True)
    return signals, revision


def align_meg(data, story, n_audio):
    clocks = {}
    length = []
    limit = n_audio
    for i, person in enumerate(data.people):
        c = read_json(QC / f'{person}_{story}_raw_tsss_mc_trans.json')['alignment']
        n = len(data.stream(story, i))
        length.append(n)
        max_sample = ((n - 1) / 50 - c['offset_s']) / c['scale'] * RATE
        limit = min(limit, int(np.floor(max_sample)) + 1)
        if c['offset_s'] < 0:
            raise ValueError(f'{story}: a participant starts after the audio onset')
        clocks[person] = c
    if limit < 2 * RATE:
        raise ValueError(f'{story}: no shared audio/MEG range')
    path = CACHE / f'{story}.npy'
    info = {
        'participants': data.people, 'channels': data.channels, 'length': length,
        'samples': limit, 'clocks': clocks, 'rate': RATE,
    }
    identity = path.with_suffix('.json')
    if path.exists() and identity.exists() and read_json(identity) == info:
        return np.load(path, mmap_mode='r')
    temp = path.with_suffix('.pending.npy')
    result = np.lib.format.open_memmap(temp, mode='w+', dtype=np.float32,
                                      shape=(limit, len(data.people) * len(data.channels)))
    audio_time = np.arange(limit) / RATE
    for i, person in enumerate(data.people):
        raw = signal.resample_poly(data.stream(story, i), 1, 2, axis=0).astype(np.float32)
        c = clocks[person]
        continuous = (c['offset_s'] + c['scale'] * audio_time) * RATE
        left = np.floor(continuous).astype(int)
        right = np.minimum(left + 1, len(raw) - 1)
        if left.min() < 0 or left.max() >= len(raw):
            raise ValueError(f'{story}/{person}: recording bounds mismatch')
        frac = (continuous - left).astype(np.float32)[:, None]
        values = raw[left] * (1 - frac) + raw[right] * frac
        result[:, i * len(data.channels):(i+1) * len(data.channels)] = values * np.float32(1e12)
    result.flush()
    del result
    temp.replace(path)
    publish_json(identity, info)
    print(f'{story}: aligned {limit} time samples from {len(data.people)} MEG recordings', flush=True)
    return np.load(path, mmap_mode='r')


def moments(features, y, device):
    keep = np.arange(int(max(LAGS)), len(y) + int(min(LAGS)))
    x = torch.as_tensor(features[keep[:, None] - LAGS].reshape(len(keep), -1), device=device)
    x = augment(x)
    target = torch.as_tensor(np.asarray(y[keep]), device=device)
    square = target.square().sum(0)
    variance = square - target.sum(0).square() / len(keep)
    if not torch.all(variance > 0).item():
        raise ValueError('A sensor recording has zero variance')
    gram, cross = x.T @ x, x.T @ target
    n_feat = features.shape[1]
    control = np.r_[np.flatnonzero(np.tile(np.arange(n_feat) < n_feat - N_EMBEDDING, len(LAGS))), x.shape[1] - 1]
    columns = torch.as_tensor(control, device=device)
    base = gram[columns][:, columns], cross[columns], square, variance
    return {'controls': base, 'with_embeddings': (gram, cross, square, variance)}


def calculate_r2(weights, stats, subjects):
    gram, cross, square, variance = stats
    err = square + ((gram @ weights - 2 * cross) * weights).sum(0)
    result = (1 - err / variance).reshape(subjects, -1).mean(1)
    if not torch.isfinite(result).all().item():
        raise FloatingPointError('Nonfinite MEG prediction score')
    return result.cpu().numpy()


def r2_for_condition(stats, subjects, on_fold, alphas=ALPHAS):
    train_statistics = {story: stats[story][:2] for story in STORIES}
    inner = {}
    for train in combinations(STORIES, 2):
        options = [story for story in STORIES if story not in train]
        normalization = split_stats(train_statistics, train)
        scores = []
        for alpha in alphas:
            weights = fit(normalization, alpha)
            scores.append([float(calculate_r2(weights, stats[val], subjects).mean()) for val in options])
        inner[frozenset(train)] = dict(zip(options, np.array(scores).T, strict=True))
    for held in STORIES:
        train = [story for story in STORIES if story != held]
        values = [inner[frozenset(s for s in train if s != val)][val] for val in train]
        validation = np.mean(values, axis=0)
        alpha = alphas[np.argmax(validation)]
        w = fit(split_stats(train_statistics, train), alpha)
        r2 = calculate_r2(w, stats[held], subjects).tolist()
        on_fold(held, {'alpha': alpha, 'validation_r2': validation.tolist(), 'r2': r2})


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    features, revision = audio_inputs()
    data = Data()
    aligned = {s: align_meg(data, s, len(features[s]['original'])) for s in STORIES}
    print('Waiting for the retrieval evaluation to release the GPU', flush=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        device = requested_device('mps')
        print(f'MEG encoding backend: {device}', flush=True)
        for kind in KINDS:
            path = OUT / f'mtrf_{kind}.json'
            report = {
                'phone_annotations': kind, 'device': str(device), 'participants': data.people,
                'sample_rate': RATE, 'lags_samples': LAGS.tolist(), 'embedding_revision': revision,
                'projection_dimensions': N_EMBEDDING, 'projection_seed': 271126,
                'acoustic_mel_bands': N_BANDS,
                'alpha_per_training_row': ALPHAS, 'data_frames': {s: len(y) for s,y in aligned.items()},
                'folds': {},
            }
            bundles = {}
            for story in STORIES:
                bundles[story] = moments(features[story][kind], aligned[story], device)
                print(f'{kind}/{story}: prepared MEG prediction statistics', flush=True)
            for condition in ('controls', 'with_embeddings'):
                def record(held, value, condition=condition):
                    report['folds'].setdefault(held, {})[condition] = value
                    fold = report['folds'][held]
                    if len(fold) == 2:
                        delta = np.array(fold['with_embeddings']['r2']) - fold['controls']['r2']
                        fold['delta_r2'] = delta.tolist()
                    publish_json(path, report)
                    print(f'{kind}/{condition}/{held}: R²={np.mean(value["r2"]):.6f}', flush=True)
                r2_for_condition({s: bundles[s][condition] for s in STORIES}, len(data.people), record)
            del bundles
            clear_device_cache()
    print('MEG encoding retest complete', flush=True)


if __name__ == '__main__':
    main()
