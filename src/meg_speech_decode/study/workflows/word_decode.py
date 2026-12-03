"""Local BrainModule-style CNN/D-SigLIP vs Ridge on four held-out stories."""

from study_paths import WORKSPACE

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time
import unicodedata

import mne
import numpy as np
from scipy import linalg, signal
import torch
from torch import nn
from torch.nn import functional as F

from gpu_backend import RidgeAccumulator, requested_device, solve_ridge


ROOT = WORKSPACE
TMP = WORKSPACE / 'cache'
STORIES = ('hedgehog', 'wombat', 'birch', '2mothers')
SENSORS = TMP / 'MEG_brainmagick_sensor_cache'
QC = TMP / 'MEG_alignment_QC_trigger_augmented'
EVENTS = TMP / 'MEG_events_all_stories.csv'
TARGETS = TMP / 'MEG_targets_isolated.npz'
RATE, WIN, BASE = 50, 150, 25
BATCH, EPOCHS, PATIENCE = 64, 8, 3
SEED, WIDTH, DEPTH = 271126, 64, 6
LAGS = (5, 10, 15, 20, 25, 30, 40, 50, 75, 100, 125)
ALPHAS = (.1, 10., 1000., 100000.)
K = (1, 5, 10)
PROTOCOL = 'word-v1'


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    tmp = path.with_suffix('.pending')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Data:
    def __init__(self):
        identity = read(SENSORS / 'sensor_roster.json')
        self.people, self.channels = identity['subjects'], identity['channels']
        assert len(set(self.people)) == 35 and identity['sfreq'] == 120
        for story in STORIES:
            work = TMP / f'MEG_brainmagick_35_{story}'
            report = read(work / 'report.json')
            assert (work / 'best.pt').stat().st_size > 0 and report['held_out'] == story
            assert report['epochs'] == len(report['losses']) == 4 and report['audio_prefix_seconds'] == 0
            assert sorted(r['participant'] for r in report['results']) == sorted(self.people)

        with EVENTS.open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        keys = [(r['story_id'], r['token_id']) for r in rows]
        with np.load(TARGETS, allow_pickle=False) as z:
            target_keys = list(zip(z['story_id'].tolist(), z['token_id'].tolist(), strict=True))
            assert z['context_words_per_side'].item() == 0
            target_map = dict(zip(target_keys, z['embedding'], strict=True))
            self.revision = z['revision'].item()
        assert set(keys) == set(target_keys) and len(keys) == len(set(keys)) == len(target_keys)
        words = [unicodedata.normalize('NFC', r['word']).casefold().strip() for r in rows]
        self.words, labels = np.unique(words, return_inverse=True)
        self.bank = np.zeros((len(self.words), len(next(iter(target_map.values())))), dtype=np.float32)
        represented = set()
        for label, key in zip(labels, keys, strict=True):
            vector = target_map[key]
            assert np.isfinite(vector).all() and np.linalg.norm(vector) > 0
            if label in represented:
                if not np.allclose(self.bank[label], vector, atol=5e-5, rtol=1e-4):
                    raise ValueError(f'Surface form has non-identical isolated targets: {self.words[label]}')
            else:
                self.bank[label] = vector
                represented.add(label)
        self.bank /= np.linalg.norm(self.bank, axis=1, keepdims=True)
        self.times, self.starts, self.labels, self.tokens, self.src = {}, {}, {}, {}, {}
        self.aligned = {}
        for story in STORIES:
            order = sorted((i for i, r in enumerate(rows) if r['story_id'] == story),
                           key=lambda i: float(rows[i]['audio_start_s']))
            t = np.array([float(rows[i]['audio_start_s']) for i in order])
            starts = []
            # The 120-Hz XLSR cache header supplies the stimulus extent; its values are not used.
            wav_n = len(np.load(TMP / 'MEG_brainmagick_full' / f'{story}.wav2vec.npy', mmap_mode='r'))
            good = np.isfinite(t) & (t >= 0) & (t + WIN / RATE <= wav_n / 120)
            for p in self.people:
                q = read(QC / f'{p}_{story}_raw_tsss_mc_trans.json')
                assert q['status'] == 'aligned' and q['subject'] == p
                a = q['alignment']
                x = np.load(SENSORS / f'{p}_{story}.brain.npy', mmap_mode='r')
                assert x.ndim == 2 and x.shape[1] == len(self.channels) and x.dtype == np.float32
                self.src[story, p] = x
                ix = np.rint((a['offset_s'] + a['scale'] * t) * RATE).astype(np.int32)
                good &= (ix >= 0) & (ix + WIN <= (len(x) * 5 + 11) // 12)
                starts.append(ix)
            self.starts[story] = np.stack(starts)[:, good]
            self.times[story] = t[good]
            self.labels[story] = labels[np.array(order)[good]]
            self.tokens[story] = [keys[i][1] for i in np.array(order)[good]]
            assert good.sum() > 100 and np.all(np.diff(t) >= 0)

        reference = TMP / 'MEG_audio_dataset' / f'{self.people[0]}_hedgehog_raw_tsss_mc_trans.fif'
        with mne.io.read_raw_fif(reference, preload=False, verbose='ERROR') as raw:
            layout = mne.channels.find_layout(raw.info, ch_type='meg')
        positions = {k.replace(' ', ''): v[:2] for k, v in zip(layout.names, layout.pos)}
        xy = np.stack([positions[c.replace(' ', '')] for c in self.channels])
        self.xy = (.1 + .8 * (xy - xy.min(0)) / np.ptp(xy, axis=0)).astype(np.float32)
        self.sos = signal.butter(4, [.1, 22.5], fs=120, btype='bandpass', output='sos')

    def stream(self, story, person, keep=False):
        key = story, self.people[person]
        path = ROOT / 'signal_50hz' / f'{key[1]}_{story}.npy'
        if key not in self.aligned:
            if path.is_file():
                self.aligned[key] = np.load(path, mmap_mode='r')
            else:
                x = signal.sosfiltfilt(self.sos, self.src[key], axis=0)
                v = signal.resample_poly(x, 5, 12, axis=0).astype(np.float32)
                if not np.isfinite(v).all():
                    raise ValueError(f'Nonfinite sensor signal: {key}')
                if keep:
                    path.parent.mkdir(exist_ok=True)
                    temp = path.with_suffix('.pending')
                    with temp.open('wb') as f:
                        np.save(f, v, allow_pickle=False)
                    temp.replace(path)
                    self.aligned[key] = np.load(path, mmap_mode='r')
                else:
                    self.aligned[key] = v
        expected = ((len(self.src[key]) * 5 + 11) // 12, len(self.channels))
        assert self.aligned[key].shape == expected and self.aligned[key].dtype == np.float32
        return self.aligned[key]

    def block(self, story, person, idx):
        x = self.stream(story, person)[self.starts[story][person, idx, None] + np.arange(WIN)]
        return x - x[:, :BASE].mean(1, keepdims=True)

    def index(self, stories):
        return np.concatenate([np.column_stack((np.full(len(self.labels[s])*len(self.people), STORIES.index(s)),
                                  np.repeat(np.arange(len(self.people)), len(self.labels[s])),
                                  np.tile(np.arange(len(self.labels[s])), len(self.people)))) for s in stories])

    def batch(self, rows, norm=None):
        x = np.empty((len(rows), WIN, len(self.channels)), dtype=np.float32)
        y = np.empty(len(rows), dtype=np.int64)
        for si, p in np.unique(rows[:, :2], axis=0):
            mask = (rows[:, 0] == si) & (rows[:, 1] == p)
            s, idx = STORIES[si], rows[mask, 2]
            x[mask], y[mask] = self.block(s, p, idx), self.labels[s][idx]
        return (x if norm is None else normalize(x, norm)), y


def normalize(x, norm):
    return np.clip((x - norm[0]) / norm[1], -5, 5)


def training_norm(data, train):
    rng = np.random.default_rng(SEED)
    # Sample the same number of training-only windows per story; no test-fit scaling.
    examples = []
    for story in train:
        ix = data.index((story,))
        x, _ = data.batch(ix[rng.choice(len(ix), 160, replace=False)])
        examples.append(x[:, ::5].reshape(-1, x.shape[-1]))
    q = np.quantile(np.concatenate(examples), [.25, .5, .75], axis=0).astype(np.float32)
    return q[1], np.maximum(q[2]-q[0], 1e-19)


class BrainModule(nn.Module):
    def __init__(self, xy, people, output):
        super().__init__()
        p = torch.as_tensor(xy)
        k = torch.cartesian_prod(torch.arange(1, 17), torch.arange(1, 17)).float()
        θ = 2 * math.pi * p @ k.T
        self.register_buffer('basis', torch.cat((θ.cos(), θ.sin()), dim=1))
        self.register_buffer('positions', p)
        self.merge = nn.Parameter(torch.randn(WIDTH, 512) / math.sqrt(512))
        self.stem = nn.Conv1d(WIDTH, WIDTH, 1)
        self.subject = nn.Parameter(torch.eye(WIDTH).repeat(people, 1, 1))
        self.layers = nn.ModuleList([nn.Sequential(nn.Conv1d(WIDTH, WIDTH, 3, padding=2**(i%5),
                                     dilation=2**(i%5)), nn.BatchNorm1d(WIDTH), nn.GELU())
                                     for i in range(DEPTH)])
        self.gates = nn.ModuleList([nn.Sequential(nn.Conv1d(WIDTH, 2*WIDTH, 3, padding=1), nn.GLU(dim=1))
                                    for _ in range(DEPTH//2)])
        self.out = nn.Sequential(nn.Conv1d(WIDTH, 2*WIDTH, 1), nn.GELU(), nn.Conv1d(2*WIDTH, output, 1))
        self.attention = nn.Conv1d(output, 1, 1, bias=False)
        self.log_temperature = nn.Parameter(torch.tensor(math.log(10.)))
        self.bias = nn.Parameter(torch.tensor(10.))

    def encode(self, x, person):
        w = self.merge @ self.basis.T
        if self.training:
            w = w.masked_fill((self.positions-torch.rand(2, device=x.device)).norm(dim=-1) < .2, -10000.)
        z = self.stem(w.softmax(-1) @ x.transpose(1, 2))
        z = torch.bmm(self.subject[person], z)
        for i, conv in enumerate(self.layers):
            z = z + conv(z)
            if i % 2:
                z = self.gates[i//2](z)
        return z

    def readout(self, encoded):
        z = self.out(encoded)
        return (z * self.attention(z).softmax(dim=-1)).sum(dim=-1)

    def forward(self, x, person):
        return self.readout(self.encode(x, person))


def dsiglip(model, z, y, text):
    sim = F.normalize(z, dim=1) @ text[y].T
    logits = model.log_temperature.exp() * sim - model.bias
    targets = torch.eye(len(y), device=z.device)
    return F.binary_cross_entropy_with_logits(logits, targets, reduction='sum') / len(y)


def ranks(pred, labels, vocab, bank):
    if isinstance(pred, torch.Tensor):
        unit = pred / torch.linalg.vector_norm(pred, dim=1, keepdim=True).clamp_min(1e-12)
        scores = unit @ bank.T
        correct = torch.as_tensor(np.searchsorted(vocab, labels), device=pred.device)
        exact = scores.gather(1, correct[:, None])
        better = (scores > exact + 1e-7).sum(1, dtype=torch.int32)
        ties = ((scores - exact).abs() <= 1e-7).sum(1, dtype=torch.int32)
        counts = torch.stack((better, ties), dim=0).cpu().numpy()
        if not (counts[1] > 0).all():
            raise FloatingPointError('Nonfinite device score')
        return counts
    unit = pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True), 1e-12)
    scores = unit @ bank[vocab].T
    exact = scores[np.arange(len(labels)), np.searchsorted(vocab, labels)][:, None]
    better = (scores > exact + 1e-7).sum(1)
    ties = (np.abs(scores - exact) <= 1e-7).sum(1)
    return better, ties


def metric(parts):
    lab, above, tied = (np.concatenate(a) for a in zip(*parts))
    _, lab = np.unique(lab, return_inverse=True)
    counts = np.bincount(lab)
    h = np.r_[0., np.cumsum(1 / np.arange(1., 1. + (above + tied).max()))]
    arrays = {f'recall@{k}': np.clip(k-above, 0, tied) / tied for k in K}
    arrays['mrr'] = (h[above + tied] - h[above]) / tied
    return {'token': {k: float(v.mean()) for k, v in arrays.items()},
            'balanced': {k: float((np.bincount(lab, weights=v)/counts).mean()) for k, v in arrays.items()}}


def evaluate(data, story, norm, predict, device=None):
    y = data.labels[story]
    vocab = np.unique(y)
    bank = (data.bank if device is None or device.type == 'cpu' else
            torch.as_tensor(data.bank[vocab], device=device))
    parts, people = [], {}
    for p, name in enumerate(data.people):
        subject = []
        for ix in np.array_split(np.arange(len(y)), math.ceil(len(y)/BATCH)):
            x = normalize(data.block(story, p, ix), norm)
            pred = predict(x, p)
            if not isinstance(pred, torch.Tensor):
                assert np.isfinite(pred).all()
            subject.append((y[ix], *ranks(pred, y[ix], vocab, bank)))
        people[name] = metric(subject)
        parts.extend(subject)
    return {'overall': metric(parts), 'per_participant': people}


def ridge_stats(data, stories, norm, lags, device):
    c, d = len(data.channels), data.bank.shape[1]
    accelerated = device.type != 'cpu'
    if accelerated:
        stats = RidgeAccumulator(c+1, d, device, batch_shape=(len(lags),))
    else:
        A, B = np.zeros((len(lags), c+1,c+1)), np.zeros((len(lags),c+1,d))
    for s in stories:
        y = data.bank[data.labels[s]]
        for p in range(len(data.people)):
            idx = np.arange(len(y))
            for ix in np.array_split(idx, math.ceil(len(y)/128)):
                # Same time-window/baseline/normalization as CNN, then select exact latency.
                raw = data.stream(s, p)
                starts = data.starts[s][p, ix, None]
                base = raw[starts + np.arange(BASE)].mean(1)
                x = normalize(raw[starts + np.array(lags)] - base[:,None], norm).transpose(1,0,2)
                x = np.concatenate((x, np.ones((*x.shape[:2], 1), np.float32)), axis=-1)
                if accelerated:
                    stats.add(x, y[ix])
                else:
                    x = x.astype(np.float64)
                    A += x.transpose(0,2,1) @ x
                    B += x.transpose(0,2,1) @ y[ix]
    return (stats.xx, stats.xy) if accelerated else (A, B)


def solve(A, B, alpha):
    if isinstance(A, torch.Tensor):
        return solve_ridge(A, B, alpha)
    reg = np.diag(np.r_[np.full(A.shape[0]-1, alpha), 0.])
    return linalg.solve(A + reg, B, assume_a='pos').astype(np.float32)


def linear(w, x):
    if isinstance(w, torch.Tensor):
        x = torch.as_tensor(x, device=w.device, dtype=w.dtype)
    return x @ w[:-1] + w[-1]


def tune_ridge(data, stories, val, norm, device):
    A, B = ridge_stats(data, stories, norm, LAGS, device)
    y = data.labels[val]
    vocab = np.unique(y)
    n, c = len(data.people)*len(y), len(data.channels)
    data_val = np.empty((len(LAGS), n, c), dtype=np.float32)
    labels = np.tile(y, len(data.people))
    for p in range(len(data.people)):
        for ix in np.array_split(np.arange(len(y)), math.ceil(len(y)/128)):
            data_val[:, p*len(y)+ix] = normalize(data.block(val, p, ix), norm)[:, LAGS].transpose(1,0,2)
    best, records = None, []
    gpu = device.type != 'cpu'
    bank = torch.as_tensor(data.bank[vocab], device=device) if gpu else data.bank
    for li, lag in enumerate(LAGS):
        if gpu:
            x_lag = torch.as_tensor(data_val[li], device=device)
        for alpha in ALPHAS:
            w = solve(A[li], B[li], alpha)
            parts = []
            for ix in np.array_split(np.arange(n), math.ceil(n/256)):
                x = x_lag[int(ix[0]):int(ix[-1])+1] if gpu else data_val[li, ix]
                parts.append((labels[ix], *ranks(linear(w, x), labels[ix], vocab, bank)))
            score = metric(parts)['balanced']['recall@10']
            records.append({'lag_samples': lag, 'alpha': alpha, 'balanced_recall@10': score})
            if best is None or score > best[0]:
                best = score, lag, alpha
    return best[1:], records


def predict_cnn(model):
    model.eval()
    device = next(model.parameters()).device

    def predict(x, p):
        with torch.inference_mode():
            z = model(torch.as_tensor(x, device=device),
                      torch.full((len(x),), p, dtype=torch.long, device=device))
            return z.numpy() if device.type == 'cpu' else z
    return predict


def train_cnn(data, train, norm, limit, device, val=None, probe_steps=None):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = BrainModule(data.xy, len(data.people), data.bank.shape[1]).to(device)
    foreach = None if device.type == 'cpu' else False
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=foreach)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
    bank = torch.as_tensor(data.bank, device=device)
    rows = data.index(train)
    row_labels = np.empty(len(rows), dtype=np.int64)
    for s in train:
        mask = rows[:,0] == STORIES.index(s)
        row_labels[mask] = data.labels[s][rows[mask,2]]
    best, best_epoch, history = -1., None, []
    for epoch in range(1, limit+1):
        model.train()
        start, losses = time.monotonic(), []
        for num, ix in enumerate(np.array_split(rng.permutation(len(rows)), math.ceil(len(rows)/BATCH)), 1):
            # First instance per type in a shuffled batch is an unbiased retained instance.
            keep = np.sort(np.unique(row_labels[ix], return_index=True)[1])
            sub = rows[ix[keep]]
            x, y = data.batch(sub, norm)
            assert len(np.unique(y)) == len(y)
            z = model(torch.as_tensor(x, device=device), torch.as_tensor(sub[:, 1].copy(), device=device))
            loss = dsiglip(model, z, torch.as_tensor(y, device=device), bank)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite D-SigLIP loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True, foreach=foreach)
            opt.step()
            losses.append(loss.detach().item())
            if probe_steps is not None or num == 1 or num % 100 == 0:
                print(f'CNN epoch {epoch}/{limit}, step {num}, loss={losses[-1]:.5f}', flush=True)
            if num == probe_steps:
                return model, None, [{'steps': num, 'seconds': time.monotonic() - start,
                                      'all_steps_finite': True}]
        sched.step()
        log = {'epoch': epoch, 'loss': float(np.mean(losses)), 'seconds': time.monotonic()-start}
        if val is not None:
            score = evaluate(data, val, norm, predict_cnn(model), device)['overall']['balanced']['recall@10']
            log['validation_balanced_recall@10'] = score
            if score > best:
                best, best_epoch = score, epoch
        history.append(log)
        print(json.dumps(log), flush=True)
        if val is not None and epoch - best_epoch >= PATIENCE:
            break
    return model, best_epoch, history


def smoke(data, train, device):
    rows = np.array([[STORIES.index(s), 0, i] for s in train for i in range(32)])
    x, labels = data.batch(rows)
    _, indices = np.unique(labels, return_index=True)
    x, labels, rows = x[indices], labels[indices], rows[indices]
    q = np.quantile(x[:,::5], [.25,.5,.75], axis=(0,1)).astype(np.float32)
    x = normalize(x, (q[1], np.maximum(q[2]-q[0], 1e-19)))
    t = torch.as_tensor(x, device=device)
    model = BrainModule(data.xy, len(data.people), data.bank.shape[1]).to(device)
    z = model(t, torch.as_tensor(rows[:,1].copy(), device=device))
    loss = dsiglip(model, z, torch.as_tensor(labels, device=device), torch.as_tensor(data.bank, device=device))
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    predictor = predict_cnn(model)
    vocab = np.unique(labels)
    gpu = device.type != 'cpu'
    bank = torch.as_tensor(data.bank[vocab], device=device) if gpu else data.bank
    test = metric([(labels, *ranks(predictor(x, 0), labels, vocab, bank))])
    X = np.c_[x[:,10], np.ones(len(x))]
    Y = data.bank[labels]
    ref = solve(X.T @ X, X.T @ Y, 10.)
    if gpu:
        stats = RidgeAccumulator(X.shape[1], Y.shape[1], device)
        stats.add(X.astype(np.float32), Y)
        w = solve(stats.xx, stats.xy, 10.)
    else:
        w = ref
    baseline = metric([(labels, *ranks(linear(w, x[:,10]), labels, vocab, bank))])
    assert test['token']['mrr'] > 0 and baseline['token']['mrr'] > 0
    tied = metric([(np.array([0, 1]), np.zeros(2, int), np.full(2, 2))])
    assert tied['token']['recall@1'] == .5 and tied['token']['mrr'] == .75
    return {'purpose': 'pipeline smoke test only (not an out-of-sample result)',
            'eligible_events': {s: len(data.tokens[s]) for s in STORIES}, 'participants': len(data.people),
            'channels': len(data.channels), 'D-SigLIP forward/backward finite': True,
            'Ridge solve and ranking finite': True}


def ridge_precision_probe(data, train, norm, device):
    """Check the FP32 backend against the original FP64 fit on training-only samples."""
    rng = np.random.default_rng(SEED + 1)
    channels, dims = len(data.channels) + 1, data.bank.shape[1]
    stats = RidgeAccumulator(channels, dims, device, batch_shape=(len(LAGS),))
    xx = np.zeros((len(LAGS), channels, channels))
    xy = np.zeros((len(LAGS), channels, dims))
    for story in train:
        pool = data.index((story,))
        choice = rng.choice(len(pool), 256, replace=False)
        for idx in np.array_split(choice, 4):
            x, y = data.batch(pool[idx], norm)
            x = x[:, LAGS].transpose(1, 0, 2)
            x = np.concatenate((x, np.ones((*x.shape[:2], 1), np.float32)), axis=-1)
            y = data.bank[y]
            stats.add(x, y)
            x = x.astype(np.float64)
            xx += x.transpose(0, 2, 1) @ x
            xy += x.transpose(0, 2, 1) @ y
    worst = 0.
    for alpha in ALPHAS:
        accelerated = solve(stats.xx, stats.xy, alpha).cpu().numpy()
        reference = np.stack([solve(a, b, alpha) for a, b in zip(xx, xy, strict=True)])
        errors = np.linalg.norm(accelerated - reference, axis=(1, 2)) / np.maximum(
            np.linalg.norm(reference, axis=(1, 2)), 1e-12)
        if not np.isfinite(errors).all():
            raise FloatingPointError('Nonfinite FP32 versus FP64 Ridge comparison')
        worst = max(worst, float(errors.max()))
    if not np.isfinite(worst) or worst > .005:
        raise FloatingPointError(f'FP32 Ridge differs from FP64 reference (relative L2 error {worst:.3g})')
    return worst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('device-check', 'smoke', 'run'))
    parser.add_argument('--fold', choices=STORIES)
    parser.add_argument('--device', choices=('mps', 'cpu'), default='mps')
    parser.add_argument('--smoke-record',
                        choices=('word_smoke.json', 'word_smoke_recovery.json'))
    args = parser.parse_args()
    if args.device == 'mps' and args.mode != 'device-check' and (args.fold is None or args.smoke_record):
        parser.error('MPS runs need one explicit --fold and use their own smoke record')
    device = requested_device(args.device)
    print(f'Execution backend: {device}; PyTorch {torch.__version__}', flush=True)
    if args.mode == 'device-check':
        return
    smoke_record = ROOT / (f'word_smoke_mps_{args.fold}.json' if device.type == 'mps' else
                           (args.smoke_record or 'word_smoke.json'))
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    with (ROOT / 'word_decode.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another local word-decoding process already holds the lock')
        state = ROOT / 'word_state.json'
        d = Data()
        fingerprint = {k: digest(p) for k, p in {'events': EVENTS, 'targets': TARGETS,
                      'sensor_roster': SENSORS / 'sensor_roster.json', 'code': Path(__file__),
                      'gpu_backend': ROOT / 'gpu_backend.py'}.items()}
        print(f'Validated 4 stories, {len(d.people)} participants, {len(d.channels)} sensors', flush=True)
        if args.mode == 'smoke':
            held = args.fold or STORIES[0]
            val = STORIES[(STORIES.index(held)+1) % len(STORIES)]
            train = [s for s in STORIES if s not in (held, val)]
            report = smoke(d, train, device)
            if args.fold:
                norm = training_norm(d, train)
                if device.type == 'mps':
                    report['ridge_fp32_vs_fp64_relative_l2_error'] = ridge_precision_probe(d, train, norm, device)
                _, _, history = train_cnn(d, train, norm, 1, device, probe_steps=16)
                assert history[0].get('steps') == 16
                report['training_probe'] = {'fold': args.fold, 'train': train, **history[0]}
            write(smoke_record, {**report, 'input_sha256': fingerprint, 'device': device.type})
            print(json.dumps(report), flush=True)
            return
        checked = read(smoke_record)
        if checked['input_sha256'] != fingerprint or checked.get('device') != device.type:
            raise SystemExit('Run smoke on the requested device after input/code changes')
        out = ROOT / 'word_folds'
        out.mkdir(exist_ok=True)
        done = []
        for s in STORIES:
            report = out / f'{s}.json'
            if report.exists():
                prior = read(report)
                assert prior['status'] == 'complete' and prior['held_out'] == s
                assert prior['protocol'] == PROTOCOL and all(
                    prior['input_sha256'][k] == fingerprint[k] for k in ('events', 'targets', 'sensor_roster'))
                assert (out / f'{s}.cnn.pt').stat().st_size > 0
                done.append(s)
        if len(done) == len(STORIES) or args.fold in done:
            print('Requested folds already complete', flush=True)
            return

        def set_stage(status, fold=None, detail=None):
            write(state, {'pid': os.getpid(), 'status': status, 'fold': fold, 'detail': detail, 'protocol': PROTOCOL,
                          'complete_folds': done, 'input_sha256': fingerprint, 'device': device.type,
                          'updated_unix_s': time.time()})

        try:
            set_stage('preparing_sensor_cache')
            for s in STORIES:
                for p in range(len(d.people)):
                    d.stream(s, p, keep=True)
                print(f'Sensor cache ready: {s}', flush=True)
            for i, held in enumerate(STORIES):
                if held in done or (args.fold and held != args.fold):
                    continue
                validation = STORIES[(i+1) % len(STORIES)]
                train = [s for s in STORIES if s not in (held, validation)]
                set_stage('tuning_ridge', held)
                print(f'Outer fold {held}: tune on {train}; validation {validation}', flush=True)
                norm = training_norm(d, train)
                (lag, alpha), search = tune_ridge(d, train, validation, norm, device)
                set_stage('tuning_cnn', held)
                _, epoch, tune_log = train_cnn(d, train, norm, EPOCHS, device, validation)
                train = [s for s in STORIES if s != held]
                set_stage('refitting', held)
                norm = training_norm(d, train)
                A, B = ridge_stats(d, train, norm, (lag,), device)
                w = solve(A[0], B[0], alpha)
                model, _, refit_log = train_cnn(d, train, norm, epoch, device)
                set_stage('held_out_evaluation', held)
                ridge = evaluate(d, held, norm, lambda x, _: linear(w, x[:,lag]), device)
                cnn = evaluate(d, held, norm, predict_cnn(model), device)
                pending = out / f'{held}.cnn.pending'
                torch.save({'model': {k: v.cpu() for k, v in model.state_dict().items()},
                            'median': torch.from_numpy(norm[0]),
                            'iqr': torch.from_numpy(norm[1]), 'subjects': d.people,
                            'channels': d.channels, 'ridge': torch.as_tensor(w).cpu(), 'lag': lag}, pending)
                pending.replace(out / f'{held}.cnn.pt')
                size = len(np.unique(d.labels[held]))
                write(out / f'{held}.json', {'status': 'complete', 'held_out': held, 'train': train,
                      'validation_for_selection': validation, 'input_sha256': fingerprint, 'ridge': ridge,
                      'protocol': PROTOCOL, 'device': device.type,
                      'ridge_accumulation_dtype': 'float32' if device.type == 'mps' else 'float64',
                      'cnn': cnn, 'participants': len(d.people), 'events_per_subject': len(d.tokens[held]),
                      'token_ids': d.tokens[held], 'candidates': size, 'embedding_revision': d.revision,
                      'ridge_selected': {'alpha': alpha, 'lag_ms': lag*20}, 'ridge_search': search,
                      'cnn_selected_epochs': epoch, 'cnn_tune': tune_log, 'cnn_refit': refit_log,
                      'chance': {**{f'recall@{k}': min(k,size)/size for k in K},
                                 'mrr': sum(1/i for i in range(1,size+1))/size}})
                done.append(held)
                print(f'Published completed fold {held}', flush=True)
            if len(done) == len(STORIES):
                set_stage('complete')
            else:
                set_stage('fold_complete', args.fold)
        except Exception as e:
            last = read(state)
            set_stage('failed', last.get('fold'), f"{last['status']}: {type(e).__name__}: {e}")
            raise


if __name__ == '__main__':
    main()
