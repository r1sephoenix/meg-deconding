"""Compare lagged canonical correlation and neural audio-to-MEG prediction."""

from study_paths import clear_device_cache

import argparse
from dataclasses import asdict, dataclass
import fcntl
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular, svd
import torch
from torch import nn
from torch.nn import functional as F

from brainmagick_content import ContentFold, source_trials
from brainmagick_dual_window import align_metadata
from brainmagick_mps import RATE, Inputs, cpu_weights, publish_json, read_json, run_lock_path, save_checkpoint
from brainmagick_retrieval_refinement import OUT as REF
from brainmagick_segment_match import MANIFEST, metric
from brainmagick_temporal_verifier import strong_scratch
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN
from meg_forward_retrieval import BANK_METRICS, KEEP, Search, grids
from meg_forward_retrieval_mix import OUT as EXPANDED, margin
from meg_forward_temporal_noise import ORDER, OUT as NOISE, NoiseForward, contiguous, whiten_time
from meg_forward_temporal_refit import normal_observation
from meg_scratch_encoder import Reference
from meg_scratch_temporal_alternatives import OUT as ARCHITECTURE
from retest_lexical_mtrf import acoustic_features
from retest_phone_qc import SOURCE, sha


OUT = NOISE / 'architectures'
SEED = 281187
LOOKBACK, CCA_COMPONENTS = 2, 32
WIDTH, MINI, STEPS, LENGTH = 96, 24, 44, 72
EPOCHS = (4, 8, 12)
WEIGHTS = (.18, .25, .32, .40, .50, .60)
ARMS = ('cca', 'neural')


def innovation_at(z, ticks, filter, scale):
    value = z[ticks]
    for step, coef in enumerate(filter, 1):
        value = value - z[ticks - step] * coef
    return value / scale


def cc_audio(x):
    centered = x - x.mean(0, keepdim=True)
    cov = (centered.T @ centered / len(centered)).cpu().numpy().astype(np.float64)
    root = np.linalg.cholesky(cov + .20 * np.mean(cov.diagonal()) * np.eye(len(cov)))
    return centered, root


def cc_fit(x, lx, brain):
    y = brain - brain.mean(0, keepdim=True)
    cy = (y.T @ y / len(y)).cpu().numpy().astype(np.float64)
    cross = (x.T @ y / len(y)).cpu().numpy().astype(np.float64)
    ly = np.linalg.cholesky(cy + .15 * np.mean(cy.diagonal()) * np.eye(len(cy)))
    whitened = solve_triangular(lx, cross, lower=True)
    whitened = solve_triangular(ly, whitened.T, lower=True).T
    u, coherence, v = svd(whitened, full_matrices=False)
    scale = np.sqrt(coherence[:CCA_COMPONENTS])
    a = solve_triangular(lx.T, u[:, :CCA_COMPONENTS], lower=False) * scale
    b = solve_triangular(ly.T, v[:CCA_COMPONENTS].T, lower=False) * scale
    return tuple(torch.as_tensor(z, dtype=torch.float32, device=x.device) for z in (a, b))


def temporal_batched(value, ar, scale):
    residual = value[:, ORDER:]
    for i in range(ORDER):
        shift = i + 1
        residual = residual - value[:, ORDER - shift:-shift] * ar[:, i:i + 1]
    return residual / scale[:, None]


class ResponseNet(nn.Module):
    def __init__(self, dims, listeners):
        super().__init__()
        self.audio = nn.Sequential(nn.LayerNorm(dims), nn.Linear(dims, WIDTH), nn.GELU())
        self.near = nn.Conv1d(WIDTH, WIDTH, 7, padding=3, groups=WIDTH)
        self.far = nn.Conv1d(WIDTH, WIDTH, 7, dilation=3, padding=9, groups=WIDTH)
        self.merge = nn.Sequential(nn.LayerNorm(2 * WIDTH), nn.Linear(2 * WIDTH, WIDTH), nn.GELU(),
                                   nn.Dropout(.10))
        self.predict = nn.Parameter(torch.zeros(listeners, WIDTH, KEEP))

    def forward(self, audio, who):
        raw = self.audio(audio)
        z = raw.transpose(1, 2)
        local = self.near(z).transpose(1, 2)
        wide = self.far(z).transpose(1, 2)
        desc = raw + self.merge(torch.cat((local, wide), dim=-1))
        return desc[:, ORDER:] @ self.predict[who]


class Architecture(NoiseForward):
    def __init__(self, fold, audio):
        super().__init__(fold, audio)
        self.grid = grids(fold)
        x = np.concatenate([self.design.design(s, t) for s, t in self.grid.items()])
        self.x = torch.as_tensor(x - self.xmean, device=self.device)
        self.ends = contiguous(self.grid, LENGTH - 1)
        if len(self.ends) < 1500:
            raise ValueError(f'{fold.held}: too few training segments for the neural architecture')
        ticks = torch.as_tensor(contiguous(self.grid, ORDER + LOOKBACK), device=self.device)
        xx, root = cc_audio(self.x[ticks])
        self.cca = []
        self.training_y = []
        for j, ((_, spatial), (ar, scale)) in enumerate(zip(self.trf['shared'], self.filters['shared'], strict=True)):
            projected = normal_observation(self, self.grid, j) @ spatial
            self.training_y.append(projected)
            response = torch.cat([innovation_at(projected, ticks - lag, ar, scale)
                                  for lag in range(LOOKBACK + 1)], dim=-1)
            self.cca.append(cc_fit(xx, root, response))
        self.training_y = torch.stack(self.training_y)
        self.coefficients = torch.stack([theta for theta, _ in self.trf['shared']])
        self.ar = torch.stack([a for a, _ in self.filters['shared']])
        self.sd = torch.stack([b for _, b in self.filters['shared']])
        print(f'{fold.held}: fitted canonical projections for {len(self.cca)} listeners', flush=True)

    def train_net(self, net, opt, epoch):
        rng = np.random.default_rng(SEED + epoch)
        torch.manual_seed(SEED + epoch)
        net.train()
        history = []
        stack = np.arange(LENGTH)
        for _ in range(STEPS):
            p = rng.integers(len(self.cca), size=MINI)
            e = rng.choice(self.ends, MINI, replace=False)
            at = torch.as_tensor((e - LENGTH + 1)[:, None] + stack, device=self.device)
            who = torch.as_tensor(p, device=self.device)
            x = self.x[at]
            with torch.no_grad():
                y = self.training_y[who[:, None], at]
                base = temporal_batched(x @ self.coefficients[who], self.ar[who], self.sd[who])
                target = temporal_batched(y, self.ar[who], self.sd[who])
            delta = net(x, who)
            hypothesis = base + delta
            reconstruction = F.smooth_l1_loss(hypothesis, target, beta=.75)
            angle = 1 - F.cosine_similarity(hypothesis.flatten(1), target.flatten(1)).mean()
            loss = reconstruction + .30 * angle + .10 * delta.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            history.append(torch.stack((reconstruction.detach(), angle.detach())))
        stats = torch.stack(history).mean(0).cpu().numpy()
        if not np.isfinite(stats).all():
            raise FloatingPointError(f'{self.fold.held}: unstable neural prediction')
        return stats.tolist()


def window_vector(z):
    return F.normalize((z - z.mean(dim=1, keepdim=True)).flatten(1), dim=1)


def overlap_views(z):
    size = z.shape[1] - LOOKBACK
    return torch.cat([z[:, LOOKBACK - lag:LOOKBACK - lag + size] for lag in range(LOOKBACK + 1)], dim=-1)


class Bank:
    def __init__(self, architecture):
        self.arch = architecture

    @torch.inference_mode()
    def scores(self, rows, controls, people, index):
        self.sound = self.arch.candidates(rows)
        self.order = index
        self.cache = []
        data = {'current': [], 'cca': []}
        for p in people:
            b, space = self.arch.trf['shared'][p]
            ar, std = self.arch.filters['shared'][p]
            obs = whiten_time(self.arch.source_window(rows, p) @ space, ar, std)
            null = whiten_time(self.arch.source_window(controls, p) @ space, ar, std)
            start = whiten_time(self.sound @ b, ar, std)
            signal = window_vector(obs), window_vector(null)
            self.cache.append((p, start, signal))
            by_audio, by_meg = self.arch.cca[p]
            for name, x, (y, wrong) in (
                ('current', start, signal),
                ('cca', self.sound[:, ORDER + LOOKBACK:] @ by_audio,
                 (window_vector(overlap_views(obs) @ by_meg), window_vector(overlap_views(null) @ by_meg)))
            ):
                ref = window_vector(x)[index]
                data[name].append((y @ ref.T, wrong @ ref.T))
        return {k: tuple(torch.stack(v) for v in zip(*scores, strict=True)) for k, scores in data.items()}

    @torch.inference_mode()
    def neural(self, net):
        values = []
        for p, base, (actual, null) in self.cache:
            pieces = []
            for frames in self.sound.split(48):
                person = torch.full((len(frames),), int(p), device=frames.device, dtype=torch.long)
                pieces.append(net(frames, person))
            expected = window_vector(base + torch.cat(pieces))[self.order]
            values.append((actual @ expected.T, null @ expected.T))
        return tuple(torch.stack(values) for values in zip(*values, strict=True))


@dataclass(frozen=True)
class Choice:
    mode: str
    weight: float
    epoch: int = 0


class ResultSet:
    def __init__(self, reader, holder, gate):
        self.reader = reader
        self.holder = holder
        if gate == 'uncertainty':
            confidence = margin(reader.data, reader.base, reader.pool.temperature, reader.pool.count)
            self.gate = .65 + .70 * torch.sigmoid((.85 - confidence) / .5)
        elif gate == 'constant':
            self.gate = 1.
        else:
            raise ValueError(f'Unsupported comparison rule {gate}')
        self.evidence = {k: reader.table(k) for k in ('current', 'cca')}

    def refresh(self, network):
        self.reader.raw['neural'] = self.holder.neural(network)
        self.evidence['neural'] = self.reader.table('neural')

    def result(self, option, extra=False):
        return self.reader.measure(self.evidence[option.mode] * self.gate, option.weight, extra)

    def solo(self, kind, shifted=False, extra=True):
        table = self.reader.table(kind, True) if shifted else self.evidence[kind]
        return self.reader.measure(table, extra=extra, independent=True)


def evaluate(options, mode, parts, prior, n=0):
    for w in WEIGHTS:
        option = Choice(mode, w, n)
        vals = np.stack([r.result(option).mean(0) for r in parts])
        better = int(np.count_nonzero((vals - prior).mean(1) > 1e-10))
        if better >= 2:
            options.append({'setting': asdict(option), 'validation': vals.mean(0).tolist(), 'better': better})


def fit(architecture, validation, current, path, protocol):
    baseline = np.stack([p.result(current).mean(0) for p in validation])
    include = {'setting': asdict(current), 'validation': baseline.mean(0).tolist(), 'better': 0}
    candidates = {'cca': [include], 'neural': [include]}
    evaluate(candidates['cca'], 'cca', validation, baseline)
    torch.manual_seed(SEED)
    net = ResponseNet(architecture.x.shape[-1], len(architecture.cca)).to(architecture.device)
    opt = torch.optim.AdamW(net.parameters(), lr=.0014, weight_decay=.035)
    history, best_solo = [], None
    for epoch in range(1, EPOCHS[-1] + 1):
        loss = architecture.train_net(net, opt, epoch)
        row = {'epoch': epoch, 'loss': loss}
        if epoch in EPOCHS:
            net.eval()
            for p in validation:
                p.refresh(net)
            evaluate(candidates['neural'], 'neural', validation, baseline, epoch)
            quality = np.mean([p.solo('neural', extra=False).mean(0) for p in validation], axis=0).tolist()
            if best_solo is None or metric(quality) > metric(best_solo['validation']):
                best_solo = {'epoch': epoch, 'validation': quality}
            row['standalone_validation'] = quality
            save_checkpoint(path / f'neural_{epoch:02}.pt',
                            {'model': cpu_weights(net), 'protocol': protocol})
        history.append(row)
        print(f'{architecture.fold.held}: neural epoch {epoch}/{EPOCHS[-1]}, '
              f'loss {np.round(loss, 4).tolist()}', flush=True)
    picked = {'current': include}
    for model, values in candidates.items():
        picked[model] = max(values, key=lambda v: metric(v['validation']))
    chosen = max(picked, key=lambda k: metric(picked[k]['validation']))
    publish_json(path / 'training.json', {'history': history, 'standalone': best_solo,
                                          'settings': picked, 'chosen': chosen})
    return picked, chosen, best_solo, net


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials, tracks, _, annotation, phones = source_trials(inputs)
    meta = align_metadata(trials)
    forms = {(s, t): w for part in trials.values() for s, t, w in part}
    base = read_json(ARCHITECTURE / 'summary.json')
    controls = read_json(MANIFEST)['late_audio']
    waves = {s: sha(SOURCE[s]) for s in inputs.audio}
    acoustic = {s: acoustic_features(SOURCE[s], np.arange(len(t)) / RATE) for s, t in inputs.audio.items()}
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for held in stories:
            cache = read_json(REF / held / 'cache.json')
            spec = cache['protocol']['source']['source']
            if spec['annotations'] != annotation or spec['phone_files'] != phones or spec['input'] != inputs.fingerprint:
                raise ValueError(f'{held}: benchmark source changed')
            baseline_path = NOISE / held / 'comparison.json'
            old = read_json(baseline_path)
            current = old['settings'][old['selected']]
            if (current['setting']['mode'], current['setting']['fraction']) != ('temporal', 1.):
                raise ValueError(f'{held}: the benchmark must be the previous temporal variant')
            baseline = Choice('current', current['setting']['weight'])
            ref_path = EXPANDED / held / 'comparison.json'
            gate_record = read_json(ref_path)
            gate = gate_record['settings'][gate_record['choice']]['setting']['gate']
            protocol = {'code': sha(Path(__file__)), 'reference': sha(baseline_path), 'preference': sha(ref_path),
                        'audio': waves, 'source': cache['cache_sha256']}
            folder = OUT / held
            folder.mkdir(exist_ok=True)
            result_file = folder / 'comparison.json'
            if result_file.exists():
                if read_json(result_file)['protocol'] != protocol:
                    raise ValueError(f'{held}: prior architecture result used a different method')
                continue
            files = cache['files']
            if any(sha(Path(f)) != cache['cache_sha256'][s] for s, f in files.items()):
                raise ValueError(f'{held}: archived ranking matrix changed')
            fold = ContentFold(inputs, held, trials, tracks)
            fold.device = device
            arch = Architecture(fold, acoustic)
            scratch, mean, basis, settings, _ = strong_scratch(held, fold, base['details'][held]['final_ensemble'])
            ref = Reference(inputs, held, trials, tracks, meta, controls[held], device)

            def evaluate_bank(rows, name):
                holder = Bank(arch)
                reader = Search(holder, ref, scratch, fold, mean, basis, settings, rows, files[name],
                                held if name == 'test' else name)
                return ResultSet(reader, holder, gate)

            valid = [evaluate_bank([(r, t, forms[r, t]) for r, t in fold.validation if r == s], s)
                     for s in fold.split_counts]
            checks, chosen, best_solo, net = fit(arch, valid, baseline, folder, protocol)
            if not np.allclose(checks['current']['validation'], current['validation'], rtol=0, atol=1e-6):
                raise ValueError(f'{held}: current validation results differ')
            del valid
            clear_device_cache()
            test = evaluate_bank(fold.test, 'test')
            people = [inputs.roster[i] for i in test.reader.people]
            initial = test.result(baseline, True)
            prior = np.array([[old['test']['selected'][p][m] for m in BANK_METRICS] for p in people])
            if not np.allclose(initial, prior, rtol=0, atol=1e-6):
                raise ValueError(f'{held}: current held-out results differ')

            def load(n):
                state = torch.load(folder / f'neural_{n:02}.pt', map_location='cpu', weights_only=True)
                if state['protocol'] != protocol:
                    raise ValueError(f'{held}: neural evaluation checkpoint uses different inputs')
                net.load_state_dict(state['model'])
                test.refresh(net.eval())

            load(best_solo['epoch'])
            fixed = {mode: test.result(Choice(mode, baseline.weight), True) for mode in ARMS}
            independent = {k: test.solo(k) for k in ('current', *ARMS)}
            displaced = {k: test.solo(k, True) for k in independent}
            neural = Choice(**checks['neural']['setting'])
            if neural.epoch and neural.epoch != best_solo['epoch']:
                load(neural.epoch)
            best = {k: test.result(Choice(**v['setting']), True) for k, v in checks.items()}
            best['selected'] = best[chosen]
            onsets = np.array([i for _, i, _ in fold.test])
            shift = float(np.min(abs(onsets - np.roll(onsets, len(onsets) // 2))) / RATE)
            if shift < 30:
                raise ValueError(f'{held}: displaced control lies too close to target')

            def pack(values):
                return {k: {p: dict(zip(BANK_METRICS, map(float, v), strict=True))
                            for p, v in zip(people, rows, strict=True)} for k, rows in values.items()}

            publish_json(result_file, {'protocol': protocol, 'windows': len(fold.test), 'choice': chosen,
                                       'settings': checks, 'standalone_epoch': best_solo,
                                       'test': pack(best), 'fixed': pack(fixed), 'independent': pack(independent),
                                       'control': pack(displaced), 'minimum_shift_s': shift,
                                       'parameters': sum(p.numel() for p in net.parameters())})
            print(f'{held}: architecture held top 1 / top 10 '
                  f'{ {k:(100*v.mean(0)[:2]).round(3).tolist() for k,v in best.items()} }, choice {chosen}', flush=True)
            del test, scratch, net, arch, ref
            clear_device_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held', choices=BIRCH_TRAIN, default=list(BIRCH_TRAIN), nargs='+')
    run(parser.parse_args().held)
