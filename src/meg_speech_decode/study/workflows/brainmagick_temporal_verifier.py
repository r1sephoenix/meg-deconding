"""Rescore candidate words using a learned map of MEG-audio temporal agreement."""

from study_paths import clear_device_cache

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from brainmagick_content import ContentFold, source_trials
from brainmagick_dual_window import align_metadata
from brainmagick_mps import RATE, ROOT, Inputs, cpu_weights, publish_json, read_json, run_lock_path, save_checkpoint
from brainmagick_retrieval_cache import load_current, reference_rows
from brainmagick_retrieval_refinement import OUT as REFINEMENT
from brainmagick_segment_match import MANIFEST, ValidationSplit, metric
from brainmagick_wordrank_tuning import LateLayers
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN
from meg_scratch_encoder import OUT as INITIAL, ScratchEncoder, Split, combined
from meg_scratch_encoder_longer import OUT as LONGER
from meg_scratch_jitter import OUT as JITTER, DirectEncoder
from meg_scratch_temporal_alternatives import OUT as ALTERNATIVES
from retest_phone_qc import sha


OUT = ROOT / 'brainmagick_temporal_verifier'
SEED = 281162
SIZE, FIRST, LAST = 16, 2, 54
LAGS = (-2, -1, 0, 1, 2)
WORD = slice(8, 24)
CHECKS, WEIGHTS = (2, 4, 7), (.25, .50, 1.)
MODES = ('fixed', 'flexible')
METRICS = ('top1', 'top10', 'novel_top10', 'corrected_top1', 'broken_top1')


class Verifier(nn.Module):
    """Find continuous matches over time and evaluate onset and context separately."""

    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        shifts = 1 if mode == 'fixed' else len(LAGS)
        self.temporal = nn.Sequential(
            nn.Conv1d(shifts, 12, 5, padding=2), nn.GELU(),
            nn.Conv1d(12, 12, 5, dilation=2, padding=4), nn.GELU(),
        )
        self.onset = nn.Linear(12 * 2, 10)
        self.context = nn.Linear(12 * 2, 10)
        self.readout = nn.Sequential(nn.Linear(22, 12), nn.GELU(), nn.Linear(12, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, similarity, prior):
        position = len(LAGS) // 2
        if self.mode == 'fixed':
            similarity = similarity[..., position:position + 1]
        n, k, times, shifts = similarity.shape
        z = self.temporal(4 * similarity.reshape(n * k, times, shifts).transpose(1, 2))
        onset = z[..., WORD]
        context = torch.cat((z[..., :WORD.start], z[..., WORD.stop:]), dim=-1)

        def describe(part):
            return torch.cat((part.mean(dim=-1), part.amax(dim=-1)), dim=-1)

        local = F.gelu(self.onset(describe(onset)))
        wider = F.gelu(self.context(describe(context)))
        gap = (-prior[:, 1:2]).clamp_max(12).expand_as(prior)
        conditions = torch.stack((prior.clamp_min(-12), gap), dim=-1).reshape(n * k, 2) / 4
        shift = self.readout(torch.cat((local, wider, conditions), dim=-1))
        return shift.reshape(n, k)


class CandidatePairs:
    def __init__(self, data, table, pool, roster):
        rank = data.word.probabilities(table, pool.temperature)
        rank = rank * (-pool.count * data.word.log_count).exp()
        types = rank.argsort(dim=-1, descending=True)[..., :SIZE]
        log = rank.gather(-1, types).clamp_min(1e-30).log()
        self.shape = types.shape[:2]
        self.prior = (log - log[..., :1]).flatten(0, 1).cpu()
        truth = types == data.true_form[None, :, None]
        self.target = torch.where(truth.any(-1), truth.long().argmax(-1), -1).cpu()
        self.people = [roster[i] for i in data.people]
        self.weights, self.novel = data.weights, data.novel
        self.audio_order = torch.cat([
            table[i, :, None, :].masked_fill(data.labels[None, None, :] != types[i, :, :, None], -torch.inf)
            .argmax(dim=-1).cpu()
            for i in range(len(self.people))
        ])

    @torch.inference_mode()
    def features(self, brain, audio, displaced=False):
        device = audio.device
        sound = F.normalize(audio[..., :64], dim=-1)
        result = torch.empty((len(self.prior), SIZE, LAST - FIRST, len(LAGS)), dtype=torch.float16)
        n = self.shape[1]
        for p, window in enumerate(brain):
            if displaced:
                window = window.roll(n // 2, dims=0)
            q = F.normalize(window[:, FIRST:LAST, :64], dim=-1)
            for start in range(0, n, 48):
                stop = min(n, start + 48)
                rows = slice(p * n + start, p * n + stop)
                candidates = sound[self.audio_order[rows].to(device)]
                result[rows] = torch.stack([
                    torch.einsum('btd,bktd->bkt', q[start:stop], candidates[:, :, FIRST + lag:LAST + lag])
                    for lag in LAGS
                ], dim=-1).to(device='cpu', dtype=torch.float16)
        return result

    def correct(self, delta=None, strength=0.):
        if not strength:
            ranks = self.target.numpy()
            return ranks == 0, (ranks >= 0) & (ranks < 10)
        order = (self.prior + strength * delta).argsort(descending=True, dim=-1)[:, :10]
        agrees = order.reshape(*self.shape, 10) == self.target[..., None]
        return agrees[..., 0].numpy(), agrees.any(-1).numpy()

    def measure(self, delta=None, strength=0.):
        first, ten = self.correct(delta, strength)
        base = self.target.numpy() == 0
        novel_weights = self.weights[self.novel]
        rates = (first @ self.weights, ten @ self.weights,
                 ten[:, self.novel] @ (novel_weights / novel_weights.sum()),
                 (first & ~base) @ self.weights, (base & ~first) @ self.weights)
        return np.stack(rates, axis=1)

    def diagnostics(self):
        ranks = self.target.numpy()
        margin = (-self.prior[:, 1]).numpy().reshape(self.shape)
        cases = {
            'close': margin <= .35,
            'middle': (margin > .35) & (margin <= 1.),
            'clear': margin > 1.,
        }
        count = {key: {'fraction': float((mask @ self.weights).mean()),
                       'accuracy_mass': float(((mask & (ranks == 0)) @ self.weights).mean())}
                 for key, mask in cases.items()}
        return {'margins': count, 'top16': float(((ranks >= 0) @ self.weights).mean())}


def strong_scratch(story, fold, anchor_choice):
    short = read_json(INITIAL / story / 'comparison.json')
    long = read_json(LONGER / story / 'comparison.json')
    previous = max((short, long), key=lambda r: metric(r['validation_mixture'][str(r['blend'])]))
    selected = long['selected']
    source = LONGER if selected['phase'] == 'longer' else INITIAL
    file = source / story / selected['file']
    if sha(file) != selected['sha256']:
        raise ValueError(f'{story}: scratch normalization checkpoint changed')
    pack = torch.load(file, map_location='cpu', weights_only=True)
    normalization = ('sensor_median', 'sensor_scale', 'wav_mean', 'wav_scale')
    fold.median, fold.scale, fold.y_mean, fold.y_scale = (pack[k].numpy() for k in normalization)
    mean, basis = (pack[k].to(fold.device) for k in ('audio_mean', 'audio_basis'))
    prior = pack['model']['spatial_prior']
    if anchor_choice == 'previous_ensemble':
        settings = {'calibration': previous['scratch_calibration'], 'blend': previous['blend'],
                    'ensemble_validation': previous['validation_mixture'][str(previous['blend'])]}
        picked = previous['selected']
        model_file = (LONGER if picked.get('phase') == 'longer' else INITIAL) / story / picked['file']
        expected = previous['test']['combined']
        model = ScratchEncoder(prior, len(fold.inputs.roster), len(fold.phone_symbols))
    else:
        factorial = read_json(JITTER / story / 'comparison.json')
        key = anchor_choice.removesuffix('_ensemble')
        settings, picked = factorial['settings'][key], factorial['selected'][key]
        model_file = JITTER / story / picked['file']
        expected = factorial['test'][anchor_choice]
        args = (prior, len(fold.inputs.roster), len(fold.phone_symbols))
        model = DirectEncoder(*args, len(fold.inputs.channels)) if key in ('both', 'direct') else ScratchEncoder(*args)
    if sha(model_file) != picked['sha256']:
        raise ValueError(f'{story}: strongest ensemble checkpoint changed')
    model.load_state_dict(torch.load(model_file, map_location='cpu', weights_only=True)['model'])
    return model.to(fold.device).eval().requires_grad_(False), mean, basis, settings, expected


def step(model, optimizer, training, rng, device):
    for i in rng.permutation(len(training)):
        pairs, signal = training[i]
        ranks = pairs.target.flatten()
        eligible = np.flatnonzero((ranks >= 0).numpy())
        weight = np.tile(pairs.weights, pairs.shape[0])[eligible]
        draws = rng.choice(eligible, size=min(len(eligible), 576), replace=True, p=weight / weight.sum())
        for start in range(0, len(draws), 48):
            ids = draws[start:start + 48]
            before = pairs.prior[ids].to(device)
            delta = model(signal[ids].to(device=device, dtype=torch.float32), before)
            loss = F.cross_entropy(before + delta, ranks[ids].to(device)) + .10 * delta.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
    if not torch.isfinite(loss).item():
        raise FloatingPointError('The temporal verifier produced a nonfinite loss')


@torch.inference_mode()
def predict(model, pairs, signal, device):
    pieces = []
    for start in range(0, len(signal), 192):
        rows = slice(start, start + 192)
        z = model(signal[rows].to(device=device, dtype=torch.float32), pairs.prior[rows].to(device))
        pieces.append(z.cpu())
    return torch.cat(pieces)


def fresh(mode, seed, device):
    torch.manual_seed(seed)
    net = Verifier(mode).to(device)
    return net, torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.015)


def choose(validation, device):
    reference = np.stack([p.measure().mean(0)[:2] for p, _ in validation])
    total = reference.mean(0)
    initial = {'epoch': 0, 'strength': 0., 'validation': total.tolist(), 'positive_stories': 0}
    chosen, diagnostics = {}, {}
    for mode in MODES:
        grid = {(n, w): [] for n in CHECKS for w in WEIGHTS}
        for j, (pairs, features) in enumerate(validation):
            net, opt = fresh(mode, SEED + j, device)
            rng = np.random.default_rng(SEED + j)
            training = [s for i, s in enumerate(validation) if i != j]
            for epoch in range(1, CHECKS[-1] + 1):
                step(net, opt, training, rng, device)
                if epoch in CHECKS:
                    delta = predict(net, pairs, features, device)
                    for w in WEIGHTS:
                        grid[epoch, w].append(pairs.measure(delta, w).mean(0)[:2])
        options = [initial]
        for (epoch, weight), scores in grid.items():
            pos = int(np.count_nonzero((np.asarray(scores) - reference).mean(axis=1) > 1e-10))
            options.append({'epoch': epoch, 'strength': weight, 'positive_stories': pos,
                            'validation': np.mean(scores, axis=0).tolist()})
        chosen[mode] = max([initial, *(r for r in options if r['positive_stories'] >= 2)],
                           key=lambda r: metric(r['validation']))
        diagnostics[mode] = options
        print(f'{mode}: story-cross-validated settings {chosen[mode]}', flush=True)
    return chosen, diagnostics, total


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials, tracks, _, annotations, phones = source_trials(inputs)
    metadata = align_metadata(trials)
    forms = {(s, t): w for group in trials.values() for s, t, w in group}
    configs = read_json(MANIFEST)['late_audio']
    current = read_json(ALTERNATIVES / 'summary.json')
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for held in stories:
            work = OUT / held
            work.mkdir(exist_ok=True)
            target = work / 'comparison.json'
            cache = read_json(REFINEMENT / held / 'cache.json')
            version = cache['protocol']['source']['source']
            config = configs[held]
            key = current['details'][held]['final_ensemble']
            if version['annotations'] != annotations or version['phone_files'] != phones:
                raise ValueError(f'{held}: content annotations changed')
            dependency = JITTER if key != 'previous_ensemble' else LONGER
            protocol = {'code': sha(Path(__file__)), 'cache': cache['cache_sha256'], 'control': config,
                        'ensemble': key, 'source': sha(dependency / held / 'comparison.json')}
            if target.exists():
                if read_json(target)['protocol'] != protocol:
                    raise ValueError(f'{held}: existing verifier has a different protocol')
                continue
            if any(sha(Path(p)) != cache['cache_sha256'][s] for s, p in cache['files'].items()):
                raise ValueError(f'{held}: underlying sound bank changed')
            main_fold = ContentFold(inputs, held, trials, tracks)
            scratch_fold = ContentFold(inputs, held, trials, tracks)
            main_fold.device = scratch_fold.device = device
            net, head, mean, basis, alpha, adj, pool, _, _ = load_current(main_fold)
            scratch, sm, sb, settings, expected = strong_scratch(held, scratch_fold, key)
            late = None
            if config['weight']:
                path = Path(config['checkpoint'])
                if sha(path) != config['sha256']:
                    raise ValueError(f'{held}: tuned BrainMagick checkpoint changed')
                late = LateLayers(net.core).to(device).eval().requires_grad_(False)
                late.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['state'])

            def prepare(split, rows):
                path = cache['files'][split]
                anchor = ValidationSplit(main_fold, rows, metadata, path, config, net, head, mean, basis,
                                         alpha, adj, pool, late)
                prior = Split(scratch_fold, rows, sm, sb, path)
                reference = reference_rows(scratch_fold, held if split == 'test' else split)
                extra = prior.calibrated(prior.queries(scratch, prior.rows), prior.profile(scratch, reference),
                                         settings['calibration'][0])
                scores = combined(anchor.table, extra, settings['blend'])
                return CandidatePairs(anchor.data, scores, anchor.pool, inputs.roster), anchor

            entries = {s: [(r, t, forms[r, t]) for r, t in main_fold.validation if r == s]
                       for s in main_fold.split_counts}
            validation = []
            for split, rows in entries.items():
                print(f'{held}: extracting comparison maps on {split} validation', flush=True)
                pairs, anchor = prepare(split, rows)
                validation.append((pairs, pairs.features(anchor.brain, anchor.audio)))
                del anchor
            choices, grid, reference = choose(validation, device)
            if not np.allclose(reference, settings['ensemble_validation'], atol=1e-6, rtol=0):
                raise ValueError(f'{held}: validation result of the strongest ensemble did not reproduce')
            models = {}
            for mode, picked in choices.items():
                if not picked['epoch']:
                    continue
                model, optimizer = fresh(mode, SEED, device)
                rng = np.random.default_rng(SEED)
                for _ in range(picked['epoch']):
                    step(model, optimizer, validation, rng, device)
                file = work / f'{mode}.pt'
                save_checkpoint(file, {'model': cpu_weights(model), 'settings': picked, 'protocol': protocol})
                picked['checkpoint'] = sha(file)
                models[mode] = model.eval()
            del validation
            clear_device_cache()
            print(f'{held}: running the held-story comparison', flush=True)
            test, anchor = prepare('test', main_fold.test)
            initial = test.measure()
            reference = np.asarray([[expected[p][m] for m in METRICS[:2]] for p in test.people])
            if not np.allclose(initial[:, :2], reference, atol=1e-6, rtol=0):
                raise ValueError(f'{held}: held-out result of the strongest ensemble did not reproduce')
            onsets = np.array([t for _, t, _ in main_fold.test])
            actual_shift = float(np.min(np.abs(onsets - np.roll(onsets, len(onsets) // 2))) / RATE)
            if actual_shift < 30:
                raise ValueError(f'{held}: displaced control is too close to its target')
            results = {'baseline': initial, **{mode: initial for mode in MODES}}
            controls = {}
            if models:
                maps = test.features(anchor.brain, anchor.audio)
                displaced = test.features(anchor.brain, anchor.audio, displaced=True)
                for mode, model in models.items():
                    strength = choices[mode]['strength']
                    results[mode] = test.measure(predict(model, test, maps, device), strength)
                    controls[mode] = test.measure(predict(model, test, displaced, device), strength)
                del maps, displaced
            winner = max(('baseline', *MODES),
                         key=lambda m: metric(settings['ensemble_validation'] if m == 'baseline'
                                              else choices[m]['validation']))
            results['selected'] = results[winner]

            def mapped(table):
                return {m: {p: dict(zip(METRICS, map(float, row), strict=True))
                            for p, row in zip(test.people, values, strict=True)} for m, values in table.items()}

            publish_json(target, {'protocol': protocol, 'windows': len(onsets), 'choice': winner, 'settings': choices,
                                  'validation': grid, 'test': mapped(results), 'control': mapped(controls),
                                  'diagnostics': test.diagnostics(), 'minimum_displacement_s': actual_shift})
            print(f'{held}: {winner}; { {k: (100 * v.mean(0)[:2]).round(3).tolist() for k, v in results.items()} }',
                  flush=True)
            del anchor, net, head, late, scratch
            clear_device_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held', nargs='+', choices=BIRCH_TRAIN, default=list(BIRCH_TRAIN))
    run(parser.parse_args().held)
