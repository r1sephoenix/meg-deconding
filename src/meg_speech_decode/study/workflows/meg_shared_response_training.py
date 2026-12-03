"""Compare ranking losses and batch sizes for a trained shared-response matching head."""

from study_paths import clear_device_cache

import argparse
from dataclasses import asdict, dataclass
import fcntl
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from brainmagick_content import ContentFold, source_trials
from brainmagick_dual_window import align_metadata, hard_candidates
from brainmagick_mps import RATE, WIN, Inputs, cpu_weights, publish_json, read_json, run_lock_path, save_checkpoint
from brainmagick_retrieval_refinement import OUT as REFINEMENT
from brainmagick_segment_match import MANIFEST
from brainmagick_temporal_verifier import strong_scratch
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN
from meg_forward_architectures import LOOKBACK, overlap_views, window_vector
from meg_forward_fusion import OUT as FUSION, Mix, option_key
from meg_forward_fusion_multiband import OUT as MULTIBAND, Rule as BandRule
from meg_forward_retrieval import BANK_METRICS, Search
from meg_forward_retrieval_mix import OUT as MIX
from meg_forward_temporal_noise import ORDER, whiten_time
from meg_forward_temporal_refit import OUT as REFIT
from meg_scratch_encoder import Reference
from meg_scratch_temporal_alternatives import OUT as ARCHITECTURE
from meg_shared_response import LATENT, OUT as SHARED, Comparison, Rule, SharedResponse
from retest_lexical_mtrf import acoustic_features
from retest_phone_qc import SOURCE, sha


OUT = SHARED / 'learned_matching'
SEED = 281211
LOSSES = ('softmax', 'pairwise', 'joint')
BATCHES = (24, 72)
CHECKS = (2, 4, 8)
PER_STORY = 216
HARD, RANDOM = 6, 8
WEIGHTS = (.15, .24, .34, .46)
KEEP = (.75, 1.)


def key(loss, batch):
    return f'{loss}_{batch}'


class TemporalReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.small = nn.Linear(LATENT, 16)
        self.time = nn.Conv1d(16, 16, kernel_size=5, padding=2, groups=16)
        self.out = nn.Linear(16, LATENT, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, x):
        x = x - x.mean(dim=1, keepdim=True)
        rms = x.square().mean(dim=(1, 2), keepdim=True).clamp_min(1e-7).sqrt()
        z = self.small(x / rms)
        z = self.time(z.transpose(1, 2)).transpose(1, 2)
        return x + rms * self.out(F.gelu(z))


class Matcher(nn.Module):
    def __init__(self):
        super().__init__()
        self.audio = TemporalReadout()
        self.meg = TemporalReadout()


def meg_latent(model, rows, p):
    _, space = model.trf['shared'][p]
    ar, std = model.filters['shared'][p]
    y = model.source_window(rows, p) @ space
    return overlap_views(whiten_time(y, ar, std)) @ model.response_meg['listeners'][p]


def audio_latent(model, rows):
    return model.candidates(rows)[:, ORDER + LOOKBACK:] @ model.response_sound['listeners']


class TrainingPart:
    def __init__(self, model, entries, metadata):
        self.rows = [(s, t) for s, t, _ in entries]
        words = np.array([w for _, _, w in entries])
        onset = np.array([t for _, t in self.rows])
        self.sound = audio_latent(model, self.rows)
        self.brain = torch.stack([meg_latent(model, self.rows, p) for p in range(len(model.fold.inputs.roster))])
        self.hard = hard_candidates(self.rows, words, [metadata[r]['phones'] for r in self.rows], HARD)
        self.random = [np.flatnonzero((abs(onset - onset[j]) >= WIN) & (words != w)
                                     & ~np.isin(np.arange(len(words)), self.hard[j]))
                       for j, w in enumerate(words)]
        if min(map(len, self.random)) < RANDOM or len(self.rows) < PER_STORY:
            raise ValueError('Too few independent training windows for the matched comparisons')

    def allocation(self, rng, people):
        picked = rng.choice(len(self.rows), size=PER_STORY, replace=False)
        p = rng.integers(people, size=len(picked))
        rest = np.stack([rng.choice(self.random[j], RANDOM, replace=False) for j in picked])
        candidates = np.column_stack((picked, self.hard[picked], rest))
        return (self, picked, p, candidates)


def cost(logits, estimate, template, mode):
    real = logits[:, :1]
    if mode == 'pairwise':
        return F.softplus((logits[:, 1:] - real + .06) / .08).mean()
    labels = torch.zeros(len(logits), dtype=torch.long, device=logits.device)
    contrast = F.cross_entropy(logits / .08, labels)
    if mode == 'joint':
        x, y = (window_vector(k) * k.shape[1:].numel() ** .5 for k in (estimate, template))
        contrast = contrast + .15 * F.smooth_l1_loss(x, y, beta=.65)
    return contrast


def epoch(net, opt, schedule, batch, loss):
    net.train()
    values = []
    for part, targets, who, candidates in schedule:
        device = part.sound.device
        for start in range(0, len(targets), batch):
            rows = slice(start, start + batch)
            x = torch.as_tensor(targets[rows], device=device)
            p = torch.as_tensor(who[rows], device=device)
            pool, index = np.unique(candidates[rows], return_inverse=True)
            pool = torch.as_tensor(pool, device=device)
            relative = torch.as_tensor(index.reshape(candidates[rows].shape), device=device)
            audio = net.audio(part.sound[pool])
            response = net.meg(part.brain[p, x])
            logits = (window_vector(response) @ window_vector(audio).T).gather(1, relative)
            value = cost(logits, response, audio[relative[:, 0]], loss)
            opt.zero_grad(set_to_none=True)
            value.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            values.append(value.detach())
    average = torch.stack(values).mean().item()
    if not np.isfinite(average):
        raise FloatingPointError(f'Nonfinite training loss for {loss} with batch {batch}')
    return average


class Bank:
    def __init__(self, model):
        self.model = model

    @torch.inference_mode()
    def scores(self, rows, control, people, index):
        self.sound = audio_latent(self.model, rows)
        self.lookup = index
        self.brain = [(meg_latent(self.model, rows, p), meg_latent(self.model, control, p)) for p in people]
        return self.model.scores(rows, control, people, index)

    @torch.inference_mode()
    def score(self, net):
        target = window_vector(net.audio(self.sound))[self.lookup]
        return tuple(torch.stack([window_vector(net.meg(v[j])) @ target.T for v in self.brain]) for j in (0, 1))


@dataclass(frozen=True)
class Parameters:
    keep_old: float
    weight: float
    epoch: int


class Evaluation:
    def __init__(self, reader, bank, gate, mix, frequency, current):
        self.reader = reader
        self.bank = bank
        self.previous = Comparison(reader, gate, mix, frequency)
        self.gate = self.previous.previous.reference.gate
        self.current = current

    def baseline(self, extra=False):
        return self.previous.accuracy(self.current, extra)

    def refresh(self, net):
        self.reader.raw['trained'] = self.bank.score(net)
        self.evidence = self.reader.table('trained')

    def score(self, params, extra=False):
        table = (params.keep_old * self.previous.fixed +
                 params.weight * self.gate * self.evidence)
        return self.reader.measure(table, 1., extra)

    def independent(self, shifted=False):
        evidence = self.reader.table('trained', True) if shifted else self.evidence
        return self.reader.measure(evidence, extra=True, independent=True)


def fit(train, valid, folder, protocol, device, people):
    original = np.stack([v.baseline().mean(0) for v in valid])
    current = {'scores': original.mean(0).tolist(), 'wins': 0}
    torch.manual_seed(SEED)
    initial = cpu_weights(Matcher())
    networks, optims, best, accepted = {}, {}, {}, {}
    for loss in LOSSES:
        for batch in BATCHES:
            name = key(loss, batch)
            network = Matcher().to(device)
            network.load_state_dict(initial)
            networks[name] = network
            optims[name] = torch.optim.AdamW(network.parameters(), lr=.002, weight_decay=.045)
            best[name], accepted[name] = None, None
    history = []
    for n in range(1, CHECKS[-1] + 1):
        rng = np.random.default_rng(SEED + n)
        schedule = [p.allocation(rng, people) for p in train]
        record = {}
        for loss in LOSSES:
            for batch in BATCHES:
                name = key(loss, batch)
                model = networks[name]
                record[name] = {'loss': epoch(model, optims[name], schedule, batch, loss)}
                if n not in CHECKS:
                    continue
                model.eval()
                for v in valid:
                    v.refresh(model)
                grid = []
                for keep in KEEP:
                    for w in WEIGHTS:
                        params = Parameters(keep, w, n)
                        stats = np.stack([v.score(params).mean(0) for v in valid])
                        wins = int(np.count_nonzero(stats[:, 0] - original[:, 0] > 1e-10))
                        grid.append({'parameters': asdict(params), 'scores': stats.mean(0).tolist(), 'wins': wins})
                record[name]['validation'] = grid
                chosen = max(grid, key=option_key)
                improvements = [r for r in grid if r['wins'] >= 2 and option_key(r) > option_key(current)]
                eligible = max(improvements, key=option_key) if improvements else None
                new = best[name] is None or option_key(chosen) > option_key(best[name])
                qualified = eligible is not None and (accepted[name] is None or option_key(eligible) > option_key(accepted[name]))
                if new or qualified:
                    file = folder / f'{name}_{n:02}.pt'
                    save_checkpoint(file, {'model': cpu_weights(model), 'protocol': protocol})
                    digest = sha(file)
                    if new:
                        best[name] = {**chosen, 'checkpoint': digest}
                    if qualified:
                        accepted[name] = {**eligible, 'checkpoint': digest}
        history.append({'epoch': n, 'arms': record})
        print(f'{folder.name}: training heads {n}/{CHECKS[-1]} '
              f'{ {k:round(r["loss"], 3) for k, r in record.items()} }', flush=True)
    options = {'current': current, **{k: v for k, v in accepted.items() if v is not None}}
    selected = max(options, key=lambda k: option_key(options[k]))
    publish_json(folder / 'training.json', {'history': history, 'best': best,
                                           'qualified': options, 'selected': selected})
    return best, options, selected


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials, tracks, _, annotation, phones = source_trials(inputs)
    meta = align_metadata(trials)
    words = {(s, t): w for group in trials.values() for s, t, w in group}
    architecture = read_json(ARCHITECTURE / 'summary.json')
    configurations = read_json(MANIFEST)['late_audio']
    wave = {s: sha(SOURCE[s]) for s in inputs.audio}
    audio = {s: acoustic_features(SOURCE[s], np.arange(len(t)) / RATE) for s, t in inputs.audio.items()}
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for held in stories:
            cache = read_json(REFINEMENT / held / 'cache.json')
            known = cache['protocol']['source']['source']
            if known['input'] != inputs.fingerprint or known['annotations'] != annotation or known['phone_files'] != phones:
                raise ValueError(f'{held}: benchmark inputs differ')
            sources = {k: p / held / 'comparison.json' for k, p in (
                ('shared', SHARED), ('frequency', MULTIBAND), ('fusion', FUSION), ('linear', REFIT), ('gate', MIX))}
            saved, band, fusion, linear, previous_gate = (read_json(p) for p in sources.values())
            if (linear['protocol']['audio'] != wave
                    or any(saved['protocol']['settings'][k] != sha(sources[k]) for k in sources if k != 'shared')):
                raise ValueError(f'{held}: the original shared model used different inputs')
            gate = previous_gate['settings'][previous_gate['choice']]['setting']['gate']
            mix = Mix(**fusion['settings']['fusion']['mix'])
            frequency = BandRule(**band['selection']['forced']['rule'])
            anchor = saved['settings'][saved['choice']]
            current = Rule(**anchor['rule'])
            protocol = {'code': sha(Path(__file__)), 'source': sha(sources['shared']), 'cache': cache['cache_sha256'],
                        'losses': list(LOSSES), 'batches': list(BATCHES), 'examples_per_story': PER_STORY,
                        'epochs': CHECKS[-1], 'seed': SEED}
            folder = OUT / held
            folder.mkdir(exist_ok=True)
            result = folder / 'comparison.json'
            if result.exists():
                if read_json(result)['protocol'] != protocol:
                    raise ValueError(f'{held}: previous comparison used a different training plan')
                continue
            files = cache['files']
            if any(sha(Path(p)) != cache['cache_sha256'][s] for s, p in files.items()):
                raise ValueError(f'{held}: archived score files changed')
            fold = ContentFold(inputs, held, trials, tracks)
            fold.device = device
            model = SharedResponse(fold, audio, linear['settings']['refit']['setting']['mode'])
            key_source = architecture['details'][held]['final_ensemble']
            scratch, mean, basis, settings, _ = strong_scratch(held, fold, key_source)
            reference = Reference(inputs, held, trials, tracks, meta, configurations[held], device)

            def make(rows, name):
                holder = Bank(model)
                reader = Search(holder, reference, scratch, fold, mean, basis, settings, rows, files[name],
                                held if name == 'test' else name)
                return Evaluation(reader, holder, gate, mix, frequency, current)

            valid = [make([(s, t, words[s, t]) for s, t in fold.validation if s == name], name)
                     for name in fold.split_counts]
            real = np.mean([v.baseline().mean(0) for v in valid], axis=0)
            if not np.allclose(real, anchor['scores'], rtol=0, atol=1e-6):
                raise ValueError(f'{held}: existing ensemble validation does not match')
            train = [TrainingPart(model, [(s, t, words[s, t]) for s, t in fold.train if s == name], meta)
                     for name in fold.split_counts]
            best, qualified, chosen = fit(train, valid, folder, protocol, device, len(inputs.roster))
            del train, valid
            clear_device_cache()
            test = make(fold.test, 'test')
            people = [inputs.roster[p] for p in test.reader.people]
            base = test.baseline(True)
            original = np.asarray([[saved['test']['selected'][p][m] for m in BANK_METRICS] for p in people])
            if not np.allclose(original, base, rtol=0, atol=1e-6):
                raise ValueError(f'{held}: existing ensemble does not match on held-out speech')
            output, independent, controls = {'current': base}, {}, {}
            net = Matcher().to(device).eval()

            def score(model_name, config):
                params = Parameters(**config['parameters'])
                file = folder / f'{model_name}_{params.epoch:02}.pt'
                state = torch.load(file, map_location='cpu', weights_only=True)
                if state['protocol'] != protocol or sha(file) != config['checkpoint']:
                    raise ValueError(f'{held}: trained head checkpoint changed')
                net.load_state_dict(state['model'])
                test.refresh(net)
                return test.score(params, True)

            for name, config in best.items():
                output[name] = score(name, config)
                independent[name] = test.independent()
                controls[name] = test.independent(True)
            output['selected'] = base if chosen == 'current' else score(chosen, qualified[chosen])
            ticks = np.asarray([t for _, t, _ in fold.test])
            gap = float(np.min(abs(ticks - np.roll(ticks, len(ticks) // 2))) / RATE)
            if gap < 30:
                raise ValueError(f'{held}: displaced control is too close to its window')

            def pack(values):
                return {k: {p: dict(zip(BANK_METRICS, map(float, x), strict=True))
                            for p, x in zip(people, rows, strict=True)} for k, rows in values.items()}

            publish_json(result, {'protocol': protocol, 'windows': len(fold.test), 'choice': chosen,
                                  'best': best, 'qualified': qualified, 'test': pack(output),
                                  'independent': pack(independent), 'control': pack(controls),
                                  'parameters': sum(p.numel() for p in net.parameters())})
            print(f'{held}: chose {chosen}, '
                  f'{ {k: (100 * v.mean(0)[:2]).round(3).tolist() for k, v in output.items()} }', flush=True)
            del net, test, reference, scratch, model
            clear_device_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held', nargs='+', choices=BIRCH_TRAIN, default=list(BIRCH_TRAIN))
    run(parser.parse_args().held)
