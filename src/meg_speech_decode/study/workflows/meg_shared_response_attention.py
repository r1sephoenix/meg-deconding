"""Compare a local audio Transformer and a matched convolution using a shared neural target."""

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
from brainmagick_dual_window import align_metadata
from brainmagick_mps import RATE, Inputs, cpu_weights, publish_json, read_json, run_lock_path, save_checkpoint
from brainmagick_retrieval_refinement import OUT as REFINEMENT
from brainmagick_segment_match import MANIFEST
from brainmagick_temporal_verifier import strong_scratch
from gpu_backend import requested_device, solve_ridge
from linguistic_inputs import BIRCH_TRAIN
from meg_forward_architectures import LOOKBACK, innovation_at, window_vector
from meg_forward_fusion import OUT as FUSION, Mix, option_key
from meg_forward_fusion_multiband import OUT as MULTIBAND, Rule as BandRule
from meg_forward_retrieval import BANK_METRICS, Search, grids
from meg_forward_retrieval_mix import OUT as MIX
from meg_forward_temporal_noise import ORDER, contiguous
from meg_forward_temporal_refit import OUT as REFIT, normal_observation
from meg_scratch_encoder import Reference
from meg_scratch_temporal_alternatives import OUT as ARCHITECTURE
from meg_shared_response import LATENT, OUT as SHARED, Comparison, Rule, SharedResponse
from meg_shared_response_training import meg_latent
from retest_lexical_mtrf import acoustic_features
from retest_phone_qc import SOURCE, sha


OUT = SHARED / 'attention'
SEED = 281219
WIDTH, HEADS, RADIUS = 72, 4, 12
LENGTH, BATCH, UPDATES = 73, 24, 48
CHECKS = (2, 4, 8, 12)
WEIGHTS = (.10, .15, .24, .34, .46, .58)
NETWORKS = ('convolution', 'transformer')
MODES = ('linear', *NETWORKS)


class TemporalPredictor(nn.Module):
    def __init__(self, input_dims, mode):
        super().__init__()
        self.mode = mode
        self.input = nn.Sequential(nn.LayerNorm(input_dims), nn.Linear(input_dims, WIDTH), nn.GELU())
        self.norm = nn.LayerNorm(WIDTH)
        if mode == 'transformer':
            self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
            self.mix_out = nn.Linear(WIDTH, WIDTH)
            self.relative = nn.Parameter(torch.zeros(HEADS, 2 * RADIUS + 1))
        else:
            self.conv = nn.Conv1d(WIDTH, WIDTH, 2 * RADIUS + 1, padding=RADIUS, groups=6)
        self.mlp = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 2 * WIDTH),
                                 nn.GELU(), nn.Dropout(.12), nn.Linear(2 * WIDTH, WIDTH))
        self.drop = nn.Dropout(.12)
        self.output = nn.Linear(WIDTH, LATENT)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def attention(self, z):
        n, t, _ = z.shape
        q, k, v = self.qkv(z).reshape(n, t, 3, HEADS, WIDTH // HEADS).permute(2, 0, 3, 1, 4).unbind()
        d = torch.arange(t, device=z.device)
        delay = d[None] - d[:, None]
        bias = self.relative[:, (delay + RADIUS).clamp(0, 2 * RADIUS)]
        energy = (q @ k.transpose(-2, -1)) / (WIDTH // HEADS) ** .5 + bias
        prob = energy.masked_fill(delay.abs() > RADIUS, -torch.inf).softmax(dim=-1)
        return self.mix_out((prob @ v).transpose(1, 2).reshape(n, t, WIDTH))

    def forward(self, audio):
        z = self.input(audio)
        local = self.norm(z)
        correction = (self.attention(local) if self.mode == 'transformer'
                      else self.conv(local.transpose(1, 2)).transpose(1, 2))
        z = z + self.drop(correction)
        return self.output(z + self.drop(self.mlp(z)))


class Teacher:
    def __init__(self, model):
        self.model = model
        grid = grids(model.fold)
        x = np.concatenate([model.design.design(s, t) for s, t in grid.items()])
        self.audio = torch.as_tensor(x - model.xmean, device=model.device)
        ticks = torch.as_tensor(contiguous(grid, ORDER + LOOKBACK), device=model.device)
        if len(ticks) < 2000:
            raise ValueError('Too few valid aligned frames for the group response')
        response = torch.zeros((len(ticks), LATENT), device=model.device)
        for p, (_, projection) in enumerate(model.trf['shared']):
            y = normal_observation(model, grid, p) @ projection
            ar, scale = model.filters['shared'][p]
            lag = torch.cat([innovation_at(y, ticks - i, ar, scale) for i in range(LOOKBACK + 1)], dim=-1)
            response += lag @ model.response_meg['listeners'][p]
        response /= len(model.trf['shared'])
        response -= response.mean(0, keepdim=True)
        self.scale = response.std(0).clamp_min(1e-5)
        self.target = torch.zeros((len(x), LATENT), device=model.device)
        self.target[ticks] = response / self.scale
        train = self.audio[ticks]
        train = train - train.mean(0, keepdim=True)
        gram = train.T @ train / len(train)
        self.linear = solve_ridge(gram, train.T @ (response / self.scale) / len(train),
                                  .15 * gram.diagonal().mean().item(), unpenalized_last=False)
        self.ends = contiguous(grid, ORDER + LOOKBACK + LENGTH - 1)
        if len(self.ends) < 1000:
            raise ValueError('Too few contiguous examples for temporal prediction')

    def draw(self, rng):
        ends = rng.choice(self.ends, BATCH, replace=False)
        ids = torch.as_tensor(ends[:, None] - LENGTH + 1 + np.arange(LENGTH),
                              device=self.audio.device, dtype=torch.long)
        return self.audio[ids], self.target[ids]

    def train_epoch(self, net, opt, epoch):
        net.train()
        rng = np.random.default_rng(SEED + epoch)
        torch.manual_seed(SEED + epoch)
        training = []
        for _ in range(UPDATES):
            sound, known = self.draw(rng)
            delta = net(sound)
            predict = sound @ self.linear + delta
            error = F.smooth_l1_loss(predict, known, beta=.8)
            match = 1 - (window_vector(predict) * window_vector(known)).sum(1).mean()
            losses = error + .20 * match + .12 * delta.square().mean()
            opt.zero_grad(set_to_none=True)
            losses.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            training.append(torch.stack((error.detach(), match.detach())))
        cells = torch.stack(training).mean(0).cpu().numpy()
        if not np.isfinite(cells).all():
            raise FloatingPointError('Nonfinite prediction error')
        return cells.tolist()


class Bank:
    def __init__(self, old, teacher):
        self.model, self.teacher = old, teacher

    @torch.inference_mode()
    def scores(self, rows, controls, people, order):
        self.audio = self.model.candidates(rows)[:, ORDER + LOOKBACK:]
        self.brain = [(window_vector(meg_latent(self.model, rows, p)),
                       window_vector(meg_latent(self.model, controls, p))) for p in people]
        self.order = order
        self.linear = self.audio @ self.teacher.linear
        scores = self.model.scores(rows, controls, people, order)
        scores['linear'] = self.compare_audio(self.linear)
        return scores

    def compare_audio(self, standardized):
        target = window_vector(standardized * self.teacher.scale)[self.order]
        return tuple(torch.stack([v[k] @ target.T for v in self.brain]) for k in (0, 1))

    @torch.inference_mode()
    def network(self, net):
        delta = torch.cat([net(chunk) for chunk in self.audio.split(64)])
        return self.compare_audio(self.linear + delta)


@dataclass(frozen=True)
class Plan:
    mode: str
    weight: float
    epoch: int = 0


class Evaluate:
    def __init__(self, reader, bank, old_gate, old_mix, band, current):
        self.reader, self.bank, self.current = reader, bank, current
        self.previous = Comparison(reader, old_gate, old_mix, band)
        self.gate = self.previous.previous.reference.gate
        self.tables = {'linear': reader.table('linear')}

    def update(self, mode, model):
        self.reader.raw[mode] = self.bank.network(model)
        self.tables[mode] = self.reader.table(mode)

    def estimate(self, plan, extras=False):
        if plan.mode == 'current':
            return self.previous.accuracy(self.current, extras)
        return self.reader.measure(self.current.keep_old * self.previous.fixed +
                                   plan.weight * self.gate * self.tables[plan.mode], 1., extras)

    def standalone(self, word, wrong=False):
        mode = 'listeners' if word == 'current' else word
        table = self.reader.table(mode, True) if wrong else (
            self.previous.new[mode] if word == 'current' else self.tables[mode])
        return self.reader.measure(table, extra=True, independent=True)


def fit(teacher, valid, work, protocol, device):
    first = np.stack([v.estimate(Plan('current', 0.)).mean(0) for v in valid])
    initial = {'plan': asdict(Plan('current', 0.)), 'scores': first.mean(0).tolist(), 'wins': 0}

    def trial(mode, step):
        values = []
        for w in WEIGHTS:
            params = Plan(mode, w, step)
            rate = np.stack([v.estimate(params).mean(0) for v in valid])
            wins = int(np.count_nonzero(rate[:, 0] - first[:, 0] > 1e-10))
            values.append({'plan': asdict(params), 'scores': rate.mean(0).tolist(), 'wins': wins})
        return values

    linear = trial('linear', 0)
    best = {'linear': max(linear, key=option_key)}
    passed = {'current': initial}
    choices = [r for r in linear if r['wins'] >= 2]
    if choices:
        passed['linear'] = max(choices, key=option_key)
    history = []
    models, opt = {}, {}
    for mode in NETWORKS:
        torch.manual_seed(SEED)
        models[mode] = TemporalPredictor(teacher.audio.shape[-1], mode).to(device)
        opt[mode] = torch.optim.AdamW(models[mode].parameters(), lr=.001, weight_decay=.055)
    for step in range(1, CHECKS[-1] + 1):
        record = {}
        for mode, net in models.items():
            record[mode] = {'loss': teacher.train_epoch(net, opt[mode], step)}
            if step not in CHECKS:
                continue
            net.eval()
            for x in valid:
                x.update(mode, net)
            grid = trial(mode, step)
            pick = max(grid, key=option_key)
            good = [r for r in grid if r['wins'] >= 2 and option_key(r) > option_key(initial)]
            passed_step = max(good, key=option_key) if good else None
            new_best = mode not in best or option_key(pick) > option_key(best[mode])
            new_safe = passed_step and (mode not in passed or option_key(passed_step) > option_key(passed[mode]))
            if new_best or new_safe:
                path = work / f'{mode}_{step:02}.pt'
                save_checkpoint(path, {'model': cpu_weights(net), 'protocol': protocol})
                digest = sha(path)
                if new_best:
                    best[mode] = {**pick, 'checkpoint': digest}
                if new_safe:
                    passed[mode] = {**passed_step, 'checkpoint': digest}
            record[mode]['validation'] = grid
        history.append({'epoch': step, 'arms': record})
        print(f'{work.name}: audio heads {step}/{CHECKS[-1]}, '
              f'{ {k:np.round(r["loss"], 4).tolist() for k,r in record.items()} }', flush=True)
    winner = max(passed, key=lambda k: option_key(passed[k]))
    publish_json(work / 'training.json', {'baseline': initial, 'linear_grid': linear,
                                         'history': history, 'best': best, 'passed': passed,
                                         'parameters': {k: sum(p.numel() for p in m.parameters()) for k, m in models.items()},
                                         'winner': winner})
    return models, initial, best, passed, winner


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials, tracks, _, annotations, phones = source_trials(inputs)
    meta = align_metadata(trials)
    words = {(s, t): w for p in trials.values() for s, t, w in p}
    baseline = read_json(ARCHITECTURE / 'summary.json')
    controls = read_json(MANIFEST)['late_audio']
    waves = {s: sha(SOURCE[s]) for s in inputs.audio}
    audio = {s: acoustic_features(SOURCE[s], np.arange(len(t)) / RATE) for s, t in inputs.audio.items()}
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for held in stories:
            cache = read_json(REFINEMENT / held / 'cache.json')
            src = cache['protocol']['source']['source']
            if src['input'] != inputs.fingerprint or src['annotations'] != annotations or src['phone_files'] != phones:
                raise ValueError(f'{held}: benchmark data changed')
            sources = {k: path / held / 'comparison.json' for k, path in (
                ('shared', SHARED), ('frequency', MULTIBAND), ('fusion', FUSION), ('linear', REFIT), ('gate', MIX))}
            shared, freq, fusion, previous, gating = (read_json(p) for p in sources.values())
            if (previous['protocol']['audio'] != waves
                    or any(shared['protocol']['settings'][k] != sha(p) for k, p in sources.items() if k != 'shared')):
                raise ValueError(f'{held}: the source of the common model changed')
            gate = gating['settings'][gating['choice']]['setting']['gate']
            mix = Mix(**fusion['settings']['fusion']['mix'])
            bands = BandRule(**freq['selection']['forced']['rule'])
            reference_rule = shared['settings'][shared['choice']]
            current = Rule(**reference_rule['rule'])
            protocol = {'code': sha(Path(__file__)), 'prior': sha(sources['shared']), 'cache': cache['cache_sha256']}
            work = OUT / held
            work.mkdir(exist_ok=True)
            path = work / 'comparison.json'
            if path.exists():
                if read_json(path)['protocol'] != protocol:
                    raise ValueError(f'{held}: conflicting test output')
                continue
            files = cache['files']
            if any(sha(Path(p)) != cache['cache_sha256'][s] for s, p in files.items()):
                raise ValueError(f'{held}: score bank changed')
            fold = ContentFold(inputs, held, trials, tracks)
            fold.device = device
            model = SharedResponse(fold, audio, previous['settings']['refit']['setting']['mode'])
            teacher = Teacher(model)
            scratch, mean, basis, params, _ = strong_scratch(held, fold, baseline['details'][held]['final_ensemble'])
            ref = Reference(inputs, held, trials, tracks, meta, controls[held], device)

            def prepare(rows, split):
                holder = Bank(model, teacher)
                reader = Search(holder, ref, scratch, fold, mean, basis, params, rows, files[split],
                                held if split == 'test' else split)
                return Evaluate(reader, holder, gate, mix, bands, current)

            validation = [prepare([(s, t, words[s, t]) for s, t in fold.validation if s == name], name)
                          for name in fold.split_counts]
            models, base, settings, picked, chosen = fit(teacher, validation, work, protocol, device)
            if not np.allclose(base['scores'], reference_rule['scores'], rtol=0, atol=1e-6):
                raise ValueError(f'{held}: existing ensemble differs on validation')
            del validation
            clear_device_cache()
            test = prepare(fold.test, 'test')
            participants = [inputs.roster[p] for p in test.reader.people]
            result = {'current': test.estimate(Plan('current', 0.), True)}
            previous = np.array([[shared['test']['selected'][p][m] for m in BANK_METRICS] for p in participants])
            if not np.allclose(previous, result['current'], rtol=0, atol=1e-6):
                raise ValueError(f'{held}: existing ensemble differs on held-out speech')

            def evaluate(config):
                plan = Plan(**config['plan'])
                if plan.mode in NETWORKS:
                    weight = work / f'{plan.mode}_{plan.epoch:02}.pt'
                    record = torch.load(weight, map_location='cpu', weights_only=True)
                    if sha(weight) != config['checkpoint'] or record['protocol'] != protocol:
                        raise ValueError(f'{held}: an acoustic model checkpoint changed')
                    network = models[plan.mode]
                    network.load_state_dict(record['model'])
                    test.update(plan.mode, network.eval())
                return test.estimate(plan, True)

            solo, wrong = {'current': test.standalone('current')}, {'current': test.standalone('current', True)}
            for mode, cfg in settings.items():
                result[mode] = evaluate(cfg)
                solo[mode] = test.standalone(mode)
                wrong[mode] = test.standalone(mode, True)
            result['selected'] = evaluate(picked[chosen])
            ticks = np.asarray([t for _, t, _ in fold.test])
            distance = float(np.min(abs(ticks - np.roll(ticks, len(ticks) // 2))) / RATE)
            if distance < 30:
                raise ValueError(f'{held}: displaced control is too close to the target')

            def pack(variants):
                return {k: {p: dict(zip(BANK_METRICS, map(float, r), strict=True))
                            for p, r in zip(participants, a, strict=True)} for k, a in variants.items()}

            publish_json(path, {'protocol': protocol, 'windows': len(fold.test), 'choice': chosen,
                               'settings': settings, 'picked': picked, 'test': pack(result),
                               'independent': pack(solo), 'control': pack(wrong), 'minimum_shift_s': distance})
            print(f'{held}: top 1 / top 10 '
                  f'{ {k:(100*a.mean(0)[:2]).round(3).tolist() for k,a in result.items()} }, choice {chosen}',
                  flush=True)
            del test, models, teacher, model, ref, scratch
            clear_device_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held', nargs='+', choices=BIRCH_TRAIN, default=list(BIRCH_TRAIN))
    run(parser.parse_args().held)
