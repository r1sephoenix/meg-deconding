"""Compare frozen model combinations and extra synchronized speech windows on the same words."""

from study_paths import cache_path, clear_device_cache

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch

from brainmagick_content import GAP, ContentFold, source_trials
from brainmagick_dual_window import align_metadata
from brainmagick_mps import RATE, WIN, Inputs, publish_json, read_json, run_lock_path
from brainmagick_temporal_verifier import strong_scratch
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN
from meg_forward_fusion import FusionForward, option_key
from meg_forward_retrieval import BANK_METRICS, FRAMES, STEP, Search
from meg_scratch_encoder import row_std
from meg_shared_response_attention import (
    ARCHITECTURE, FUSION, MANIFEST, MIX, MULTIBAND, NETWORKS, REFINEMENT, REFIT, SHARED,
    OUT as ATTENTION, Bank, BandRule, Evaluate, Mix, Plan, Reference, Rule, SharedResponse,
    Teacher, TemporalPredictor,
)
from meg_shared_response_training import audio_latent, meg_latent, window_vector
from retest_lexical_mtrf import acoustic_features
from retest_phone_qc import SOURCE, sha


OUT = ATTENTION / 'context_durations'
WINDOWS = {3: (0.,), 3.5: (-.25, .25), 4: (-.5, .5), 5: (-1., 1.),
           6: (-1.5, 1.5), 9: (-3., -1.5, 1.5, 3.)}
DURATIONS = tuple(n for n in WINDOWS if n > 3)
CONTEXT_WEIGHTS = (0., .15, .30, .50, .75, 1., 1.4, 2.)
COEFFICIENTS = ((.50, .25, .25), (.25, .50, .25), (.25, .25, .50),
                (0., .50, .50), (.50, .50, 0.), (.50, 0., .50))
STRICT_RULES = ('legacy', *COEFFICIENTS)
METRICS = BANK_METRICS[:2]


class Observations(Bank):
    def scores(self, rows, controls, people, order):
        self.controls = controls
        return super().scores(rows, controls, people, order)


def valid_support(fold, rows, offset, people, inner):
    story = rows[0][0]
    starts = np.asarray([t + round(RATE * offset) for s, t in rows])
    use = (starts >= 0) & (starts + WIN <= len(fold.inputs.audio[story]))
    if inner:
        first = round(fold.split_counts[story]['cut_s'] * RATE) + GAP
        use &= starts >= first
    for p in people:
        person = fold.inputs.roster[p]
        clock = fold.inputs.clocks[person, story]
        bounds = np.rint(RATE * clock['offset_s'] + clock['scale'] *
                         (starts[:, None] + np.asarray([FRAMES[0], FRAMES[-1] + STEP - 1])))
        use &= (bounds[:, 0] >= 0) & (bounds[:, 1] < len(fold.inputs.meg[person, story]))
    return use, [(story, t) for t in starts[use]]


def calibrate(raw, null):
    controls = row_std(null)
    tail = controls.topk(max(1, controls.shape[1] // 8), dim=1).values.mean(1)
    center = .4 * controls.mean(1) + .6 * tail
    return row_std(raw) - .8 * (center - center.mean(-1, keepdim=True))[:, None, :]


def scatter(template, values, queries, candidates):
    # Leave an unavailable recording or candidate at the average evidence for that row.
    centered = values - values.mean(-1, keepdim=True)
    columns = template.new_zeros((len(template), len(queries), template.shape[-1]))
    columns.index_copy_(2, candidates, centered)
    result = torch.zeros_like(template)
    result.index_copy_(1, queries, columns)
    return result


class Experiment:
    def __init__(self, result, archive, models, inner):
        self.result = result
        self.reader = result.reader
        self.model = result.bank.model
        self.inner = inner
        self.mix = result.previous.previous.mix
        current = result.current
        self.legacy = Plan(**archive['picked'][archive['choice']]['plan'])
        self.center_shared = result.previous.fixed
        if current.weight:
            self.center_shared = (current.keep_old * self.center_shared +
                                  current.weight * result.gate * result.previous.new[current.mode])
        self.centers = [self.center_shared]
        for mode in NETWORKS:
            cfg = archive['picked'][mode] if self.legacy.mode == mode else archive['settings'][mode]
            plan = Plan(**cfg['plan'])
            result.update(mode, models[(mode, plan.epoch)])
            self.centers.append(current.keep_old * result.previous.fixed +
                                plan.weight * result.gate * result.tables[mode])
        self.main = (self.centers[1 + NETWORKS.index(self.legacy.mode)]
                     if self.legacy.mode in NETWORKS else self.center_shared)
        if self.legacy.mode == 'linear':
            self.main = (current.keep_old * result.previous.fixed +
                         self.legacy.weight * result.gate * result.tables['linear'])
        np.testing.assert_allclose(self.measure(self.main), result.estimate(self.legacy), rtol=0, atol=1e-6)
        self.support = {}
        self.shifts = {}

    def central(self, coeff):
        return self.main if coeff == 'legacy' else sum(x * a for x, a in zip(self.centers, coeff, strict=True))

    @torch.inference_mode()
    def contexts(self, windows):
        evaluation = self.result
        model, bank, reader = self.model, evaluation.bank, self.reader
        controls = bank.controls
        people, device = reader.people, model.device
        control_group = [window_vector(meg_latent(model, controls, p)) for p in people]
        inverse = bank.order.argsort()
        totals = {n: (torch.zeros_like(reader.base), torch.zeros_like(reader.base)) for n in windows}
        for offset in sorted({d for offsets in windows.values() for d in offsets}):
            support, rows = valid_support(model.fold, reader.rows, offset, people, self.inner)
            self.support[offset] = support
            good = np.flatnonzero(support)
            if len(good) < 16:
                raise ValueError(f'Only {len(good)} windows for {offset} seconds')
            q = torch.as_tensor(good, device=device)
            cols = inverse[q]
            correct_order = torch.arange(len(rows), device=device)
            shift = len(rows) // 2
            # Source order is chronological in the fixed bank.
            ticks = np.array([t for _, t in rows])
            if np.any(np.diff(ticks) < 0):
                raise ValueError('Expected chronological queries for the alignment control')
            distance = np.abs(ticks - np.roll(ticks, shift)).min() / RATE
            if distance < 12:
                raise ValueError('A displaced context can overlap the true context')
            self.shifts[offset] = float(distance)
            predicted = window_vector(audio_latent(model, rows))
            observed = torch.stack([window_vector(meg_latent(model, rows, p)) for p in people])
            backgrounds = torch.stack([v @ predicted.T for v in control_group])
            common = calibrate(observed @ predicted.T, backgrounds)
            direct = FusionForward.scores(model, rows, controls, people, correct_order)
            a, b = self.mix.linear, self.mix.cca
            specific = (a * calibrate(*direct['refit']) + b * calibrate(*direct['cca'])) / (a + b)
            evidence = .55 * common + .45 * specific
            actual = scatter(reader.base, evidence, q, cols)
            displaced = scatter(reader.base, evidence.roll(shift, dims=1), q, cols)
            for n, offsets in windows.items():
                if offset in offsets:
                    totals[n][0].add_(actual)
                    totals[n][1].add_(displaced)
        return totals

    def measure(self, evidence, mask=None):
        reader = self.reader
        scores = reader.base + reader.spread * evidence
        order = reader.ranks(scores)
        correct = (order == reader.data.true_form[..., None]).cpu().numpy()
        if mask is None:
            weights = reader.data.weights
        else:
            forms = reader.data.true_form[0].cpu().numpy() if reader.data.true_form.ndim == 2 else reader.data.true_form.cpu().numpy()
            labels = forms[mask]
            _, match, counts = np.unique(labels, return_inverse=True, return_counts=True)
            weights = np.zeros(len(mask))
            weights[mask] = 1. / (counts[match] * len(counts))
        return np.column_stack((correct[..., 0] @ weights, correct[..., :10].any(-1) @ weights))

    def add_context(self, central, extra, weight):
        return central + weight * self.result.gate * extra

    def measure_fragment(self, evidence):
        reader = self.reader
        scores = reader.base + reader.spread * evidence
        order = scores.topk(10, dim=-1).indices
        hit = (order == reader.data.truth[None, :, None]).cpu().numpy()
        first, ten = hit[..., 0], hit.any(-1)
        return np.column_stack((first @ reader.data.weights, ten @ reader.data.weights,
                                first.mean(1), ten.mean(1)))


def candidate(value, rates, baseline):
    return {'option': value, 'scores': rates.mean(0).tolist(),
            'validation': rates.tolist(), 'wins': int((rates[:, 0] > baseline[:, 0] + 1e-9).sum())}


def choose_strict(validation):
    rates = {c: np.stack([x.measure(x.central(c)).mean(0) for x in validation]) for c in STRICT_RULES}
    records = [candidate(c, r, rates['legacy']) for c, r in rates.items()]
    allowed = [records[0], *(r for r in records[1:] if r['wins'] >= 2)]
    return max(allowed, key=option_key), records


def choose_context(validation, centers, extra, baseline, length):
    trials = []
    for w in CONTEXT_WEIGHTS:
        values = np.stack([x.measure(x.add_context(c, e[length][0], w)).mean(0)
                           for x, c, e in zip(validation, centers, extra, strict=True)])
        trials.append(candidate(w, values, baseline))
    allowed = [trials[0], *(r for r in trials[1:] if r['wins'] >= 2)]
    return max(allowed, key=option_key), trials


def load_models(archive, root, teacher, device):
    models = {}
    records = [row for k in NETWORKS for row in (archive['settings'][k], archive['picked'].get(k)) if row]
    for cfg in records:
        plan = Plan(**cfg['plan'])
        key = plan.mode, plan.epoch
        if key in models:
            continue
        path = root / f'{plan.mode}_{plan.epoch:02}.pt'
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if sha(path) != cfg['checkpoint'] or checkpoint['protocol'] != archive['protocol']:
            raise ValueError(f'{path}: checkpoint signature differs')
        net = TemporalPredictor(teacher.audio.shape[-1], plan.mode).to(device)
        net.load_state_dict(checkpoint['model'])
        models[key] = net.eval()
    return models


def run(stories, windows=WINDOWS, out=OUT, frozen_dir=None):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials, tracks, _, annotations, phones = source_trials(inputs)
    meta = align_metadata(trials)
    words = {(s, t): w for p in trials.values() for s, t, w in p}
    scratch_source = read_json(ARCHITECTURE / 'summary.json')
    controls = read_json(MANIFEST)['late_audio']
    waves = {s: sha(SOURCE[s]) for s in inputs.audio}
    audio = {s: acoustic_features(SOURCE[s], np.arange(len(t)) / RATE) for s, t in inputs.audio.items()}
    out.mkdir(parents=True, exist_ok=True)
    with run_lock_path(out).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for held in stories:
            work = out / held
            work.mkdir(exist_ok=True)
            path = work / 'comparison.json'
            archive_path = ATTENTION / held / 'comparison.json'
            cache = read_json(REFINEMENT / held / 'cache.json')
            protocol = {'code': sha(Path(__file__)), 'previous': sha(archive_path), 'cache': cache['cache_sha256'],
                        'windows': {str(n): list(offsets) for n, offsets in windows.items()}}
            frozen = None
            if frozen_dir is not None:
                selected_path = frozen_dir / held / 'comparison.json'
                frozen = read_json(selected_path)
                protocol['frozen'] = sha(selected_path)
            if path.exists():
                if read_json(path)['protocol'] != protocol:
                    raise ValueError(f'{held}: conflicting experiment output')
                continue
            record = run_fold(held, inputs, trials, tracks, metadata=meta, words=words, annotations=annotations,
                              phones=phones, waves=waves, audio=audio, scratch_source=scratch_source,
                              controls=controls, cache=cache, archive_path=archive_path, device=device,
                              windows=windows, frozen=frozen)
            publish_json(path, {'protocol': protocol, **record})
            clear_device_cache()


def run_fold(held, inputs, trials, tracks, *, metadata, words, annotations, phones, waves,
             audio, scratch_source, controls, cache, archive_path, device, windows, frozen=None):
    archive = read_json(archive_path)
    source = cache['protocol']['source']['source']
    if (source['input'] != inputs.fingerprint or source['annotations'] != annotations
            or source['phone_files'] != phones or archive['protocol']['cache'] != cache['cache_sha256']):
        raise ValueError(f'{held}: fixed benchmark data changed')
    paths = {k: root / held / 'comparison.json' for k, root in
             (('shared', SHARED), ('frequency', MULTIBAND), ('fusion', FUSION), ('linear', REFIT), ('gate', MIX))}
    shared, freq, fusion, previous, gating = (read_json(p) for p in paths.values())
    if (previous['protocol']['audio'] != waves or archive['protocol']['prior'] != sha(paths['shared'])
            or any(shared['protocol']['settings'][k] != sha(p) for k, p in paths.items() if k != 'shared')):
        raise ValueError(f'{held}: original fitted model settings changed')
    files = {s: str(cache_path(p)) for s, p in cache['files'].items()}
    if any(sha(Path(p)) != cache['cache_sha256'][s] for s, p in files.items()):
        raise ValueError(f'{held}: archived bank changed')
    gate = gating['settings'][gating['choice']]['setting']['gate']
    mix = Mix(**fusion['settings']['fusion']['mix'])
    bands = BandRule(**freq['selection']['forced']['rule'])
    current = Rule(**shared['settings'][shared['choice']]['rule'])
    fold = ContentFold(inputs, held, trials, tracks)
    fold.device = device
    model = SharedResponse(fold, audio, previous['settings']['refit']['setting']['mode'])
    teacher = Teacher(model)
    nets = load_models(archive, archive_path.parent, teacher, device)
    scratch, mean, basis, params, _ = strong_scratch(held, fold, scratch_source['details'][held]['final_ensemble'])
    ref = Reference(inputs, held, trials, tracks, metadata, controls[held], device)

    def prepare(entries, split):
        holder = Observations(model, teacher)
        reader = Search(holder, ref, scratch, fold, mean, basis, params, entries, files[split],
                        held if split == 'test' else split)
        return Experiment(Evaluate(reader, holder, gate, mix, bands, current), archive, nets, split != 'test')

    if frozen is None:
        validation = [prepare([(s, t, words[s, t]) for s, t in fold.validation if s == name], name)
                      for name in fold.split_counts]
        strict, rules = choose_strict(validation)
        np.testing.assert_allclose(rules[0]['scores'], archive['picked'][archive['choice']]['scores'],
                                   rtol=0, atol=1e-6)
        print(f'{held}: central window picked on validation {strict}', flush=True)
        extra = [x.contexts(windows) for x in validation]
        centers = [x.central(strict['option']) for x in validation]
        base = np.asarray(strict['validation'])
        lengths = {length: choose_context(validation, centers, extra, base, length) for length in windows}
        del validation, extra, centers
        clear_device_cache()
    else:
        if (frozen['protocol']['previous'] != sha(archive_path)
                or frozen['protocol']['cache'] != cache['cache_sha256']
                or any(frozen['protocol']['windows'][str(n)] != list(d) for n, d in windows.items())):
            raise ValueError(f'{held}: context variants changed')
        strict, rules = frozen['selection']['3'], frozen['validation']['3']
        lengths = {n: (frozen['selection'][str(n)], frozen['validation'][str(n)]) for n in windows}
    test = prepare(fold.test, 'test')
    participants = [inputs.roster[p] for p in test.reader.people]
    previous = np.array([[archive['test']['selected'][p][m] for m in METRICS] for p in participants])
    proposed = test.central(strict['option'])
    results = {'legacy': test.measure(test.main), '3': test.measure(proposed)}
    fragments = {'legacy': test.measure_fragment(test.main), '3': test.measure_fragment(proposed)}
    np.testing.assert_allclose(previous, results['legacy'], rtol=0, atol=1e-6)
    supported, complete = {}, {}
    for length, (evidence, wrong) in test.contexts(windows).items():
        weight = lengths[length][0]['option']
        variant = test.add_context(proposed, evidence, weight)
        control = test.add_context(proposed, wrong, weight)
        if length == 3:
            results['3_repeat'] = test.measure(variant)
            continue
        results.update({str(length): test.measure(variant), f'{length}_shifted': test.measure(control)})
        fragments[str(length)] = test.measure_fragment(variant)
        mask = np.logical_and.reduce([test.support[d] for d in windows[length]])
        supported[str(length)] = int(mask.sum())
        complete[str(length)] = {k: test.measure(x, mask) for k, x in (
            ('3', proposed), (str(length), variant), ('shifted', control))}
    print(f'{held}: held-out top 1 / top 10 { {k:(100*a.mean(0)).round(3).tolist() for k,a in results.items()} }',
          flush=True)

    def pack(table, metrics=METRICS):
        return {k: {p: dict(zip(metrics, map(float, r), strict=True))
                    for p, r in zip(participants, a, strict=True)} for k, a in table.items()}

    if frozen is not None:
        for k, actual in results.items():
            expected = [[frozen['test'][k][p][m] for m in METRICS] for p in participants]
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)

    return {'windows': len(fold.test), 'words': len({w for _, _, w in fold.test}), 'supported': supported,
            'validation_stories': list(fold.split_counts),
            'selection': {'3': strict, **{'3_repeat' if k == 3 else str(k): v[0] for k, v in lengths.items()}},
            'validation': {'3': rules, **{'3_repeat' if k == 3 else str(k): v[1] for k, v in lengths.items()}},
            'offset_support': {k: int(v.sum()) for k, v in test.support.items()}, 'control_delays': test.shifts,
            'test': pack(results), 'complete': {k: pack(v) for k, v in complete.items()},
            'fragments': pack(fragments, (*METRICS, 'all_occurrences_top1', 'all_occurrences_top10'))}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held', nargs='+', choices=BIRCH_TRAIN, default=list(BIRCH_TRAIN))
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    run(args.held, out=args.output)
