"""Held-out MEG tests for matched context and the timings of two phoneme predictors."""
from study_paths import WORKSPACE

import argparse
from pathlib import Path

import numpy as np
import torch

from brainmagick_mps import publish_json, read_json
from context_audio_controls import extra_controls
from context_matched_features import DIRECTORY, DONORS, FEATURES as MATCHED
from gpu_backend import requested_device
from linguistic_encoding import MARGIN
from linguistic_inputs import BIRCH_TRAIN, CACHE, OUT, RATE, SOURCE, STORIES, corpus
from phoneme_cohort_encoding import design
from phoneme_cohort_features import EVENT_DATA, FEATURES, SHIFTS
from retest_lexical_mtrf import LAGS, calculate_r2
from retest_phone_qc import sha
from retest_word_timing import fit, split_stats

BOOTSTRAP_DRAWS = 20_000
SEED = 6031203
WINDOWS = {'early': (80, 160), 'late': (200, 360)}
OPPOSITE_BITS = .5
OUTPUT = DIRECTORY / 'encoding.json'


def samples(row, position):
    return int(np.floor(float(row['rows'][position]['phone_start']) * RATE))


def story_design(rows, archive, matched, lm, story, n, inventory, interior=False):
    matrix, cuts, counts = design(rows, lm, archive, story, n, inventory)
    n_held = len(FEATURES) * DONORS
    controls = np.zeros((n, n_held), dtype=np.float32)
    fixed_context = np.zeros((n, len(FEATURES)), dtype=np.float32)
    opposite, any_events, mismatches = [], [], []
    selected_words = set()
    for original, other in zip(archive, matched, strict=True):
        word, position, *_, levels = original
        if [word, position] != other[:2]:
            raise ValueError('Matched context refers to a different event')
        i = samples(rows[word], position)
        if i >= n:
            continue
        baseline, genuine, *_ = np.asarray(levels)
        if interior and (position < 2 or position == len(rows[word]['rows']) - 1):
            contribution = (np.asarray(levels[1:]) - baseline).ravel()
            matrix[i, cuts[1]:] -= contribution
            fixed_context[i] += genuine - baseline
            continue
        controls[i] += (np.asarray(other[2]) - baseline).ravel()
        any_events.append(i)
        selected_words.add(word)
        s, h = (genuine - baseline)[1:]
        if s * h < 0. and min(abs(s), abs(h)) >= OPPOSITE_BITS:
            opposite.append(i)
        phone = rows[word]['rows'][position]['phone']
        if other[3] != phone and other[4] >= .5 and other[4] - other[5] >= .2:
            mismatches.append([other[3], phone])
    if interior:
        acoustic, lexical = cuts
        matrix = np.column_stack((matrix[:, :lexical], fixed_context, matrix[:, lexical:]))
        cuts = acoustic, lexical + len(FEATURES)
    selection = {'phonemes': len(any_events), 'words': len(selected_words)}
    return np.column_stack((matrix, controls)), cuts, counts, (any_events, opposite), mismatches, selection


def slices(nfeatures, cuts):
    acoustic, lexical = cuts
    common = np.arange(lexical)
    real = np.arange(lexical, lexical + len(FEATURES))
    cases = {'acoustic': np.arange(acoustic), 'frequency': common,
             'genuine': np.r_[common, real], 'without_surprise': np.r_[common, real[[0, 2]]],
             'without_update': np.r_[common, real[[0, 1]]]}
    for j, name in enumerate([f'shift_{k}' for k in SHIFTS] + [f'matched_{k+1}' for k in range(DONORS)], 1):
        cases[name] = np.r_[common, real + j * len(FEATURES)]
    return {name: np.r_[np.flatnonzero(np.tile(np.isin(np.arange(nfeatures), columns), len(LAGS))),
                        len(LAGS) * nfeatures] for name, columns in cases.items()}


def moments(matrix, y, device):
    stop = len(y) + int(LAGS.min())
    indices = np.arange(MARGIN, stop)
    x = matrix[indices[:, None] - LAGS].reshape(len(indices), -1)
    x = torch.as_tensor(np.column_stack((x, np.ones(len(x), dtype=np.float32))), device=device)
    yy = torch.as_tensor(np.array(y[MARGIN:stop]), device=device)
    var = yy.square().sum(0) - yy.sum(0).square() / len(yy)
    return x.T @ x, x.T @ yy, yy.square().sum(0), var


def stats_for(stories, columns, device):
    col = torch.as_tensor(columns, device=device)
    return {s: (g[col][:, col], c[col], ss, v) for s, (g, c, ss, v) in stories.items()}


def time_weights(events, n):
    names, weights = [], []
    begin, end = MARGIN, n + int(LAGS.min())
    first = min(lo for lo, _ in WINDOWS.values()) * RATE / 1000
    last = max(hi for _, hi in WINDOWS.values()) * RATE / 1000
    for group, indices in zip(('all', 'opposite'), events, strict=True):
        indices = np.asarray(indices)
        complete = indices[(indices + round(first) >= begin) & (indices + round(last) < end)]
        if len(complete) == 0:
            raise ValueError(f'Empty response window for {group} events')
        for window, (lo, hi) in WINDOWS.items():
            offsets = np.arange(round(lo * RATE / 1000), round(hi * RATE / 1000) + 1)
            ix = np.ravel(complete[:, None] + offsets - begin)
            weights.append(np.bincount(ix, minlength=end - begin) / len(ix))
            names.append(f'{group}_{window}')
    return names, np.column_stack(weights).astype(np.float32)


def temporal_gains(matrix, y, events, coefficients, spec, people, variance, device):
    names, weights = time_weights(events, len(y))
    used = np.flatnonzero(weights.any(1))
    rows = used + MARGIN
    x = matrix[rows[:, None] - LAGS].reshape(len(rows), -1)
    x = torch.as_tensor(np.column_stack((x, np.ones(len(x), dtype=np.float32))), device=device)
    normalized = variance / (len(y) + int(LAGS.min()) - MARGIN)
    normalized = normalized.clamp_min(1e-12)
    accumulation = {}
    for name, coef in coefficients.items():
        errors = np.empty((len(rows), len(people)), dtype=np.float32)
        col = torch.as_tensor(spec[name], device=device)
        for a in range(0, len(rows), 512):
            stop = min(a + 512, len(rows))
            observed = torch.as_tensor(np.array(y[rows[a:stop]]), device=device)
            diff = observed - x[a:stop, col] @ coef
            errors[a:stop] = ((diff.square() / normalized).reshape(len(diff), len(people), -1)
                              .mean(2).cpu().numpy())
        accumulation[name] = weights[used].T.astype(np.float64) @ errors
    diff = 100 * np.stack((accumulation['without_surprise'] - accumulation['genuine'],
                            accumulation['without_update'] - accumulation['genuine']))
    result = dict(zip(names, diff.transpose(1, 0, 2).tolist(), strict=True))
    result['opposite_change'] = ((diff[0, 2] - diff[1, 2]) -
                                 (diff[0, 3] - diff[1, 3])).tolist()
    return result


def interval(values, draws):
    data = np.asarray(values, dtype=float)
    values = data[draws].mean(axis=1)
    return {'mean': float(data.mean()), 'interval95': np.quantile(values, [.025, .975]).tolist()}


def summarize(folds, draws, group):
    average = lambda fn: np.mean([fn(folds[s]) for s in group], axis=0)
    global_pairs = {
        'genuine_vs_matched': ('genuine', 'matched_mean'),
        'genuine_vs_frequency': ('genuine', 'frequency'),
        'genuine_vs_shifted': ('genuine', 'shifted_mean'),
        'matched_vs_frequency': ('matched_mean', 'frequency'),
        'unique_surprise': ('genuine', 'without_surprise'),
        'unique_update': ('genuine', 'without_update'),
    }
    stats = {name: interval(100 * average(lambda r: np.array(r['scores'][left]) - r['scores'][right]), draws)
             for name, (left, right) in global_pairs.items()}
    for name in ('all_early', 'all_late', 'opposite_early', 'opposite_late'):
        effects = average(lambda r: r['time_gains'][name])
        stats[name] = {v: interval(row, draws) for v, row in zip(('surprise', 'update'), effects, strict=True)}
        stats[name]['surprise_minus_update'] = interval(effects[0] - effects[1], draws)
    stats['opposite_change'] = interval(average(lambda r: r['time_gains']['opposite_change']), draws)
    return stats


def matched_error_by_block(matrix, y, coefficients, spec, people, variance, device):
    stop = len(y) + int(LAGS.min())
    indices = np.arange(MARGIN, stop)
    normalized = (variance / len(indices)).clamp_min(1e-12)
    curves = np.empty((len(indices), people), dtype=np.float32)
    cols = {name: torch.as_tensor(spec[name], device=device) for name in coefficients}
    for begin in range(0, len(indices), 512):
        selection = slice(begin, begin + 512)
        ticks = indices[selection]
        x = matrix[ticks[:, None] - LAGS].reshape(len(ticks), -1)
        x = torch.as_tensor(np.column_stack((x, np.ones(len(x), dtype=np.float32))), device=device)
        observed = torch.as_tensor(np.array(y[ticks]), device=device)
        errors = {}
        for name, coef in coefficients.items():
            errors[name] = (observed - x[:, cols[name]] @ coef).square()
        diff = (sum(errors[f'matched_{j + 1}'] for j in range(DONORS)) / DONORS - errors['genuine'])
        curves[selection] = (100 * (diff / normalized).reshape(len(x), people, -1).mean(2)).cpu().numpy()
    output = {}
    for seconds in (30, 60):
        boundaries = np.arange(0, len(indices), seconds * RATE)
        lengths = np.diff(np.r_[boundaries, len(indices)])
        values = np.add.reduceat(curves.astype(np.float64), boundaries, axis=0)
        output[str(seconds)] = {'samples': lengths.tolist(), 'summed_gain': values.tolist()}
    return output


def block_summary(folds, group, draws, seed, seconds):
    rng = np.random.default_rng(seed)
    boot = np.zeros(len(draws))
    for s in group:
        blocks = folds[s]['blocks'][str(seconds)]
        values = np.asarray(blocks['summed_gain'])
        lengths = np.asarray(blocks['samples'])
        sampled = rng.integers(0, len(lengths), size=(len(draws), len(lengths)))
        same_subjects = values[sampled].sum(1) / lengths[sampled].sum(1, keepdims=True)
        boot += np.take_along_axis(same_subjects, draws, axis=1).mean(1) / len(group)
    return np.quantile(boot, [.025, .975]).tolist()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('mps', 'cpu'), default='mps')
    parser.add_argument('--causal-grid', type=Path, default=WORKSPACE / 'cache/MEG_article_causal_25hz')
    parser.add_argument('--strict', action='store_true', help='Use disjoint language-model windows.')
    parser.add_argument('--blocks', action='store_true', help='Estimate uncertainty by resampling time blocks.')
    parser.add_argument('--interior', action='store_true',
                        help='Test third and later nonfinal phonemes, holding other genuine context fixed.')
    parser.add_argument('--rich-acoustics', action='store_true',
                        help='Add pitch, phoneme transitions and onset-centred spectral controls.')
    args = parser.parse_args()
    torch.set_num_threads(6)
    device = requested_device(args.device)
    rows, hashes = corpus()
    previous = read_json(OUT / 'phoneme_cohort_encoding.json')
    lm = read_json(OUT / 'surprisal.json')
    archive = read_json(EVENT_DATA)
    feature_path = DIRECTORY / 'strict_features.json' if args.strict else MATCHED
    output_path = DIRECTORY / 'strict_encoding.json' if args.strict else OUTPUT
    if args.interior:
        output_path = output_path.with_stem(output_path.stem + '_interior')
    if args.rich_acoustics:
        output_path = output_path.with_stem(output_path.stem + '_rich_acoustics')
    matched = read_json(feature_path)
    if (archive['sources'] != hashes or lm['phoneme_sources'] != hashes
            or sha(EVENT_DATA) != matched['source_events_sha256']
            or sha(EVENT_DATA) != previous['features_sha256']):
        raise ValueError('The analysis inputs disagree with the archived event data')
    inventory = {p: j for j, p in enumerate(previous['phoneme_controls'])}
    auditory_audit = read_json((WORKSPACE / 'retests') / 'phone_boundary_check_anchored.json')['stories']
    people = previous['people']
    matrices, data, stats, folds, events = {}, {}, {}, {}, {}
    for story in STORIES:
        if sha(SOURCE[story]) != auditory_audit[story]['source_audio_sha256']:
            raise ValueError('The source audio differs from the archived waveform')
        # The companion causal grid has the same listeners, sensors and sample count.
        header = read_json(args.causal_grid / f'{story}.json')
        y = np.load(CACHE / f'{story}.npy', mmap_mode='r', allow_pickle=False)
        if (header['people'] != people or header['rate'] != RATE
                or y.shape != (header['length'], len(people) * len(header['channels']))):
            raise ValueError(f'{story}: mismatched archived MEG grid')
        matrix, cuts, counts, events[story], mismatches, selected = story_design(
            rows[story], archive['stories'][story]['events'], matched['stories'][story]['events'],
            lm['stories'][story], story, len(y), inventory, args.interior)
        if counts != previous['included'][story]:
            raise ValueError(f'{story}: different event coverage from the archived analysis')
        acoustic_metadata = {}
        if args.rich_acoustics:
            extra, acoustic_metadata = extra_controls(rows[story], SOURCE[story], len(y))
            matrix = np.column_stack((matrix[:, :cuts[0]], extra, matrix[:, cuts[0]:]))
            cuts = (cuts[0] + extra.shape[1], cuts[1] + extra.shape[1])
        matrices[story], data[story] = matrix, y
        stats[story] = moments(matrix, y, device)
        folds[story] = {'alpha': previous['folds'][story]['alpha'], 'counts': counts, 'selected': selected,
                        'extra_acoustics': acoustic_metadata,
                        'opposite_events': len(events[story][1]), 'mismatches': len(mismatches),
                        'expected_as_phone': {}, 'heard_as_phone': {}, 'scores': {}}
        for expected, heard in mismatches:
            for field, key in (('expected_as_phone', expected), ('heard_as_phone', heard)):
                out = folds[story][field]
                out[key] = out.get(key, 0) + 1
        print(f'{story}: {selected["phonemes"]} selected phonemes and {selected["words"]} words, '
              f'{len(events[story][1])} opposing effects', flush=True)
    spec = slices(matrix.shape[1], cuts)
    coefficients = {story: {} for story in STORIES}
    for name, columns in spec.items():
        selected = stats_for(stats, columns, device)
        for held in STORIES:
            train = [s for s in STORIES if s != held]
            model = fit(split_stats(selected, train), folds[held]['alpha'])
            folds[held]['scores'][name] = calculate_r2(model, selected[held], len(people)).tolist()
            if (name in ('genuine', 'without_surprise', 'without_update')
                    or args.blocks and name.startswith('matched_')):
                coefficients[held][name] = model
        print(f'Finished {name}', flush=True)
    for held, record in folds.items():
        scores = record['scores']
        scores['matched_mean'] = np.mean([scores[f'matched_{j+1}'] for j in range(DONORS)], axis=0).tolist()
        scores['shifted_mean'] = np.mean([scores[f'shift_{j}'] for j in SHIFTS], axis=0).tolist()
        record['time_gains'] = temporal_gains(matrices[held], data[held], events[held],
                                              {k: coefficients[held][k] for k in ('genuine', 'without_surprise', 'without_update')},
                                              spec, people, stats[held][-1], device)
        if args.blocks:
            contrast_coefficients = {k: v for k, v in coefficients[held].items()
                                     if k == 'genuine' or k.startswith('matched_')}
            record['blocks'] = matched_error_by_block(matrices[held], data[held], contrast_coefficients,
                                                       spec, len(people), stats[held][-1], device)
            for block in record['blocks'].values():
                reconstructed = np.sum(block['summed_gain'], axis=0) / sum(block['samples'])
                expected = 100 * (np.asarray(scores['genuine']) - scores['matched_mean'])
                np.testing.assert_allclose(reconstructed, expected, atol=.000018, rtol=0.)
            print(f'{held}: evaluated contiguous blocks', flush=True)
    draws = np.random.default_rng(SEED).integers(0, len(people), (BOOTSTRAP_DRAWS, len(people)))
    summary = {s: summarize(folds, draws, [s]) for s in STORIES}
    summary['main'] = summarize(folds, draws, BIRCH_TRAIN)
    summary['all'] = summarize(folds, draws, STORIES)
    canonical_channels = read_json(args.causal_grid / f'{STORIES[0]}.json')['channels']
    if any(read_json(args.causal_grid / f'{s}.json')['channels'] != canonical_channels for s in STORIES):
        raise ValueError('Sensors differ between recordings')
    lags_ms = 1000 * LAGS / RATE
    maps = []
    for s in BIRCH_TRAIN:
        w = coefficients[s]['genuine'][:-1].cpu().numpy()
        streams = w.reshape(len(LAGS), -1, len(people), len(canonical_channels))
        predictors = streams[:, -2:].mean(2)
        maps.append([predictors[(lags_ms >= lo) & (lags_ms <= hi)].mean(0)
                     for lo, hi in WINDOWS.values()])
    if not args.strict and not args.interior and not args.rich_acoustics:
        np.savez_compressed(DIRECTORY / 'kernel_maps.npz', maps=np.mean(maps, axis=0),
                            channels=canonical_channels, windows_ms=list(WINDOWS.values()),
                            predictors=['phoneme_surprisal', 'entropy_drop'])
    if args.blocks:
        for label, group in (('main', BIRCH_TRAIN), ('all', STORIES)):
            summary[label]['block_intervals95'] = {str(seconds): block_summary(folds, group, draws, SEED + seconds, seconds)
                                                  for seconds in (30, 60)}
    publish_json(output_path, {'matched_sha256': sha(feature_path), 'subjects': len(people), 'device': str(device),
                          'interior_only_manipulation': args.interior,
                          'rich_acoustic_controls': args.rich_acoustics,
                          'bootstrap_draws': BOOTSTRAP_DRAWS, 'windows_ms': WINDOWS, 'opposite_bits': OPPOSITE_BITS,
                          'folds': folds, 'summary': summary})


if __name__ == '__main__':
    main()
