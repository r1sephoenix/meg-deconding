"""Test phrase context beyond the statistical predictability of recent phonemes."""

from study_paths import WORKSPACE

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from brainmagick_mps import publish_json, read_json
from context_audio_controls import extra_controls
from context_matched_encoding import (
    BOOTSTRAP_DRAWS, SEED, block_summary, interval, matched_error_by_block, moments,
    slices, stats_for, story_design,
)
from context_matched_features import DIRECTORY, DONORS
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN, CACHE, OUT, RATE, SOURCE, STORIES, corpus
from phoneme_cohort_features import EVENT_DATA, pronunciation
from retest_lexical_mtrf import calculate_r2
from retest_phone_qc import sha
from retest_word_timing import fit, split_stats


HISTORY_LENGTHS = (1, 2, 4)
BACKOFF_WEIGHT = 5.
PAUSE_RESET = .2
UNKNOWN = '<unknown>'
MATCHES = tuple(f'matched_{i + 1}' for i in range(DONORS))


def sequence(rows):
    entries = []
    previous = ()
    end = -np.inf
    for word in rows:
        for row in word['rows']:
            start = float(row['phone_start'])
            if row['is_spn'] == 'True':
                previous = ()
                continue
            phone, = pronunciation([row['phone']])
            if start - end >= PAUSE_RESET:
                previous = ()
            entries.append((start, previous, phone))
            previous = (*previous, phone)[-max(HISTORY_LENGTHS):]
            end = float(row['phone_end'])
    return entries


def fit_phone_counts(entries):
    counts = defaultdict(Counter)
    for _, history, phone in entries:
        counts[()][phone] += 1
        for length in range(1, len(history) + 1):
            counts[history[-length:]][phone] += 1
    return counts


def phone_controls(entries, counts, n):
    alphabet = {symbol: i for i, symbol in enumerate(sorted(counts[()]) + [UNKNOWN])}
    baseline = np.full(len(alphabet), .5)
    for symbol, count in counts[()].items():
        baseline[alphabet[symbol]] += count
    baseline /= baseline.sum()
    cached = {(): baseline}
    signals = np.zeros((n, 2 * len(HISTORY_LENGTHS)), dtype=np.float32)
    log_loss = np.zeros(1 + len(HISTORY_LENGTHS))
    observations = 0
    for time, history, observed in entries:
        i = int(np.floor(time * RATE))
        if not 0 <= i < n:
            continue
        key = alphabet.get(observed, alphabet[UNKNOWN])
        log_loss[0] -= np.log2(baseline[key])
        for length in range(1, len(history) + 1):
            prefix = history[-length:]
            if prefix not in cached:
                tally = counts.get(prefix, {})
                posterior = BACKOFF_WEIGHT * cached[prefix[1:]]
                for symbol, count in tally.items():
                    posterior[alphabet[symbol]] += count
                cached[prefix] = posterior / posterior.sum()
        for j, length in enumerate(HISTORY_LENGTHS):
            posterior = cached[history[-length:]]
            surprise = -np.log2(posterior[key])
            entropy = -(posterior * np.log2(posterior)).sum()
            signals[i, 2 * j:2 * j + 2] += (surprise, entropy)
            log_loss[1 + j] += surprise
        observations += 1
    if observations == 0 or not np.isfinite(signals).all():
        raise ValueError('No finite phoneme-history predictors')
    return signals, {'onsets': observations, 'mean_surprisal_bits': (log_loss / observations).tolist()}


def benchmark(folds, names, draws):
    stats = {name: np.mean([folds[s]['scores'][name] for s in names], axis=0)
             for name in ('frequency', 'with_history', 'genuine', *MATCHES)}
    alternative = np.mean([stats[n] for n in MATCHES], axis=0)
    return {
        'genuine_vs_matched': interval(100 * (stats['genuine'] - alternative), draws),
        'history_vs_frequency': interval(100 * (stats['with_history'] - stats['frequency']), draws),
        'block_intervals95': {str(seconds): block_summary(folds, names, draws, SEED + seconds, seconds)
                              for seconds in (30, 60)},
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('mps', 'cpu'), default='mps')
    parser.add_argument('--causal-grid', type=Path, default=WORKSPACE / 'cache/MEG_article_causal_25hz')
    args = parser.parse_args()
    torch.set_num_threads(6)
    device = requested_device(args.device)
    rows, hashes = corpus()
    archive = read_json(EVENT_DATA)
    lm = read_json(OUT / 'surprisal.json')
    archived = read_json(OUT / 'phoneme_cohort_encoding.json')
    donor_file = DIRECTORY / 'strict_features.json'
    donors = read_json(donor_file)
    audit = read_json((WORKSPACE / 'retests') / 'phone_boundary_check_anchored.json')['stories']
    if (archive['sources'] != hashes or lm['phoneme_sources'] != hashes
            or sha(EVENT_DATA) != donors['source_events_sha256']
            or sha(EVENT_DATA) != archived['features_sha256']):
        raise ValueError('The phoneme annotations differ from the contextual analysis')
    people = archived['people']
    inventory = {p: i for i, p in enumerate(archived['phoneme_controls'])}
    sequences, templates, responses = {}, {}, {}
    for name in STORIES:
        if sha(SOURCE[name]) != audit[name]['source_audio_sha256']:
            raise ValueError(f'{name}: source waveform changed')
        header = read_json(args.causal_grid / f'{name}.json')
        y = np.load(CACHE / f'{name}.npy', mmap_mode='r', allow_pickle=False)
        if header['people'] != people or header['rate'] != RATE or y.shape != (
                header['length'], len(people) * len(header['channels'])):
            raise ValueError(f'{name}: mismatched MEG grid')
        matrix, cuts, counts, *_ = story_design(rows[name], archive['stories'][name]['events'],
                                                donors['stories'][name]['events'], lm['stories'][name],
                                                name, len(y), inventory)
        if counts != archived['included'][name]:
            raise ValueError(f'{name}: unexpected contextual phoneme coverage')
        extra, _ = extra_controls(rows[name], SOURCE[name], len(y))
        lexical = cuts[1]
        templates[name] = (np.column_stack((matrix[:, :lexical], extra)), matrix[:, lexical:])
        sequences[name], responses[name] = sequence(rows[name]), y
        print(f'{name}: {len(sequences[name])} annotated speech sounds', flush=True)

    folds = {}
    for held in STORIES:
        training = tuple(s for s in STORIES if s != held)
        moments_by_story = {}
        for name in STORIES:
            count_sources = tuple(s for s in training if s != name)
            counts = fit_phone_counts(row for s in count_sources for row in sequences[s])
            y = responses[name]
            local, language_quality = phone_controls(sequences[name], counts, len(y))
            common, contextual = templates[name]
            matrix = np.column_stack((common, local, contextual))
            moments_by_story[name] = moments(matrix, y, device)
            if name == held:
                test_matrix, phoneme_metrics = matrix, language_quality
        specs = slices(matrix.shape[1], (0, common.shape[1] + local.shape[1]))
        specs['with_history'] = specs['frequency']
        specs['frequency'] = slices(matrix.shape[1], (0, common.shape[1]))['frequency']
        names = ('frequency', 'with_history', 'genuine', *MATCHES)
        alpha = archived['folds'][held]['alpha']
        weights, scores = {}, {}
        for name in names:
            subset = stats_for(moments_by_story, specs[name], device)
            weights[name] = fit(split_stats(subset, training), alpha)
            scores[name] = calculate_r2(weights[name], subset[held], len(people)).tolist()
        contrast = {name: weights[name] for name in ('genuine', *MATCHES)}
        blocks = matched_error_by_block(test_matrix, responses[held], contrast, specs, len(people),
                                       moments_by_story[held][-1], device)
        expected = 100 * (np.asarray(scores['genuine']) - np.mean([scores[n] for n in MATCHES], axis=0))
        for result in blocks.values():
            estimate = np.sum(result['summed_gain'], axis=0) / sum(result['samples'])
            np.testing.assert_allclose(estimate, expected, atol=.000018, rtol=0.)
        folds[held] = {'training_recordings': training, 'alpha': alpha, 'phoneme_lm': phoneme_metrics,
                       'scores': scores, 'blocks': blocks}
        del moments_by_story, subset
        print(f'{held}: phone losses {phoneme_metrics["mean_surprisal_bits"]}, context gain {expected.mean():.7f} p.p.',
              flush=True)
    draws = np.random.default_rng(SEED).integers(0, len(people), (BOOTSTRAP_DRAWS, len(people)))
    groups = {'main': BIRCH_TRAIN, 'all': STORIES, **{s: (s,) for s in STORIES}}
    publish_json(DIRECTORY / 'phoneme_history.json', {
        'donor_sha256': sha(donor_file), 'event_sha256': sha(EVENT_DATA), 'listeners': len(people),
        'device': str(device), 'past_phonemes': HISTORY_LENGTHS, 'backoff_weight': BACKOFF_WEIGHT,
        'pause_reset_s': PAUSE_RESET, 'folds': folds,
        'summary': {name: benchmark(folds, group, draws) for name, group in groups.items()},
    })


if __name__ == '__main__':
    main()
