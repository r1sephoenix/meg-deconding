"""Test contextual phoneme predictors on held-out MEG stories using mTRF."""

from study_paths import WORKSPACE

import fcntl
from pathlib import Path

import numpy as np
import torch

from brainmagick_mps import publish_json, read_json, run_lock_path
from gpu_backend import requested_device
from linguistic_encoding import MARGIN, bundle
from linguistic_inputs import OUT, RATE, SOURCE, STORIES, corpus, signals
from phoneme_cohort_features import EVENT_DATA, FEATURES, SHIFTS
from retest_lexical_mtrf import ALPHAS, LAGS, calculate_r2, r2_for_condition
from retest_phone_qc import sha
from retest_word_timing import augment, fit, split_stats


CONDITIONS = ('acoustic', 'frequency_lexicon', 'context', 'without_update', 'without_phone_surprise',
              *[f'shift_{j}' for j in SHIFTS])
REGULARIZATION = (*ALPHAS, 30., 100., 300.)
REFERENCE_ALPHA = max(ALPHAS)
SENSITIVITY = ('acoustic', 'frequency_lexicon', 'context', *[f'shift_{j}' for j in SHIFTS])


def design(rows, lm, events, s, n, phone_inventory):
    x, env = bundle(rows, lm, SOURCE[s], n)
    nuisance = np.zeros((n, len(phone_inventory) + 11), dtype=np.float32)
    frequency = np.zeros((n, 7), dtype=np.float32)
    current_width = (1 + len(SHIFTS)) * len(FEATURES) if lm is not None else 0
    current = np.zeros((n, current_width), dtype=np.float32)
    used, distinct = 0, set()
    for wi, pi, variants, provided, original, levels in events:
        w = rows[wi]
        p = w['rows'][pi]
        begin, end = float(p['phone_start']), float(p['phone_end'])
        i = int(np.floor(begin * RATE))
        if i >= n:
            continue
        j = min(n, max(i+1, int(np.ceil(end * RATE))))
        nuisance[i, phone_inventory[p['phone']]] += 1
        nuisance[i, len(phone_inventory):] += (
            1, end-begin, pi, pi/len(w['rows']), w['end']-w['start'],
            begin-w['start'], w['end']-begin, env[i:j].mean(), w['frequency'],
            np.log2(variants), np.log2(provided),
        )
        frequency[i] += np.r_[original, levels[0]]
        # A common lexical baseline for the real and displaced phrase weights.
        if lm is not None:
            current[i] += (np.asarray(levels[1:]) - levels[0]).ravel()
        used += 1
        distinct.add(wi)
    matrix = np.column_stack((x, nuisance, frequency, current))
    if used == 0 or not np.isfinite(matrix).all():
        raise ValueError(f'Empty design or nonfinite values for {s}')
    return matrix, (x.shape[1] + nuisance.shape[1], matrix.shape[1] - current.shape[1]), {
        'phonemes': used, 'words': len(distinct), 'outside_meg': len(events)-used,
    }


def gram_for_story(features, y, device):
    keep = np.arange(MARGIN, len(y)+int(LAGS.min()))
    x = augment(torch.as_tensor(features[keep[:, None]-LAGS].reshape(len(keep), -1), device=device))
    response = torch.as_tensor(np.array(y[MARGIN:len(y)+int(LAGS.min())]), device=device)
    square = response.square().sum(0)
    variance = square - response.sum(0).square()/len(keep)
    if not torch.all(variance > 0).item():
        raise ValueError('A sensor recording has zero variance')
    return x.T @ x, x.T @ response, square, variance


def select(stats, n, cuts, condition, device):
    acoustic, lexicon = cuts
    names = {'acoustic': np.arange(acoustic), 'frequency_lexicon': np.arange(lexicon)}
    names['context'] = np.arange(lexicon + len(FEATURES))
    names['without_update'] = np.delete(names['context'], lexicon + FEATURES.index('entropy_drop'))
    names['without_phone_surprise'] = np.delete(names['context'], lexicon + FEATURES.index('phoneme_surprisal'))
    for j, shift in enumerate(SHIFTS, 1):
        names[f'shift_{shift}'] = np.r_[names['frequency_lexicon'],
                                      lexicon + j*len(FEATURES) + np.arange(len(FEATURES))]
    columns = np.flatnonzero(np.tile(np.isin(np.arange(n), names[condition]), len(LAGS)))
    index = torch.as_tensor(np.r_[columns, n*len(LAGS)], device=device)
    return {s: (gram[index][:, index], cross[index], square, variance)
            for s, (gram, cross, square, variance) in stats.items()}


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    corpus_rows, hashes = corpus()
    y, people, channel_labels = signals()
    features = read_json(EVENT_DATA)
    lm = read_json(OUT/'surprisal.json')
    if (features['sources'] != hashes or lm['phoneme_sources'] != hashes
            or features['direction'] != 'past_only' or lm['revision'] != features['model_revision']
            or tuple(features['shifts_words']) != SHIFTS or tuple(features['predictor_fields']) != FEATURES):
        raise ValueError('Context features disagree with the phoneme and context audit')
    audit = read_json((WORKSPACE / 'retests')/'phone_boundary_check_anchored.json')['stories']
    inventory = sorted({corpus_rows[s][wi]['rows'][pi]['phone'] for s in STORIES
                        for wi, pi, *_ in features['stories'][s]['events']})
    phone_inventory = dict(zip(inventory, range(len(inventory)), strict=True))
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        device = requested_device('mps')
        stats, included = {}, {}
        for s in STORIES:
            if sha(SOURCE[s]) != audit[s]['source_audio_sha256']:
                raise ValueError(f'Audited waveform changed for {s}')
            matrix, cuts, included[s] = design(corpus_rows[s], lm['stories'][s],
                                               features['stories'][s]['events'], s, len(y[s]), phone_inventory)
            stats[s] = gram_for_story(matrix, y[s], device)
            print(f'{s}: {included[s]["phonemes"]} phonemes, {included[s]["words"]} words '
                  f'and {matrix.shape[1]} feature streams', flush=True)
        n = matrix.shape[1]
        scores = {}
        # Freeze a common regularization strength chosen within each training split.
        base = select(stats, n, cuts, 'acoustic', device)
        r2_for_condition(base, len(people), scores.__setitem__, alphas=REGULARIZATION)
        result = {s: {'alpha': scores[s]['alpha'], 'acoustic': scores[s]['r2'],
                      'acoustic_validation_r2': scores[s]['validation_r2']} for s in STORIES}
        del base
        sensitivity = {s: {} for s in STORIES}
        for name in CONDITIONS:
            subset = select(stats, n, cuts, name, device)
            raw = {s: subset[s][:2] for s in STORIES}
            for s in STORIES:
                train = [other for other in STORIES if other != s]
                normalized = split_stats(raw, train)
                if name != 'acoustic':
                    weights = fit(normalized, result[s]['alpha'])
                    score = calculate_r2(weights, subset[s], len(people))
                    result[s][name] = score.tolist()
                    delta = np.mean(score - result[s]['acoustic']) * 100
                    print(f'{name}/{s}: {delta:+.6f} p.p. vs acoustic model', flush=True)
                if name in SENSITIVITY:
                    weights = fit(normalized, REFERENCE_ALPHA)
                    sensitivity[s][name] = calculate_r2(weights, subset[s], len(people)).tolist()
        publish_json(OUT/'phoneme_cohort_encoding.json', {
            'features_sha256': sha(EVENT_DATA), 'people': people, 'channels': len(channel_labels),
            'rate': RATE, 'lags_ms': (1000*LAGS/RATE).tolist(), 'included': included,
            'phoneme_controls': inventory, 'device': str(device), 'alphas': REGULARIZATION, 'folds': result,
            'sensitivity': {'alpha': REFERENCE_ALPHA, 'folds': sensitivity},
        })


if __name__ == '__main__':
    main()
