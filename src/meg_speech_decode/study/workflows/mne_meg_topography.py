"""Calculate physical sensor response maps and held-out lexical prediction maps."""

import numpy as np
import torch

from brainmagick_mps import read_json
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN, OUT, RATE, SOURCE, STORIES, corpus, signals
from mne_sensor_plot import head_info
from phoneme_cohort_encoding import design, gram_for_story, select
from phoneme_cohort_features import EVENT_DATA, FEATURES, SHIFTS
from retest_lexical_mtrf import LAGS
from retest_phone_qc import sha
from retest_word_timing import fit, split_stats


DATA = OUT / 'mne_meg_topography.npz'
RESPONSE_WINDOWS = ((80, 160), (160, 280), (280, 440))
MEASURES = ('context', 'without_phone_surprise', 'without_update', 'frequency_lexicon',
            *[f'shift_{j}' for j in SHIFTS])


def validate_geometry(people, channels):
    reference = head_info(people[0], STORIES[0], channels)
    loc = np.stack([channel['loc'] for channel in reference['chs']])
    transform = reference['dev_head_t']['trans']
    for p in people:
        for s in STORIES:
            info = head_info(p, s, channels)
            new_loc = np.stack([channel['loc'] for channel in info['chs']])
            if (not np.allclose(transform, info['dev_head_t']['trans'], rtol=0, atol=1e-7)
                    or not np.allclose(loc, new_loc, rtol=0, atol=1e-7, equal_nan=True)):
                raise ValueError(f'Different sensor/head geometry in {p}/{s}')
    return transform


def r2_by_sensor(weights, stats, people, channels):
    gram, cross, square, variance = stats
    error = square + ((gram @ weights - 2 * cross) * weights).sum(0)
    return (1 - error / variance).reshape(people, channels).cpu().numpy()


def auditory_reference(rows, y, channels):
    """Average word-onset responses after a pause on the same physical grid."""
    offsets = np.arange(-4, 4)
    pre = offsets < 0
    use = (1000*offsets/RATE >= 80) & (1000*offsets/RATE < 160)
    onsets = np.rint([w['start']*RATE for w in rows]).astype(int)
    gap = np.subtract([w['start'] for w in rows[1:]], [w['end'] for w in rows[:-1]])
    valid = (gap >= .20) & (onsets[1:] + offsets[0] >= 0) & (onsets[1:] + offsets[-1] < len(y))
    events = onsets[1:][valid]
    if not len(events):
        raise ValueError('No speech onsets after pauses')
    waveform = y[events[:, None]+offsets].mean(0)
    amplitude = waveform[use].mean(0) - waveform[pre].mean(0)
    return amplitude.reshape(-1, channels), len(events)


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    rows, hashes = corpus()
    y, people, channels = signals()
    predictors = read_json(EVENT_DATA)
    stored = read_json(OUT/'phoneme_cohort_encoding.json')
    lm = read_json(OUT/'surprisal.json')
    if predictors['sources'] != hashes or stored['features_sha256'] != sha(EVENT_DATA) or stored['people'] != people:
        raise ValueError('Cannot reproduce completed lexical encoding runs')
    transform = validate_geometry(people, channels)
    print(f'Identical device-to-head transformation and sensor geometry in {len(people)*len(STORIES)} FIF headers', flush=True)
    inventory = {name: i for i, name in enumerate(stored['phoneme_controls'])}
    device = requested_device('mps')
    stats, ref = {}, {}
    for story in STORIES:
        x, cuts, inside = design(rows[story], lm['stories'][story],
                                 predictors['stories'][story]['events'], story, len(y[story]), inventory)
        if inside != stored['included'][story]:
            raise ValueError(f'The encoding sample changed for {story}')
        stats[story] = gram_for_story(x, y[story], device)
        ref[story] = auditory_reference(rows[story], y[story], len(channels))
        print(f'{story}: {ref[story][1]} word onsets after pauses', flush=True)
    kernel = {}
    results = {s: {} for s in BIRCH_TRAIN}
    for condition in MEASURES:
        subset = select(stats, x.shape[1], cuts, condition, device)
        training = {s: subset[s][:2] for s in STORIES}
        for s in BIRCH_TRAIN:
            pooled = split_stats(training, [other for other in STORIES if other != s])
            weight = fit(pooled, stored['folds'][s]['alpha'])
            values = r2_by_sensor(weight, subset[s], len(people), len(channels))
            if not np.allclose(values.mean(axis=1), stored['folds'][s][condition], rtol=1e-4, atol=2e-7):
                raise ValueError(f'Unexpected R2 after reconstruction for {condition}/{s}')
            results[s][condition] = values
            if condition == 'context':
                lagged = weight[:-1].reshape(len(LAGS), cuts[1]+len(FEATURES), len(people), len(channels))
                named = lagged[:, -len(FEATURES):].cpu().numpy()
                delays = 1000*LAGS/RATE
                kernel[s] = np.stack([named[(delays >= low) & (delays < high)].mean(0)
                                      for low, high in RESPONSE_WINDOWS])
        print(f'{condition}: sensor-level scores reproduce the published means', flush=True)
    contrasts = []
    for s in BIRCH_TRAIN:
        scores = results[s]
        timed = np.mean([scores[f'shift_{j}'] for j in SHIFTS], axis=0)
        contrasts.append(np.stack([scores['context'] - other for other in
                                  (timed, scores['without_phone_surprise'], scores['without_update'])]))
    with DATA.with_suffix('.pending').open('wb') as f:
        np.savez_compressed(f, channels=channels, people=people, stories=BIRCH_TRAIN, transform=transform,
                            geometry_headers=len(people)*len(STORIES), response_windows_ms=RESPONSE_WINDOWS,
                            sensory=np.stack([ref[s][0] for s in BIRCH_TRAIN]),
                            auditory_event_counts=[ref[s][1] for s in BIRCH_TRAIN],
                            kernel=np.stack([kernel[s] for s in BIRCH_TRAIN]), deltas=np.stack(contrasts),
                            source_events_sha=stored['features_sha256'],
                            source_results_sha=sha(OUT/'phoneme_cohort_encoding.json'))
    DATA.with_suffix('.pending').replace(DATA)
    print('MEG encoding sensor response and generalization maps computed', flush=True)


if __name__ == '__main__':
    main()
