"""Prosodic and local phonetic controls for the contextual MEG encoding analysis."""

import numpy as np

from linguistic_inputs import RATE, phonetic
from retest_lexical_mtrf import N_BANDS, acoustic_features


MANNER_GROUP = {
    'stop': 1, 'affricate': 1, 'fricative': 1, 'vowel': 2,
    'nasal': 3, 'lateral': 4, 'rhotic': 4, 'glide': 5,
}
GROUPS = 1 + max(MANNER_GROUP.values())
MAX_NEIGHBOUR_GAP = .08
FINE_RATE = 100


def pitch_controls(wav, grid):
    import parselmouth

    sound = parselmouth.Sound(str(wav)).convert_to_mono()
    pitch = sound.to_pitch_ac(time_step=1 / FINE_RATE, pitch_floor=65, pitch_ceiling=500)
    times = pitch.xs()
    f0 = pitch.selected_array['frequency']
    right = np.searchsorted(times, grid).clip(1, len(times) - 1)
    nearest = np.where(grid - times[right - 1] <= times[right] - grid, right - 1, right)
    voiced = (f0[nearest] > 0) & (grid >= times[0]) & (grid <= times[-1])
    contour = np.where(voiced, np.log2(np.maximum(f0[nearest], 1) / 150.), 0.)
    both_voiced = voiced & np.r_[False, voiced[:-1]]
    change = np.where(both_voiced, np.diff(contour, prepend=0.), 0.)
    return np.column_stack((voiced, contour, change)).astype(np.float32), parselmouth.__version__


def extra_controls(rows, wav, n):
    grid = np.arange(n) / RATE
    pitch, version = pitch_controls(wav, grid)
    fine_grid = np.arange((n - 1) * (FINE_RATE // RATE) + 1) / FINE_RATE
    spectral = acoustic_features(wav, fine_grid)[:, :N_BANDS]
    phones = [(float(p['phone_start']), float(p['phone_end']), MANNER_GROUP[phonetic(p['phone'])[1]])
              for word in rows for p in word['rows'] if p['is_spn'] != 'True']
    phones.sort()
    transitions = np.zeros((n, 2 * GROUPS ** 2), dtype=np.float32)
    edges = np.zeros((n, 2 * N_BANDS), dtype=np.float32)
    timing = np.zeros((n, 4), dtype=np.float32)
    for index, (start, end, group) in enumerate(phones):
        i = int(np.floor(start * RATE))
        if not 0 <= i < n:
            continue
        previous = phones[index - 1] if index > 0 else (0., 0., 0)
        following = phones[index + 1] if index + 1 < len(phones) else (grid[-1], grid[-1], 0)
        left_gap = max(0., start - previous[1])
        right_gap = max(0., following[0] - end)
        left = previous[2] if left_gap < MAX_NEIGHBOUR_GAP else 0
        right = following[2] if right_gap < MAX_NEIGHBOUR_GAP else 0
        transitions[i, left * GROUPS + group] += 1
        transitions[i, GROUPS ** 2 + group * GROUPS + right] += 1
        timing[i] += (left_gap, right_gap, left_gap >= .2, right_gap >= .2)
        # Two 30-ms spectral summaries anchored to the labelled phoneme onset.
        before = int(np.ceil(start * FINE_RATE))
        for j, (begin, stop) in enumerate(((before - 3, before), (before, before + 3))):
            first, last = max(0, begin), min(stop, len(spectral))
            if first < last:
                edges[i, j * N_BANDS:(j + 1) * N_BANDS] += spectral[first:last].mean(0)
    extra = np.column_stack((pitch, transitions, edges, timing))
    if not np.isfinite(extra).all() or not pitch[:, 0].any():
        raise ValueError(f'Invalid acoustic controls in {wav}')
    return extra, {
        'parselmouth_version': version, 'voiced_fraction': float(pitch[:, 0].mean()),
        'median_voiced_f0_hz': float(150. * np.exp2(np.median(pitch[pitch[:, 0] > 0, 1]))),
        'phone_events': int(transitions.sum() / 2), 'feature_streams': extra.shape[1],
    }
