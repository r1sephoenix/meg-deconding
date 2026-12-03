"""Align story audio to the analog loopback recorded in the MEG FIF."""

import argparse
import io
import json
import zipfile
from pathlib import Path

import mne
import numpy as np
from scipy import signal
from scipy.io import wavfile


WAVS = {'hedgehog': 'hedgehog_audio.wav', 'wombat': 'wombat_audio.wav',
        'birch': 'Звезда и береза.wav', '2mothers': 'Две матери.wav'}


def envelope(wave, rate, hz=100):
    if rate % hz:
        raise ValueError(f'{rate=} must be a multiple of {hz=}')
    frame = rate // hz
    x = np.asarray(wave[:len(wave) // frame * frame], dtype=np.float64)
    return np.mean(x.reshape(-1, frame)**2, axis=1)**0.25


def correlation(template, data):
    n = len(template)
    x = template - np.mean(template)
    c = np.r_[0., np.cumsum(data)]
    sum_y = c[n:] - c[:-n]
    c2 = np.r_[0., np.cumsum(data**2)]
    variance = np.maximum(c2[n:] - c2[:-n] - sum_y**2 / n, 0.)
    denom = np.linalg.norm(x) * np.sqrt(variance)
    return np.divide(signal.correlate(data, x, mode='valid', method='fft'), denom,
                     out=np.zeros(len(data) - n + 1), where=denom > 1e-20)


def audio_envelope(archive, story):
    with zipfile.ZipFile(archive) as z:
        rate, data = wavfile.read(io.BytesIO(z.read(WAVS[story])))
    return envelope(data if data.ndim == 1 else data[:, 0], rate)


def align(raw, audio, audio_channel='MISC008', trigger_channel='STI001'):
    rate = int(raw.info['sfreq'])
    if rate != raw.info['sfreq']:
        raise ValueError('Noninteger MEG sample rate')
    events = mne.find_events(raw, stim_channel=trigger_channel, shortest_event=1, verbose='ERROR')
    if len(events) != 1:
        raise ValueError(f'Expected one start trigger; got {len(events)} in {raw.filenames}')
    trigger = (int(events[0, 0]) - raw.first_samp) / rate
    y = envelope(raw.get_data(picks=[audio_channel])[0], rate)
    x = audio
    # Compare local 20 s segments across the entire stimulus to detect drift and cutoffs.
    starts = np.linspace(100, len(x) - 2100, 9).round().astype(int)
    anchors = []
    for a in starts:
        lo = max(0, round(trigger * 100) + a - 100)
        hi = min(len(y), round(trigger * 100) + a + 100 + 2000)
        if hi - lo < 2000:
            continue
        scores = correlation(x[a:a+2000], y[lo:hi])
        best = int(np.argmax(scores))
        anchors.append({'audio_s': a / 100, 'meg_s': (lo + best) / 100, 'r': float(scores[best])})
    kept = [a for a in anchors if a['r'] >= .50]
    if len(kept) < 7 or np.ptp([a['audio_s'] for a in kept]) < .55 * len(x) / 100:
        raise ValueError(f'Insufficient strong audio anchors: {anchors}')
    u, v = np.array([(a['audio_s'], a['meg_s']) for a in kept]).T
    scale, offset = np.polyfit(u, v, 1)
    residual = np.max(np.abs(v - (scale * u + offset)))
    if residual > .04 or abs(scale - 1) > .002 or abs(offset-trigger) > .5:
        raise ValueError(f'Inconsistent alignment: {offset=}, {scale=}, {residual=}, {trigger=}')
    return {'audio_channel': audio_channel, 'trigger_channel': trigger_channel,
            'trigger_code': int(events[0, 2]), 'trigger_s': trigger, 'offset_s': float(offset),
            'scale': float(scale), 'max_anchor_error_ms': float(residual * 1000), 'anchors': anchors}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fif', type=Path, required=True)
    p.add_argument('--audio-zip', type=Path, required=True)
    p.add_argument('--story', choices=WAVS, required=True)
    p.add_argument('--audio-channel', default='MISC008')
    p.add_argument('--trigger-channel', default='STI001')
    a = p.parse_args()
    raw = mne.io.read_raw_fif(a.fif, verbose='ERROR')
    result = align(raw, audio_envelope(a.audio_zip, a.story), a.audio_channel, a.trigger_channel)
    print(json.dumps({'story': a.story, 'file': a.fif.name, **result}, indent=2))


if __name__ == '__main__':
    main()
