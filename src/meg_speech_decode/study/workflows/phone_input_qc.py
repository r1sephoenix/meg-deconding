"""Audit local alignment inputs and select review windows, without certifying boundaries."""

from study_paths import WORKSPACE

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import wave
import zipfile

ROOT = WORKSPACE
from meg_word_events import textgrid_words

STIMULUS = {'hedgehog': 'hedgehog_audio.wav', 'wombat': 'wombat_audio.wav',
            'birch': 'Звезда и береза.wav', '2mothers': 'Две матери.wav'}


def check_grid(phones, duration, sample_tolerance):
    if not phones or not all(math.isfinite(a) and math.isfinite(b) and 0 <= a < b
                             and b <= duration + sample_tolerance and p for a, b, p in phones):
        raise ValueError('Phone intervals are absent or outside the stimulus timeline')
    if any(a2 < b1 - sample_tolerance for (_, b1, _), (a2, _, _) in zip(phones, phones[1:])):
        raise ValueError('Phone intervals overlap or are out of order')


def read_hg(path, sr, events):
    groups = defaultdict(list)
    phones = []
    with path.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f, delimiter=';'):
            token = int(row['TOKEN'])
            if token < 0:
                continue
            start = int(row['BEGIN'])
            end = start + int(row['DURATION'])
            phone = (start / sr, end / sr, row['MAU'].strip())
            phones.append(phone)
            groups[str(token)].append((phone, row['ORT']))
    if set(groups) != {r['token_id'] for r in events}:
        raise ValueError('HG token IDs do not match the existing word-time registry')
    errors = []
    for r in events:
        g = groups[r['token_id']]
        if {w for _, w in g} != {r['word']}:
            raise ValueError('HG word label differs from the registry')
        errors.extend((abs(min(p[0] for p, _ in g) - float(r['audio_start_s'])),
                       abs(max(p[1] for p, _ in g) - float(r['audio_end_s']))))
    return sorted(phones), max(errors)


def mfa_word_deviation(text, events):
    words = textgrid_words(text, 'words')
    if len(words) != len(events):
        raise ValueError('Wrong number of MFA words for the registry')
    errors = []
    for (a, b, w), r in zip(words, events, strict=True):
        if w != r['word']:
            raise ValueError('MFA word label differs from the registry')
        errors.extend((abs(a - float(r['audio_start_s'])), abs(b - float(r['audio_end_s']))))
    return max(errors)


def review_windows(phones, duration):
    def window(t, reason):
        start, end = max(0, t - 4), min(duration, t + 4)
        return {'start_s': round(start, 4), 'end_s': round(end, 4), 'reason': reason}

    out = [window(phones[round(q * (len(phones)-1))][0], reason)
           for q, reason in ((0.02, 'early'), (0.50, 'middle'), (0.98, 'late'))]
    for a, b, _ in sorted(phones, key=lambda p: p[1] - p[0], reverse=True):
        t = (a + b) / 2
        if all(not w['start_s'] <= t <= w['end_s'] for w in out):
            out.append(window(t, 'long_phone'))
        if len(out) >= 7:
            break
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--hg', type=Path, required=True)
    p.add_argument('--grids', type=Path, default=WORKSPACE / 'cache/MEG_word_TextGrids')
    p.add_argument('--events', type=Path, default=WORKSPACE / 'cache/MEG_events_all_stories.csv')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()

    with args.events.open(encoding='utf-8-sig', newline='') as f:
        events = list(csv.DictReader(f))
    result = {'status': 'structural_checks_only_not_verified',
              'mtrf_eligible': False, 'stories': {}}
    with zipfile.ZipFile(args.archive) as archive:
        for story, wav in STIMULUS.items():
            with archive.open(wav) as member, wave.open(member) as audio:
                sr = audio.getframerate()
                duration = audio.getnframes() / sr
            rows = [r for r in events if r['story_id'] == story]
            if story == 'hedgehog':
                source = args.hg
                phones, max_word_error = read_hg(source, sr, rows)
                method = 'original HG MAU annotation (native phone labels)'
            else:
                source = args.grids / f'{story}.TextGrid'
                text = source.read_text(encoding='utf-8-sig')
                phones = textgrid_words(text, 'phones')
                max_word_error = mfa_word_deviation(text, rows)
                method = 'automatic MFA phones tier (native phone labels)'
            check_grid(phones, duration, 1 / sr + 1e-9)
            if max_word_error > 1 / sr:
                raise ValueError(f'{story}: word anchors do not match the current registry')
            durations = [(b-a)*1000 for a, b, _ in phones]
            result['stories'][story] = {
                'source': str(source), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'method': method, 'stimulus_member': wav, 'stimulus_duration_s': duration,
                'word_intervals': len(rows), 'labelled_phone_intervals': len(phones),
                'n_native_labels': len({label for _, _, label in phones}),
                'max_word_time_difference_ms': max_word_error * 1000,
                'median_phone_duration_ms': statistics.median(durations),
                'max_phone_duration_ms': max(durations),
                'review_windows': review_windows(phones, duration),
            }
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
