"""Compare original phone boundaries with an independent Russian acoustic model."""

from study_paths import WORKSPACE, ANNOTATIONS

import argparse
import csv
from difflib import SequenceMatcher
import hashlib
from pathlib import Path
import re
import sqlite3
import unicodedata
import wave

import numpy as np
from scipy.optimize import linear_sum_assignment

from brainmagick_mps import EVENTS, ROOT, WAVS, publish_json, read_json
from meg_word_events import textgrid_words
from phone_input_qc import check_grid, read_hg
from retest_retrieval import OUT


SOURCE = {
    s: WORKSPACE / 'inputs/audio' / f'{s}.wav' for s in WAVS
}
SOURCE['hedgehog'] = WORKSPACE / 'inputs/audio/hedgehog.wav'
ALTERNATE = {
    s: WORKSPACE / 'inputs/textgrids' / f'{s}.TextGrid' for s in WAVS
}
ALTERNATE['hedgehog'] = WORKSPACE / 'inputs/textgrids/hedgehog.TextGrid'
REFERENCE = ROOT / 'phone_input_qc.json'
ANCHORED_MANIFEST = WORKSPACE / 'cache/meg-cv-anchored-chunks.json'
ANCHORED_DB = WORKSPACE / 'cache/meg-cv-anchored-corpus.db'
ANCHORED_INTERVALS = OUT / 'phone_cv_intervals.json'
THRESHOLD = 0.040
MAU = {'1': 'ɨ', 'S': 'ʂ', 'S_j': 'ɕ', 'Z': 'ʐ', 'tS_j': 'tɕ'}
IPA = {'ɡ': 'g', 'c': 'k', 'ɟ': 'g', 'ɲ': 'n', 'ɫ': 'l', 'ʎ': 'l',
       'ç': 'x', 'ɛ': 'e', 'ɪ': 'i', 'æ': 'a', 'ʊ': 'u', 'ʉ': 'u', 'ɐ': 'ə'}
MANNERS = {
    'vowel': 'a e i o u ɨ ə ɵ',
    'stop': 'b p d t g k',
    'affricate': 'ts tɕ dʒ',
    'fricative': 's z ʂ ʐ ɕ ʒ v f x h',
    'nasal': 'm n',
    'lateral': 'l',
    'rhotic': 'r',
    'glide': 'j',
}


def phone(label):
    soft = '_j' in label or 'ʲ' in label or label in {'c', 'ɟ', 'ɲ', 'ʎ', 'ç', 'ɕ', 'ɕː', 'tɕ', 'tɕː'}
    native = MAU.get(label, label).replace('_j', '').replace('ʲ', '').replace('ː', '')
    native = ''.join(c for c in unicodedata.normalize('NFD', native) if not unicodedata.combining(c))
    base = IPA.get(native, native)
    for manner, members in MANNERS.items():
        if base in members.split():
            return base, manner, soft
    raise ValueError(f'No explicit phonetic mapping for {label!r}')


def clean(word):
    return re.sub(r'[^а-яa-z0-9]', '', word.casefold().replace('ё', 'е'))


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def original_phones(story, event_rows, metadata):
    wav = SOURCE[story]
    with wave.open(str(wav), 'rb') as media:
        sr, duration = media.getframerate(), media.getnframes() / media.getframerate()
    ref = ANNOTATIONS
    if sha(ref) != metadata['source_sha256'] or abs(duration - metadata['stimulus_duration_s']) > 1 / sr:
        raise ValueError(f'Input no longer matches the original audio/timing audit: {story}')
    if story == 'hedgehog':
        original = read_hg(ref, sr, event_rows)[0]
    else:
        original = textgrid_words(ref.read_text(encoding='utf-8-sig'), 'phones')
    check_grid(original, duration, 1 / sr + 1e-9)
    for _, _, label in original:
        phone(label)
    refs = [(float(row['audio_start_s']), float(row['audio_end_s']), row['word']) for row in event_rows]
    return original, refs


def alternate_grid(path, offset=0., bounds=None):
    text = path.read_text(encoding='utf-8-sig')
    phones = []
    for a, b, label in textgrid_words(text, 'phones'):
        if label in {'spn', 'sil', 'silence', '<unk>'}:
            continue
        start, end = a + offset, b + offset
        if bounds:
            start, end = max(start, bounds[0]), min(end, bounds[1])
        if end > start:
            phone(label)
            phones.append((start, end, label))
    words = [(a + offset, b + offset, label) for a, b, label in textgrid_words(text, 'words')]
    return phones, words


def extract_intervals():
    # The TextGrid exporter can abort a worker on one clipped boundary. The
    # underlying alignment database retains the intervals from all workers.
    output = {}
    with sqlite3.connect(f'file:{ANCHORED_DB}?mode=ro', uri=True) as db:
        for tier, kind in (('phones', 'phone'), ('words', 'word')):
            where = "label.phone_type = 'non_silence'" if kind == 'phone' else "label.word_type = 'speech'"
            for name, a, b, label in db.execute(f'''
                SELECT f.name, i.begin, i.end, label.{kind}
                FROM {kind}_interval i
                JOIN {kind} label ON label.id = i.{kind}_id
                JOIN utterance u ON u.id = i.utterance_id
                JOIN file f ON f.id = u.file_id
                WHERE {where} AND i.end > i.begin
                ORDER BY f.name, i.begin
            '''):
                clip = output.setdefault(name, {'phones': [], 'words': []})
                clip[tier].append([a, b, label])
    publish_json(ANCHORED_INTERVALS, output)
    return output


def anchored_grids(story, refs, manifest, intervals):
    for chunk in manifest[story]:
        span = refs[chunk['start_index']:chunk['end_index']]
        clip = intervals.get(chunk['name'])
        if not clip or not clip['phones'] or not clip['words']:
            continue
        time = chunk['offset']
        phones = []
        for a, b, label in clip['phones']:
            start, end = max(a + time, span[0][0]), min(b + time, span[-1][1])
            if end > start:
                phone(label)
                phones.append((start, end, label))
        words = [(a + time, b + time, label) for a, b, label in clip['words']]
        yield span, phones, words


def group(phones, words):
    midpoint = np.array([(a + b) / 2 for a, b, _ in phones])
    return [np.flatnonzero((midpoint >= a) & (midpoint < b)) for a, b, _ in words]


def matched_intervals(original, alternate, refs, words):
    matcher = SequenceMatcher(a=[clean(w) for _, _, w in refs],
                              b=[clean(w) for _, _, w in words], autojunk=False)
    refs_by_word = group(original, refs)
    cv_by_word = group(alternate, words)
    counts, shifts = 0, []
    matches = []
    for a, b, n in matcher.get_matching_blocks():
        for i, j in zip(range(a, a+n), range(b, b+n), strict=True):
            counts += 1
            shifts.append(abs(refs[i][0] - words[j][0]))
            pp, qq = refs_by_word[i], cv_by_word[j]
            qualities = np.zeros((len(pp), len(qq)))
            for ii, p in enumerate(pp):
                front, end, label = original[p]
                for jj, q in enumerate(qq):
                    start, stop, other = alternate[q]
                    if phone(label)[1] == phone(other)[1]:
                        intersection = max(0., min(end, stop) - max(front, start))
                        qualities[ii, jj] = intersection / (max(end, stop) - min(front, start))
            row, col = linear_sum_assignment(qualities, maximize=True)
            for ii, jj in zip(row, col, strict=True):
                if qualities[ii, jj] > 0:
                    p, q = int(pp[ii]), int(qq[jj])
                    err_start = abs(original[p][0] - alternate[q][0])
                    err_end = abs(original[p][1] - alternate[q][1])
                    matches.append((p, q, err_start, err_end))
    return counts, shifts, matches


def run(anchored):
    OUT.mkdir(exist_ok=True)
    audit = read_json(REFERENCE)['stories']
    with EVENTS.open(encoding='utf-8-sig', newline='') as f:
        events = list(csv.DictReader(f))
    summary = {
        'annotation_check': 'automated agreement with Russian CV v2.0.0 on original stimulus WAVs',
        'word_anchored_excerpts': anchored,
        'phone_pairing': 'same transcript word, same manner class, maximum total temporal IoU',
        'boundary_tolerance_ms': THRESHOLD * 1000,
        'stories': {},
    }
    manifest = read_json(ANCHORED_MANIFEST) if anchored else None
    intervals = extract_intervals() if anchored else None
    for story in WAVS:
        rows = [r for r in events if r['story_id'] == story]
        original, refs = original_phones(story, rows, audit[story])
        if anchored:
            grids = list(anchored_grids(story, refs, manifest, intervals))
            alignment_hash = sha(ANCHORED_INTERVALS)
        else:
            path = ALTERNATE[story]
            grids = [(refs, *alternate_grid(path))]
            alignment_hash = sha(path)
        n, word_errors, matches = 0, [], []
        for span, alternate, words in grids:
            count, errors, pairs = matched_intervals(original, alternate, span, words)
            n += count
            word_errors.extend(errors)
            matches.extend(pairs)
        confirmed = sorted({p for p, _, start, end in matches if max(start, end) <= THRESHOLD})
        if not matches:
            raise ValueError(f'No acoustically overlapping pairs of the same manner class: {story}')
        summary['stories'][story] = {
            'words': len(refs), 'word_pairs': n,
            'word_start_median_error_ms': float(1000 * np.median(word_errors)),
            'word_start_p90_error_ms': float(1000 * np.quantile(word_errors, .9)),
            'chunks_aligned': len(grids), 'chunks_requested': len(manifest[story]) if anchored else 1,
            'original_phones': len(original), 'alternate_phones': sum(len(g[1]) for g in grids),
            'matched_phones': len({p for p, _, _, _ in matches}),
            'median_onset_disagreement_ms': float(1000 * np.median([a for _, _, a, _ in matches])),
            'median_offset_disagreement_ms': float(1000 * np.median([b for _, _, _, b in matches])),
            'both_boundaries_within_40ms': len(confirmed),
            'confirmed_original_indices': confirmed,
            'source_audio_sha256': sha(SOURCE[story]),
            'alternate_alignment_sha256': alignment_hash,
        }
        s = summary['stories'][story]
        print(story, n, 'matching words',
              'word onset median', round(s['word_start_median_error_ms'], 1),
              'phone pairs', len(matches), 'within 40 ms', len(confirmed), 'of', len(original), flush=True)
    filename = 'phone_boundary_check_anchored.json' if anchored else 'phone_boundary_check.json'
    publish_json(OUT / filename, summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--anchored', action='store_true')
    run(parser.parse_args().anchored)
