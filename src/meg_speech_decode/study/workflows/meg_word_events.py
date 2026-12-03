"""Prepare a forced-alignment corpus or export validated Praat word intervals."""

import argparse
import csv
import re
import shutil
import sys
import wave
import zipfile
from pathlib import Path


FILES = {'wombat': ('wombat_audio.wav', 'WB_text_correct.txt'),
         'birch': ('Звезда и береза.wav', 'BR_raw.txt'),
         '2mothers': ('Две матери.wav', '2_mothers.txt')}
FIELDS = ['story_id', 'token_id', 'word', 'audio_start_s', 'audio_end_s']


def prepare(archive, text_dir, dest):
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for story, (wav, txt) in FILES.items():
            script = (text_dir / txt).read_text(encoding='utf-8-sig').strip()
            if not script:
                raise ValueError(f'Empty transcript: {txt}')
            with z.open(wav) as src, (dest / (story + '.wav')).open('xb') as dst:
                shutil.copyfileobj(src, dst)
            with (dest / (story + '.lab')).open('x', encoding='utf-8') as f:
                f.write(script + '\n')


def textgrid_words(text, tier):
    blocks = re.split(r'^\s*item \[\d+\]:\s*$', text, flags=re.MULTILINE)[1:]
    selected = []
    for b in blocks:
        name = re.search(r'^\s*name\s*=\s*"((?:[^"]|"")*)"\s*$', b, re.MULTILINE)
        if name and (name[1] == tier or name[1].endswith(' - ' + tier)):
            selected.append(b)
    if len(selected) != 1:
        raise ValueError(f'Expected one {tier!r} interval tier in a long-format TextGrid; found {len(selected)}')
    interval = re.compile(r'^\s*intervals \[\d+\]:\s*\n\s*xmin\s*=\s*(\S+)\s*\n\s*xmax\s*=\s*(\S+)\s*\n\s*text\s*=\s*"((?:[^"\n]|"")*)"', re.MULTILINE)
    words = []
    for a, b, w in interval.findall(selected[0]):
        word = w.replace('""', '"').strip()
        if word and word not in {'<eps>', 'sp', 'sil'}:
            words.append((float(a), float(b), word))
    return words


def combine(archive, hedgehog, grids, tier):
    with hedgehog.open(newline='', encoding='utf-8-sig') as f:
        rows = [{k: r[k] for k in FIELDS} for r in csv.DictReader(f)]
    if not rows or any(r['story_id'] != 'hedgehog' for r in rows):
        raise ValueError('Expected hedgehog events')
    with zipfile.ZipFile(archive) as z:
        for story, (wav, _) in FILES.items():
            with z.open(wav) as f, wave.open(f) as w:
                duration = w.getnframes() / w.getframerate()
            words = textgrid_words((grids / f'{story}.TextGrid').read_text(encoding='utf-8-sig'), tier)
            if len(words) < 40 or any(not 0 <= a < b <= duration + .02 for a, b, _ in words):
                raise ValueError(f'Invalid timing for {story}, {len(words)} labelled intervals')
            if any(a2 < a1 or b1 > a2 + .01 for (a1, b1, _), (a2, _, _) in zip(words, words[1:])):
                raise ValueError(f'Overlapping/unsorted intervals for {story}')
            unknown = sum(word in {'<unk>', '<oov>'} for _, _, word in words)
            if unknown:
                raise ValueError(f'{story}: {unknown} unknown words; fix dictionary/transcript and re-align')
            rows.extend(dict(zip(FIELDS, (story, i, word, a, b))) for i, (a, b, word) in enumerate(words))
    out = csv.DictWriter(sys.stdout, fieldnames=FIELDS)
    out.writeheader()
    out.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--audio-zip', type=Path, required=True)
    prep.add_argument('--transcripts', type=Path, required=True)
    prep.add_argument('--output', type=Path, required=True)
    finish = sub.add_parser('combine')
    finish.add_argument('--audio-zip', type=Path, required=True)
    finish.add_argument('--hedgehog', type=Path, required=True)
    finish.add_argument('--textgrids', type=Path, required=True)
    finish.add_argument('--tier', default='words')
    a = p.parse_args()
    if a.mode == 'prepare':
        prepare(a.audio_zip, a.transcripts, a.output)
    else:
        combine(a.audio_zip, a.hedgehog, a.textgrids, a.tier)


if __name__ == '__main__':
    main()
