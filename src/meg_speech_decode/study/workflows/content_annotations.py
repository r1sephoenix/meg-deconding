"""Join the handed-off content-word lists and phoneme intervals to the MEG clock."""

from study_paths import ANNOTATIONS

import argparse
import csv
from bisect import bisect_left
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import unicodedata

import numpy as np
import pymorphy3
import torch

from brainmagick_mps import ROOT, TMP, publish_json, read_json
from word_decode import EVENTS, RATE, SENSORS, STORIES, TARGETS, digest


SOURCE = ANNOTATIONS
OUT = ROOT / 'content_words'
CODES = dict(zip(STORIES, ('HG', 'WB', 'BR', 'M'), strict=True))
WIN, BASE_BEFORE, BASE_GAP, PHONE_DELAY = 75, 15, 3, .15
ARTICULATION = tuple('is_' + name for name in (
    'vowel', 'consonant', 'sonorant', 'obstruent', 'plosive', 'affricate', 'fricative',
    'nasal', 'liquid', 'glide', 'labial', 'coronal', 'dorsal', 'palatal'))
LEXICAL = ('lexical_surprisal', 'cohort_entropy', 'entropy_reduction', 'log2_cohort_size',
           'uniqueness_point', 'word_frequency_external', 'cohort_size', 'cohort_total_frequency')
CONTENT_POS = frozenset('NOUN VERB INFN ADJF ADJS COMP PRTF PRTS GRND ADVB'.split())
# OpenCorpora tags many pronominal adjectives and some particles as adjectives/adverbs.
CLOSED = frozenset('''
    быть его её их свой наш ваш мой твой чей ничей который какой каков каковой этот тот такой таков сей
    иной другой всякий всяческий весь всяк любой каждый самый некоторый некий никакой кое-какой
    какой-то какой-нибудь какой-либо кто что кто-то кто-нибудь кто-либо кое-кто некто нечто ничто никто
    так как где куда откуда когда почему зачем отчего потому поэтому тут там здесь туда сюда оттуда отсюда
    тогда теперь где-то куда-то откуда-то когда-то где-нибудь куда-нибудь где-либо как-нибудь как-то
    нигде никуда ниоткуда никогда никак незачем некогда некуда негде сколько столько вот вон это всё
    все-таки всё-таки лишь только даже именно ведь будто словно едва якобы пожалуй уж уже ещё еще же
    бы б ли ж ни не тоже также такой-то эдакий этакий сам сама один два три четыре пять шестой первый второй
'''.split())


def normalized(text):
    return unicodedata.normalize('NFC', text.strip().casefold())


def spelling(text):
    return normalized(text).replace('ё', 'е')


def records(path):
    with path.open(encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


def word_records(phones, code):
    grouped = defaultdict(list)
    for row in phones:
        if row['story'] != code:
            raise ValueError(f'An unexpected story is present in the phoneme table for {code}')
        grouped[int(row['word_index'])].append(row)
    words = []
    for idx, parts in grouped.items():
        parts = sorted(parts, key=lambda row: int(row['phone_position_in_word']))
        word = parts[0]
        start, end = float(word['word_start']), float(word['word_end'])
        t0 = np.array([float(p['phone_start']) for p in parts])
        t1 = np.array([float(p['phone_end']) for p in parts])
        if (not start < end or not np.isfinite([start, end]).all() or
                np.any(t1 <= t0) or not np.isfinite([t0, t1]).all() or
                abs(t0[0]-start) > .011 or abs(t1[-1]-end) > .011 or
                not np.allclose(t0[1:], t1[:-1], rtol=0, atol=.011) or
                [int(p['phone_position_in_word']) for p in parts] != list(range(1, len(parts)+1)) or
                [p['is_word_initial'] for p in parts] != ['True'] + ['False']*(len(parts)-1) or
                any(p['word'] != word['word'] or p['word_start'] != word['word_start'] or
                    p['word_end'] != word['word_end'] for p in parts)):
            raise ValueError(f'Inconsistent word and phoneme boundaries for {code}/{idx}')
        words.append((start, end, normalized(word['word']), idx, parts))
    words.sort()
    return words


def marked_words(marked, words):
    samples = [round(100 * w[0]) for w in words]
    used = set()
    discrepancy = Counter()
    for row in marked:
        sample = int(row['index'])
        i = bisect_left(samples, sample)
        distances = sorted((abs(sample - samples[j]), j) for j in (i-1, i) if 0 <= j < len(samples))
        gap, match = distances[0]
        if gap > 1 or (len(distances) > 1 and gap == distances[1][0]) or match in used:
            raise ValueError(f'Cannot uniquely match content marker {row} to a word within 10 ms')
        used.add(match)
        discrepancy[gap] += 1
        yield words[match], normalized(row['word']), gap


def phoneme_targets(word):
    start, _, _, _, parts = word
    bins = start + np.arange(WIN) / RATE - PHONE_DELAY
    symbols = np.full(WIN, '', dtype='<U8')
    traits = np.zeros((WIN, len(ARTICULATION)), dtype=np.int8)
    good = 0
    for row in parts:
        if row['is_spn'] == 'True':
            continue
        inside = (bins >= float(row['phone_start']) - 1e-7) & (bins < float(row['phone_end']) - 1e-7)
        symbol = unicodedata.normalize('NFC', row['phone']).removesuffix('ː')
        flag = [row[name] for name in ARTICULATION]
        if not symbol or any(v not in ('True', 'False') for v in flag):
            raise ValueError(f'Missing phoneme identity or articulation on {row["story"]}/{row["word_index"]}')
        symbols[inside] = symbol
        traits[inside] = [(v == 'True') for v in flag]
        good += int(inside.any())
    return symbols, traits, good


def make_bank(words, model_path):
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True, use_safetensors=True).eval()
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(words), 48):
            group = words[start:start+48]
            encoded = tok([[w] for w in group], is_split_into_words=True, padding=True, return_tensors='pt')
            h = model(**encoded).last_hidden_state
            for i, word in enumerate(group):
                positions = [j for j, token_id in enumerate(encoded.word_ids(i)) if token_id == 0]
                if not positions or all(encoded.input_ids[i, j] == tok.unk_token_id for j in positions):
                    raise ValueError(f'RuBERT did not encode {word}')
                vectors.append(h[i, positions].mean(0).float().numpy())
    bank = np.stack(vectors)
    norms = np.linalg.norm(bank, axis=1, keepdims=True)
    if not np.isfinite(bank).all() or (norms <= 0).any():
        raise ValueError('Unusable word vectors')
    return bank / norms


def audit(source, model_path):
    morph = pymorphy3.MorphAnalyzer()
    blocked = {spelling(w) for w in CLOSED}

    @lru_cache(maxsize=None)
    def tag(lemma):
        # Prefer dictionary readings whose base form matches the annotator's lemma.
        readings = morph.parse(lemma)
        matching = [p for p in readings if spelling(p.normal_form) == spelling(lemma)]
        return (matching or readings)[0].tag.POS

    old_events = records(EVENTS)
    all_results, files, payload, vocab = {}, {}, {}, set()
    for story, code in CODES.items():
        path_a = source / f'{code}_content_words_list.csv'
        path_b = source / f'{code}_phoneme_alignment_MFA_largelex_metrics.csv'
        marked, phonemes = records(path_a), records(path_b)
        words = word_records(phonemes, code)
        old = [r for r in old_events if r['story_id'] == story]
        if len(old) != len(words):
            raise ValueError(f'Word count differs from the established recording in {story}')
        old.sort(key=lambda r: float(r['audio_start_s']))
        agreements = np.array([spelling(w[2]).replace('-', '') == spelling(r['word']).replace('-', '')
                               for w,r in zip(words,old,strict=True)])
        deviations = np.array([abs(w[0]-float(r['audio_start_s'])) for w,r in zip(words,old,strict=True)])[agreements]
        if agreements.mean() < .97 or np.median(deviations) > .07:
            raise ValueError(f'Provided phoneme timeline does not match the recorded story {story}')
        candidates = []
        discrepancies, rejected, rejection_counts = Counter(), Counter(), Counter()
        for w, lemma, delta in marked_words(marked, words):
            discrepancies[delta] += 1
            pos = tag(lemma)
            if (spelling(lemma) in blocked or pos not in CONTENT_POS
                    or (lemma == 'есть' and w[2] == 'есть')):
                rejected[lemma] += 1
                rejection_counts['closed_lemma' if spelling(lemma) in blocked else pos or 'unknown'] += 1
                continue
            candidates.append((w, lemma))
        candidates.sort(key=lambda pair: pair[0][0])
        if len(candidates) < 200:
            raise ValueError(f'Too few verified content words in {story}')
        targets = [phoneme_targets(w) for w, _ in candidates]
        content_phones = [p for (w,_), _ in zip(candidates,targets,strict=True) for p in w[4]]
        principal_phones = [p for p in content_phones if p['is_spn'] == 'False']
        noninitial = [p for p in principal_phones if p['is_word_initial'] == 'False']
        for field in LEXICAL:
            if any(not np.isfinite(float(p[field])) for p in principal_phones if p[field]):
                raise ValueError(f'Nonfinite lexical measure {field} in {story}')
        payload[f'{story}_words'] = np.array([w[2] for w,_ in candidates])
        payload[f'{story}_lemmas'] = np.array([lemma for _,lemma in candidates])
        payload[f'{story}_time'] = np.array([w[0] for w,_ in candidates])
        payload[f'{story}_end'] = np.array([w[1] for w,_ in candidates])
        payload[f'{story}_word_idx'] = np.array([w[3] for w,_ in candidates])
        payload[f'{story}_phones'] = np.stack([t[0] for t in targets])
        payload[f'{story}_articulation'] = np.stack([t[1] for t in targets])
        vocab.update(payload[f'{story}_words'].tolist())
        files.update({p.name: digest(p) for p in (path_a, path_b)})
        all_results[story] = {
            'all_words': len(words), 'all_phone_intervals': len(phonemes), 'provided_content_markers': len(marked),
            'join_error_centiseconds': {str(k): v for k,v in discrepancies.items()},
            'same_surface_form_at_ordinal_as_previous': int(agreements.sum()),
            'previous_start_difference_median_ms': float(np.median(deviations)*1000),
            'previous_start_difference_q95_ms': float(np.quantile(deviations,.95)*1000),
            'accepted_content_events': len(candidates), 'rejected_lemmas': dict(rejected.most_common()),
            'rejection_counts': dict(rejection_counts), 'content_phones_excluding_spn': len(principal_phones),
            'content_phones_in_supervision_window': sum(y[2] for y in targets),
            'content_events_with_no_phone_supervision': sum(not t[0].any() for t in targets),
            'marked_spn_phone_intervals': len(content_phones)-len(principal_phones),
            'noninitial_phones': len(noninitial),
            'available_fields_on_noninitial_phones': {k: sum(bool(p[k]) for p in noninitial) for k in LEXICAL},
            'available_fields_on_initial_phones': {k: sum(bool(p[k]) for p in principal_phones if p['is_word_initial']=='True')
                                                  for k in LEXICAL},
        }
        print(f'{story}: {len(marked)} joined markers, {len(candidates)} content words after filtering', flush=True)
    vocab = sorted(vocab)
    bank = make_bank(vocab, model_path)
    payload['vocabulary'], payload['bank'] = np.array(vocab), bank
    # Probe the locally cached RuBERT against isolated representations from the previous run.
    with np.load(TARGETS, allow_pickle=False) as target:
        old_vectors = dict(zip(zip(target['story_id'].tolist(), target['token_id'].tolist(), strict=True),
                               target['embedding'], strict=True))
        revision = target['revision'].item()
    old_bank = {normalized(r['word']): old_vectors[r['story_id'], r['token_id']] for r in old_events}
    sample = [i for i in range(0,len(vocab),11) if vocab[i] in old_bank]
    check = np.stack([old_bank[vocab[i]] for i in sample])
    check /= np.linalg.norm(check, axis=1, keepdims=True)
    if not np.allclose(bank[sample], check, rtol=2e-4, atol=2e-6):
        raise ValueError('Local word embedding model disagrees with the previous experiment')
    path = OUT / 'annotations.npz'
    tmp = path.with_suffix('.pending.npz')
    np.savez_compressed(tmp, **payload)
    tmp.replace(path)
    report = {'source': str(source.resolve()), 'source_files_sha256': files,
              'annotation_bank_sha256': digest(path), 'previous_events_sha256': digest(EVENTS),
              'model_weights_sha256': digest(model_path / 'model.safetensors'),
              'sensor_roster_sha256': digest(SENSORS / 'sensor_roster.json'),
              'embedding_revision': revision, 'word_vector_dim': bank.shape[1], 'candidate_words_union': len(vocab),
              'word_join_tolerance_ms': 10, 'phonetician_review': False, 'lexical_fields_as_model_input': False,
              'morphology_version': pymorphy3.__version__, 'content_part_of_speech': sorted(CONTENT_POS),
              'closed_lemmas': sorted(CLOSED), 'baseline_seconds': [-BASE_BEFORE/RATE, -BASE_GAP/RATE],
              'window_seconds': WIN/RATE, 'phoneme_target_lag_s': PHONE_DELAY, 'articulation': list(ARTICULATION),
              'stories': all_results}
    publish_json(OUT / 'data_audit.json', report)
    print(f'{len(vocab)} word vectors and annotation audit written to {OUT}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--model-path', type=Path)
    args = parser.parse_args()
    choices = [p for p in TMP.glob('meg-rubert.*') if (p / 'model.safetensors').is_file()]
    model = args.model_path or (choices[0] if len(choices) == 1 else None)
    if model is None:
        parser.error('Pass --model-path with the local isolated-word RuBERT model')
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    audit(args.source, model)


if __name__ == '__main__':
    main()
