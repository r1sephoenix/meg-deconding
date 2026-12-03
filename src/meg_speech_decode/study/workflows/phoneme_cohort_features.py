"""Build lexical uncertainty predictors from heard phones and preceding story text."""

import argparse
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
import re
import unicodedata

import numpy as np
import torch

from brainmagick_mps import publish_json, read_json
from content_annotations import spelling
from context_predictability import CACHE, CONTEXT, MODEL_ID, REVISION, STRIDE, offsets
from linguistic_inputs import OUT, STORIES, corpus
from retest_phone_qc import sha


EVENT_DATA = OUT / 'phoneme_cohort_events.json'
WORD_PATTERN = re.compile('[а-яё]+(?:-[а-яё]+)*')
FEATURES = ('prior_entropy', 'phoneme_surprisal', 'entropy_drop')
SHIFTS = (37, -53)
FREQUENCY_FLOOR = 1e-8
FREQUENCY_MIX = 0.20


def pronunciation(parts):
    return tuple(unicodedata.normalize('NFC', part) for part in parts)


def candidate_lexicon(path, wanted, parents=frozenset()):
    """Keep a fixed external word bank, with all matched pronunciation variants."""
    entries = defaultdict(lambda: defaultdict(float))
    with path.open(encoding='utf-8') as src:
        for line in src:
            word, weight, _, _, _, symbols = line.rstrip().split('\t')
            if not WORD_PATTERN.fullmatch(word):
                continue
            phones = pronunciation(symbols.split())
            entries[word][phones] += float(weight)
    # Wordfreq supplies weights and a nonzero floor for absent entries.
    from wordfreq import get_frequency_dict

    ru = get_frequency_dict('ru', 'large')
    words = sorted(entries)
    weights = np.array([max(FREQUENCY_FLOOR, ru.get(word, ru.get(spelling(word), 0.)))
                        for word in words])
    weights /= weights.sum()

    collections = defaultdict(list)
    spellings = defaultdict(set)
    for index, word in enumerate(words):
        variants = entries[word]
        total = sum(variants.values())
        spellings[spelling(word)].update(variants)
        prefix_mass = defaultdict(float)
        for phones, weight in variants.items():
            for length in range(1, len(phones) + 1):
                prefix = phones[:length]
                if prefix in wanted or prefix[:-1] in parents:
                    prefix_mass[prefix] += weight / total
        for prefix, mass in prefix_mass.items():
            collections[prefix].append((index, mass))
    return words, weights, collections, spellings


def group_tokens(words, tokenizer):
    tokens = []
    for offset in range(0, len(words), 4096):
        batch = [' ' + w for w in words[offset:offset + 4096]]
        pieces = tokenizer(batch, add_special_tokens=False, verbose=False)['input_ids']
        tokens.extend(row[0] for row in pieces)
    return np.unique(tokens, return_inverse=True)


@torch.inference_mode()
def context_groups(rows, tokenizer, model, groups):
    ids, owners = offsets([r['word'] for r in rows], tokenizer)
    first = np.flatnonzero(np.r_[True, np.diff(owners) != 0])
    stream = torch.tensor([tokenizer.bos_token_id, *ids], dtype=torch.long)
    group_ids = torch.as_tensor(groups, dtype=torch.long)
    probabilities = np.empty((len(rows), len(groups)), dtype=np.float32)
    for start in range(0, len(ids), STRIDE):
        stop = min(len(ids), start + STRIDE)
        begin = max(0, start - CONTEXT)
        lo, hi = np.searchsorted(first, [start, stop])
        if hi == lo:
            continue
        positions = torch.as_tensor(first[lo:hi] - begin)
        hidden = model.transformer(stream[begin:stop][None], use_cache=False).last_hidden_state[0]
        logits = model.lm_head(hidden[positions])
        probabilities[lo:hi] = logits[:, group_ids].double().softmax(dim=-1).numpy()
    totals = probabilities.sum(1)
    if not np.isfinite(probabilities).all() or not np.allclose(totals, 1, atol=1e-5):
        raise ValueError(f'Invalid contextual probabilities: range of row sums {totals.min()} to {totals.max()}')
    # At an internal word boundary, the candidate's first token should match
    # the first token from tokenizing the full story for ordinary spellings.
    eligible = [i for i, row in enumerate(rows) if i and WORD_PATTERN.fullmatch(row['word'])]
    isolated = [' ' + rows[i]['word'] for i in eligible]
    prefixes = tokenizer(isolated, add_special_tokens=False, verbose=False)['input_ids']
    matches = [ids[first[i]] == p[0] for i, p in zip(eligible, prefixes, strict=True)]
    if not all(matches):
        raise ValueError('Isolated and in-sentence first tokens differ')
    return probabilities, np.asarray(ids)[first]


def score_prefix(lookup, rates):
    group_indices, conditional = lookup
    # One entry per distinct wordform, integrating its pronunciation variants.
    masses = conditional[None, :] * rates[:, group_indices]
    total = masses.sum(axis=1)
    distribution = masses / total[:, None]
    entropy = -np.sum(distribution * np.log2(distribution.clip(1e-250)), axis=1)
    return total, entropy


def step(before, after):
    mb, hb = before
    ma, ha = after
    if np.any(ma > mb * (1 + 1e-10)):
        raise ValueError('Lexical prefix masses must decrease as speech unfolds')
    return np.column_stack((hb, np.log2(mb / np.minimum(mb, ma)), hb - ha))


def story_events(rows, probabilities, initial_tokens, token_ids, lookup, marginal, known):
    rolls = [probabilities, *[np.roll(probabilities, offset, axis=0) for offset in SHIFTS]]
    rates = np.stack([np.broadcast_to(marginal, probabilities.shape),
                      *[(1 - FREQUENCY_MIX) * prior + FREQUENCY_MIX * marginal for prior in rolls]])
    result = {'events': [], 'eligible_words': 0, 'covered_words': 0, 'prefix_profile': [],
              'word_group_gain_bits': []}
    for index, w in enumerate(rows):
        labels = pronunciation([p['phone'] for p in w['rows']])
        if index == 0 or w['lemma'] is None or 'spn' in labels or len(labels) < 2:
            continue
        result['eligible_words'] += 1
        if labels not in known.get(spelling(w['word']), ()):
            continue
        result['covered_words'] += 1
        group = np.searchsorted(token_ids, initial_tokens[index])
        if group < len(token_ids) and token_ids[group] == initial_tokens[index]:
            result['word_group_gain_bits'].append(np.log2(rates[1:, index, group] /
                                                               rates[0, index, group]).tolist())
        prefixes = [labels[:j] for j in range(1, len(labels)+1)]
        scored = [score_prefix(lookup[prefix], rates[:, index]) for prefix in prefixes]
        profile = []
        for j, phone in enumerate(w['rows']):
            count = len(lookup[prefixes[j]][0])
            count_annotated = int(phone['cohort_size'] or 0)
            # Only noninitial phonemes that leave multiple words in both banks.
            if j == 0 or count <= 1 or count_annotated <= 1 or not phone['lexical_surprisal']:
                continue
            values = step(scored[j-1], scored[j])
            static_csv = [float(phone[name]) for name in
                          ('cohort_entropy', 'entropy_reduction', 'lexical_surprisal', 'log2_cohort_size')]
            row = [index, j, count, count_annotated, static_csv, values.tolist()]
            result['events'].append(row)
            profile.append([j+1, count, scored[j][1][:2].tolist()])
        if profile:
            result['prefix_profile'].append(profile)
    return result


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dictionary', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    data, hashes = corpus()
    old = read_json(OUT/'surprisal.json')
    model_hash = sha(CACHE/'model.safetensors')
    if (old['revision'] != REVISION or old['weights_sha256'] != model_hash
            or old['phoneme_sources'] != hashes):
        raise ValueError('The model or annotated corpus differs from the prior word-level analysis')
    tokenizer = AutoTokenizer.from_pretrained(CACHE, local_files_only=True, trust_remote_code=False, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        CACHE, local_files_only=True, trust_remote_code=False, use_safetensors=True).eval()
    wanted = set()
    for rows in data.values():
        for w in rows:
            if w['lemma'] is not None:
                phones = pronunciation(p['phone'] for p in w['rows'])
                wanted.update(phones[:i] for i in range(1, len(phones)+1))
    words, weights, collections, known = candidate_lexicon(args.dictionary, wanted)
    token_ids, groups = group_tokens(words, tokenizer)
    marginal = np.bincount(groups, weights=weights)
    conditional = weights / marginal[groups]
    lookup = {}
    for prefix, pairs in collections.items():
        indices, mass = map(np.array, zip(*pairs, strict=True))
        indices = indices.astype(int)
        lookup[prefix] = (groups[indices], conditional[indices] * mass)

    probe = next(iter(data.values()))[:15]
    left = context_groups(probe, tokenizer, model, token_ids)[0]
    right = context_groups(probe + next(iter(data.values()))[15:21], tokenizer, model, token_ids)[0]
    if not np.allclose(left, right[:len(left)], rtol=1e-4, atol=1e-6):
        raise ValueError('Next-token probabilities changed when future words were appended')
    print(f'{len(words):,} candidate wordforms, {len(lookup):,} prefixes, {len(token_ids):,} token groups', flush=True)
    stories = {}
    for s in STORIES:
        probabilities, initial = context_groups(data[s], tokenizer, model, token_ids)
        stories[s] = story_events(data[s], probabilities, initial, token_ids, lookup, marginal, known)
        entry = stories[s]
        gains = np.mean(entry['word_group_gain_bits'], axis=0)
        print(f'{s}: {len(entry["events"])} ambiguous phones; {entry["covered_words"]}/{entry["eligible_words"]} '
              f'word coverage; mean token gain {np.round(gains, 3)} bits', flush=True)
    publish_json(EVENT_DATA, {
        'sources': hashes, 'dictionary_sha256': sha(args.dictionary), 'frequency_source': f'wordfreq {version("wordfreq")}, large_ru',
        'frequency_floor': FREQUENCY_FLOOR, 'frequency_mixture': FREQUENCY_MIX, 'model': MODEL_ID,
        'model_revision': REVISION, 'model_sha256': model_hash, 'context_subwords': CONTEXT,
        'context_stride': STRIDE, 'direction': 'past_only', 'dictionary_wordforms': len(words),
        'lexicon_prefixes': len(lookup), 'word_initial_token_groups': len(marginal),
        'event_fields': ['word_row', 'phone_row', 'lexicon_forms_remaining', 'annotator_forms_remaining',
                         'annotator_predictors', 'lexicon_predictors'],
        'predictor_fields': FEATURES, 'shifts_words': SHIFTS, 'stories': stories,
    })


if __name__ == '__main__':
    main()
