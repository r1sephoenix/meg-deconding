"""Recompute phoneme predictors under matched preceding-word distributions."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
import torch

from brainmagick_mps import publish_json, read_json
from context_predictability import CACHE, CONTEXT, REVISION, STRIDE, offsets
from linguistic_inputs import OUT, STORIES, corpus
from phoneme_cohort_features import (
    EVENT_DATA, FREQUENCY_MIX, candidate_lexicon, context_groups, group_tokens,
    pronunciation, score_prefix, step,
)
from retest_phone_qc import sha

DIRECTORY = OUT / 'context_matched'
FEATURES = DIRECTORY / 'features.json'
DONORS = 3
MIN_DISTANCE_S = 10.
STRICT_DISTANCE_S = 30.
PAUSE_S = .20


def donor_matches(rows, probabilities, bounds=None):
    starts = np.array([r['start'] for r in rows])
    ends = np.array([r['end'] for r in rows])
    pause = np.r_[PAUSE_S, np.maximum(0., starts[1:] - ends[:-1])]
    group = np.cumsum(pause >= PAUSE_S)
    position = np.arange(len(rows)) - np.maximum.accumulate(
        np.where(pause >= PAUSE_S, np.arange(len(rows)), 0)
    )
    entropy = (np.zeros(len(rows)) if probabilities is None else
               -np.einsum('ij,ij->i', probabilities, np.log2(np.maximum(probabilities, 1e-30))))
    values = np.column_stack((np.log1p(position), np.log1p(pause / .04), entropy))
    distance = cdist(values / [.65, .50, 1.], values / [.65, .50, 1.], 'sqeuclidean')
    words = np.array([r['word'] for r in rows])
    minimum_gap = MIN_DISTANCE_S if bounds is None else STRICT_DISTANCE_S
    excluded = (abs(starts[:, None] - starts) < minimum_gap) | (group[:, None] == group)
    if bounds is not None:
        first, last = bounds
        overlaps = (first[:, None] < last) & (first < last[:, None])
        boundary = pause >= PAUSE_S
        excluded |= overlaps | (boundary[:, None] != boundary)
    excluded |= (words[:, None] == words)
    excluded[:, 0] = True  # No preceding story context at the first word.
    distance[excluded] = np.inf
    nearest = np.argsort(distance, axis=1, kind='stable')[:, :DONORS]
    if not np.isfinite(np.take_along_axis(distance, nearest, axis=1)).all():
        raise ValueError('A position has too few eligible controls')
    return nearest, np.column_stack((position, pause, entropy)), group


def score_story(rows, probabilities, marginal, lookup, children, events, bounds=None):
    priors = (1 - FREQUENCY_MIX) * probabilities + FREQUENCY_MIX * marginal
    donors, descriptors, groups = donor_matches(rows, priors, bounds)
    result = []
    for word, position, *_, archived in events:
        symbols = pronunciation(p['phone'] for p in rows[word]['rows'])
        parent, target = symbols[:position], symbols[:position + 1]
        control = np.vstack((marginal, priors[word], priors[donors[word]]))
        values = step(score_prefix(lookup[parent], control), score_prefix(lookup[target], control))
        np.testing.assert_allclose(values[:2], archived[:2], rtol=0, atol=1e-4)
        genuine = control[1:2]
        options = children[parent]
        masses = np.array([score_prefix(lookup[prefix], genuine)[0][0] for prefix in options])
        winner = int(masses.argmax())
        # Predictions conditional on there being an additional phoneme.
        total = masses.sum()
        result.append([word, position, values[2:].tolist(), options[winner][-1],
                       float(masses[winner] / total), float(masses[options.index(target)] / total)])
    words = sorted({event[0] for event in result})
    differences = abs(descriptors[donors[words]] - descriptors[words, None])
    return {
        'event_fields': ['word_row', 'phone_row', 'matched_predictors', 'predicted_phone',
                         'predicted_probability', 'actual_probability'],
        'events': result,
        'donors_by_word': donors.tolist(),
        'matching_fields': ['words_since_pause', 'preceding_pause_s', 'token_group_entropy_bits'],
        'mean_absolute_difference': differences.mean(axis=(0, 1)).tolist(),
        'pause_groups': int(groups.max()),
    }


@torch.inference_mode()
def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dictionary', type=Path, required=True)
    parser.add_argument('--strict', action='store_true', help='Use disjoint language-model windows.')
    args = parser.parse_args()
    torch.set_num_threads(5)
    data, hashes = corpus()
    archive = read_json(EVENT_DATA)
    if (archive['sources'] != hashes or archive['dictionary_sha256'] != sha(args.dictionary)
            or archive['model_revision'] != REVISION
            or archive['model_sha256'] != sha(CACHE / 'model.safetensors')):
        raise ValueError('The pinned phoneme inputs differ from the archive')
    tokenizer = AutoTokenizer.from_pretrained(CACHE, local_files_only=True, use_fast=True)
    net = AutoModelForCausalLM.from_pretrained(CACHE, local_files_only=True, use_safetensors=True).eval()

    parents = {pronunciation(p['phone'] for p in rows[w]['rows'][:i])
               for s, rows in data.items() for w, i, *_ in archive['stories'][s]['events']}
    words, weights, sets, _ = candidate_lexicon(args.dictionary, parents, parents=parents)
    ids, groups = group_tokens(words, tokenizer)
    if len(words) != archive['dictionary_wordforms'] or len(ids) != archive['word_initial_token_groups']:
        raise ValueError('Reconstructed candidate inventory differs')
    marginal = np.bincount(groups, weights=weights)
    conditional = weights / marginal[groups]
    lookup, children = {}, defaultdict(list)
    for prefix, pairs in sets.items():
        indices, weights = map(np.asarray, zip(*pairs, strict=True))
        indices = indices.astype(int)
        lookup[prefix] = groups[indices], conditional[indices] * weights
        if prefix[:-1] in parents:
            children[prefix[:-1]].append(prefix)
    children = {p: sorted(options) for p, options in children.items()}
    print(f'{len(words):,} word forms and {len(parents):,} observed prefixes', flush=True)

    DIRECTORY.mkdir(exist_ok=True)
    stories = {}
    for s in STORIES:
        print(f'{s}: reconstructing preceding-word distributions', flush=True)
        probs, _ = context_groups(data[s], tokenizer, net, ids)
        bounds = None
        if args.strict:
            ids_in_story, owners = offsets([row['word'] for row in data[s]], tokenizer)
            first = np.flatnonzero(np.r_[True, np.diff(owners) != 0])
            # Include the current target word in each excluded token span. The
            # model context starts at the left edge of the causal scoring chunk.
            bounds = (np.maximum(0, (first // STRIDE) * STRIDE - CONTEXT),
                      np.r_[first[1:] + 1, len(ids_in_story) + 1])
        stories[s] = score_story(data[s], probs, marginal, lookup, children,
                                 archive['stories'][s]['events'], bounds)
        print(f'{s}: matched {len(stories[s]["events"])} phonemes', flush=True)
    output = DIRECTORY / 'strict_features.json' if args.strict else FEATURES
    publish_json(output, {'source_events_sha256': sha(EVENT_DATA), 'pause_s': PAUSE_S,
                          'min_donor_distance_s': STRICT_DISTANCE_S if args.strict else MIN_DISTANCE_S,
                          'disjoint_token_spans': args.strict, 'same_pause_boundary_status': args.strict,
                          'stories': stories})


if __name__ == '__main__':
    main()
