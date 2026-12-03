"""Score shared lexical cohorts with token and complete-word probabilities."""

from study_paths import WORKSPACE

import argparse
from collections import defaultdict
from pathlib import Path
import unicodedata

import numpy as np
import torch

from brainmagick_mps import publish_json, read_json
from context_matched_features import DIRECTORY, donor_matches
from context_predictability import CACHE
from linguistic_inputs import RATE, STORIES, corpus
from phoneme_cohort_features import (
    EVENT_DATA,
    FREQUENCY_MIX,
    candidate_lexicon,
    group_tokens,
    pronunciation,
    step,
)
from retest_phone_qc import sha

MAX_FORMS = 64
PAST_WORDS = 32
MANIFEST = DIRECTORY / "complete_word_cohorts.json"
SCALE_MANIFEST = DIRECTORY / "qwen_scale_cohorts.json"
QWEN_REVISION = "906bfd4b4dc7f14ee4320094d8b41684abff8539"
QWEN8_REVISION = "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"
LEXICAL_CONTROL = "whole_word_control"
CHECKPOINTS = {
    "rugpt": (CACHE, None),
    "qwen": (WORKSPACE / 'models/qwen3-4b-base', QWEN_REVISION),
    "qwen8": (WORKSPACE / 'models/qwen3-8b-base', QWEN8_REVISION),
}


def prepare(dictionary, grid):
    import pymorphy3
    from transformers import AutoTokenizer

    rows, hashes = corpus()
    archive = read_json(EVENT_DATA)
    if hashes != archive["sources"] or sha(dictionary) != archive["dictionary_sha256"]:
        raise ValueError("Shared dictionary or phone sources changed")
    donors = read_json(DIRECTORY / "strict_features.json")
    prefixes = {}
    for name in STORIES:
        n = read_json(grid / f"{name}.json")["length"]
        entries = []
        for wi, pi, count, *_ in archive["stories"][name]["events"]:
            w = rows[name][wi]
            if int(float(w["rows"][pi]["phone_start"]) * RATE) >= n:
                continue
            p = pronunciation(x["phone"] for x in w["rows"][: pi + 1])
            entries.append((wi, pi, count, p[:-1], p))
        prefixes[name] = entries
    needed = {p for entries in prefixes.values() for a in entries for p in a[3:]}
    forms, frequencies, lookup, _ = candidate_lexicon(dictionary, needed)
    if len(forms) != archive["dictionary_wordforms"]:
        raise ValueError("Changed dictionary inventory")
    old_tokenizer = AutoTokenizer.from_pretrained(CACHE, local_files_only=True)
    _, groups = group_tokens(forms, old_tokenizer)
    conditional = frequencies / np.bincount(groups, weights=frequencies)[groups]
    morph = pymorphy3.MorphAnalyzer()
    tags = {}

    def tag(form):
        if form not in tags:
            reading = morph.parse(forms[form])[0]
            tags[form] = (str(reading.tag.POS) if reading.tag.POS else "other", reading.normal_form)
        return tags[form]

    stories = {}
    for name, entries in prefixes.items():
        requests = defaultdict(set)
        observations = []
        for wi, pi, count, parent, child in entries:
            pre, post = dict(lookup[parent]), dict(lookup[child])
            if len(post) != count or not set(post) <= set(pre):
                raise ValueError("Chosen prefixes differ from archived cohorts")
            if len(pre) > MAX_FORMS:
                continue
            ids = sorted(pre)
            for j in ids:
                tag(j)
            by_pos = defaultdict(set)
            for j in post:
                p, lemma = tag(j)
                if p != "other":
                    by_pos[p].add(lemma)
            eligible_pos = any(len(lemmas) > 1 for lemmas in by_pos.values())
            context_rows = [wi, *donors["stories"][name]["donors_by_word"][wi]]
            for i in context_rows:
                requests[i].update(ids)
            observations.append(
                dict(
                    word=wi,
                    phone=pi,
                    forms=ids,
                    parent=[pre[j] for j in ids],
                    child=[post.get(j, 0.0) for j in ids],
                    contexts=context_rows,
                    grammar=eligible_pos,
                )
            )
        stories[name] = dict(
            words=[w["word"] for w in rows[name]],
            events=observations,
            requests={str(k): sorted(v) for k, v in requests.items()},
        )
        print(
            name,
            len(observations),
            sum(x["grammar"] for x in observations),
            sum(map(len, requests.values())),
            flush=True,
        )
    used = {k: (forms[k], float(frequencies[k]), float(conditional[k]), tags[k][0]) for k in tags}
    publish_json(
        MANIFEST,
        dict(
            dictionary=archive["dictionary_sha256"],
            hashes=hashes,
            max_forms=MAX_FORMS,
            past_words=PAST_WORDS,
            forms=used,
            stories=stories,
        ),
    )


def prepare_scale():
    """Freeze the existing phonemes and rematch controls without an LM prior."""
    data = read_json(MANIFEST)
    rows, hashes = corpus()
    if hashes != data["hashes"] or data["past_words"] != PAST_WORDS:
        raise ValueError("The complete-word cohort changed")
    for story, record in data["stories"].items():
        position = np.arange(len(rows[story]))
        bounds = (np.maximum(0, position - PAST_WORDS), position + 1)
        donors, _, _ = donor_matches(rows[story], None, bounds)
        requests = defaultdict(set)
        for event in record["events"]:
            word = event["word"]
            event["contexts"] = [word, *donors[word].tolist()]
            for context in event["contexts"]:
                requests[context].update(event["forms"])
        record["requests"] = {str(i): sorted(forms) for i, forms in requests.items()}
        print(story, len(record["events"]), len(requests), sum(map(len, requests.values())), flush=True)
    data["donor_selection"] = "disjoint_32_word_windows_matched_on_timing"
    data["previous_cohort_sha256"] = sha(MANIFEST)
    publish_json(SCALE_MANIFEST, data)


def boundary_ids(tokenizer, vocabulary_size, device):
    ids = []
    for i in range(min(len(tokenizer), vocabulary_size)):
        token = tokenizer.decode([i], clean_up_tokenization_spaces=False)
        if (
            i == tokenizer.eos_token_id
            or token
            and (
                token[0].isspace()
                or unicodedata.category(token[0]).startswith("P")
                and token[0] not in "-‑–’"
            )
        ):
            ids.append(i)
    if not ids:
        raise ValueError("Could not identify end-of-word continuations")
    return torch.tensor(ids, device=device)


def word_scores(model, tokenizer, words, contexts, device, candidate_batch, context_batch=10):
    from transformers.cache_utils import DynamicCache

    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    boundary = boundary_ids(tokenizer, model.config.vocab_size, device)
    suffixes = {i: tokenizer.encode(" " + word, add_special_tokens=False) for i, word in words.items()}
    results = {}

    def tensor(x):
        return torch.as_tensor(x, device=device)

    for start in range(0, len(contexts), context_batch):
        entries = contexts[start : start + context_batch]
        context_ids = [tokenizer.encode(text, add_special_tokens=False) for _, text, _ in entries]
        size = max(map(len, context_ids))
        masks = tensor([[0] * (size - len(x)) + [1] * len(x) for x in context_ids])
        ids = tensor([[pad] * (size - len(x)) + x for x in context_ids])
        positions = (masks.cumsum(1) - 1).clamp_min(0)
        past = model.base_model(
            input_ids=ids,
            attention_mask=masks,
            position_ids=positions,
            use_cache=True,
            past_key_values=DynamicCache(config=model.config),
        )
        init = past.last_hidden_state[:, -1]
        first_lp = torch.log_softmax(model.get_output_embeddings()(init).float(), dim=-1)
        candidates = [(i, j) for i, (_, _, requested) in enumerate(entries) for j in requested]
        # Group similar lengths to reduce padding and keep head computation small.
        candidates.sort(key=lambda item: len(suffixes[item[1]]))
        for a in range(0, len(candidates), candidate_batch):
            batch = candidates[a : a + candidate_batch]
            owner = tensor([i for i, _ in batch])
            subwords = [suffixes[j] for _, j in batch]
            widths = tensor([len(s) for s in subwords])
            width = max(map(len, subwords))
            ids = tensor([s + [pad] * (width - len(s)) for s in subwords])
            x = torch.arange(width, device=device)
            observed = x[None, :] < widths[:, None]
            cache = DynamicCache(
                ((k[owner], v[owner]) for k, v in past.past_key_values), config=model.config
            )
            hist = masks[owner]
            q = model.base_model(
                input_ids=ids,
                attention_mask=torch.cat((hist, observed.long()), dim=1),
                position_ids=hist.sum(1)[:, None] + x,
                past_key_values=cache,
                use_cache=True,
            )
            hidden = q.last_hidden_state
            first = first_lp[owner, ids[:, 0]]
            total = first.clone()
            for col in range(1, width):
                selected = torch.nonzero(observed[:, col]).flatten()
                lp = torch.log_softmax(
                    model.get_output_embeddings()(hidden[selected, col - 1]).float(), dim=-1
                )
                total[selected] += lp.gather(1, ids[selected, col : col + 1]).squeeze(1)
            last = model.get_output_embeddings()(
                hidden[torch.arange(len(batch), device=device), widths - 1]
            ).float()
            total += torch.logsumexp(last[:, boundary], dim=1) - torch.logsumexp(last, dim=1)
            for (i, j), a, b in zip(batch, first.tolist(), total.tolist(), strict=True):
                key = entries[i][0]
                results.setdefault(key, {})[j] = (a, b)
        print(f"{min(start + context_batch, len(contexts))}/{len(contexts)} contexts", flush=True)
    return results


def predictors(event, estimates, manifest, include_first_token):
    ids = list(map(str, event["forms"]))
    bank = [manifest["forms"][i] for i in ids]
    freq = np.array([x[1] for x in bank])
    freq /= freq.sum()
    group = np.array([x[3] for x in bank])
    scores = np.array([[estimates[c][i] for i in ids] for c in event["contexts"]])
    actual = np.exp(scores[:, :, 1])
    actual /= actual.sum(1, keepdims=True)
    actual = (1 - FREQUENCY_MIX) * actual + FREQUENCY_MIX * freq
    syntax = np.zeros_like(actual[0])
    pronounced_prefix = np.asarray(event["parent"])
    # Preserve each category's mass after pronunciation uncertainty in the
    # already-heard prefix, while retaining only frequency within categories.
    for tag in np.unique(group):
        mask = group == tag
        tag_mass = (actual[0, mask] * pronounced_prefix[mask]).sum()
        syntax[mask] = tag_mass * freq[mask] / (freq[mask] * pronounced_prefix[mask]).sum()
    rows = [freq]
    if include_first_token:
        conditional = np.array([x[2] for x in bank])
        token = np.exp(scores[:, :, 0]) * conditional
        token /= token.sum(1, keepdims=True)
        rows.append((1 - FREQUENCY_MIX) * token + FREQUENCY_MIX * freq)
    weights = np.vstack((*rows, syntax, actual))

    def mass(variant):
        p = weights * np.asarray(event[variant])
        total = p.sum(1)
        distribution = p / total[:, None]
        return total, -np.sum(distribution * np.log2(distribution.clip(1e-250)), axis=1)

    return step(mass("parent"), mass("child")).tolist()


def score_observed_words(model, tokenizer, data, device, candidate_batch, context_batch):
    controls = {}
    for story, record in data["stories"].items():
        transcript = record["words"]
        words = dict(enumerate(transcript))
        contexts = [
            (i, " ".join(transcript[max(0, i - PAST_WORDS) : i]), [i])
            for i in range(1, len(transcript))
        ]
        print(f"{story}: scoring {len(contexts)} observed words", flush=True)
        raw = word_scores(model, tokenizer, words, contexts, device, candidate_batch, context_batch)
        bits = [-raw[i][i][1] / np.log(2) for i, _, _ in contexts]
        if not np.isfinite(bits).all() or min(bits) < 0:
            raise ValueError(f"{story}: invalid whole-word surprisal")
        controls[story] = [None, *bits]
    return controls


@torch.inference_mode()
def run(label, device, candidate_batch, context_batch, scale, whole_word_control=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    directory, revision = CHECKPOINTS[label]
    manifest = SCALE_MANIFEST if scale else MANIFEST
    data = read_json(manifest)
    source_sha = sha(manifest)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    dtype = torch.float16 if device in ("mps", "cuda") else torch.float32
    model = (
        AutoModelForCausalLM.from_pretrained(
            directory, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )
    torch.set_num_threads(6)
    if whole_word_control:
        controls = score_observed_words(model, tokenizer, data, device, candidate_batch, context_batch)
        publish_json(
            DIRECTORY / f"{LEXICAL_CONTROL}_{label}.json",
            dict(source=source_sha, label=label, revision=revision, surprisal_bits=controls),
        )
        return
    include_first_token = label == "rugpt"
    fields = ["frequency"]
    if include_first_token:
        fields.extend(["token", "token_donor1", "token_donor2", "token_donor3"])
    fields.extend(["grammar", "word", "word_donor1", "word_donor2", "word_donor3"])
    for story, record in data["stories"].items():
        output_label = f"{label}_scale" if scale else label
        destination = DIRECTORY / f"complete_{output_label}_{story}.json"
        if destination.exists():
            previous = read_json(destination)
            if (
                previous.get("grammar_prior") == "matched_after_prefix"
                and previous.get("source") == source_sha
                and previous.get("revision") == revision
            ):
                continue
        requests = record["requests"]
        contexts = [
            (key, " ".join(record["words"][max(0, int(key) - PAST_WORDS) : int(key)]), list(map(str, idx)))
            for key, idx in requests.items()
        ]
        contexts.sort(key=lambda item: len(item[1]))
        words = {j: data["forms"][j][0] for _, _, items in contexts for j in items}
        print(
            f"{story}: {len(contexts)} contexts and {sum(len(x[2]) for x in contexts)} scores", flush=True
        )
        raw = word_scores(model, tokenizer, words, contexts, device, candidate_batch, context_batch)
        values = [
            {
                **{k: event[k] for k in ("word", "phone", "grammar")},
                "predictors": predictors(
                    {**event, "contexts": list(map(str, event["contexts"]))}, raw, data, include_first_token
                ),
            }
            for event in record["events"]
        ]
        if not np.isfinite([v["predictors"] for v in values]).all():
            raise ValueError("Nonfinite contextual predictors")
        publish_json(
            destination,
            dict(
                story=story,
                source=source_sha,
                label=label,
                revision=revision,
                grammar_prior="matched_after_prefix",
                fields=fields,
                events=values,
            ),
        )
        print(f"{story}: wrote {len(values)} events", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--prepare-scale", action="store_true")
    parser.add_argument(
        "--dictionary", type=Path, default=WORKSPACE / 'inputs/russian_mfa.dict'
    )
    parser.add_argument("--grid", type=Path, default=WORKSPACE / 'cache/MEG_article_causal_25hz')
    parser.add_argument("--model", choices=CHECKPOINTS, default="rugpt")
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--context-batch", type=int, default=10)
    parser.add_argument("--scale", action="store_true", help="Use the Qwen-only control selection.")
    parser.add_argument(
        "--whole-word-control", action="store_true", help="Score observed words in their genuine phrases."
    )
    args = parser.parse_args()
    if args.whole_word_control and (not args.scale or args.prepare or args.prepare_scale):
        parser.error("--whole-word-control requires --scale and a Qwen checkpoint")
    if args.prepare:
        prepare(args.dictionary, args.grid)
    elif args.prepare_scale:
        prepare_scale()
    else:
        if args.scale and args.model == "rugpt":
            parser.error("--scale uses Qwen checkpoints")
        run(
            args.model, args.device, args.batch, args.context_batch, args.scale, args.whole_word_control
        )
