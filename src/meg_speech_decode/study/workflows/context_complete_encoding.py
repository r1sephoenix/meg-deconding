"""Compare word and grammar priors on a common held-out MEG cohort."""

from study_paths import WORKSPACE

import argparse
from pathlib import Path

import numpy as np
import torch

from brainmagick_mps import publish_json, read_json
from context_audio_controls import extra_controls
from context_complete_words import CHECKPOINTS, LEXICAL_CONTROL, MANIFEST, SCALE_MANIFEST
from context_matched_encoding import BOOTSTRAP_DRAWS, SEED, block_summary, interval, moments, stats_for
from context_matched_features import DIRECTORY
from context_phoneme_history import fit_phone_counts, phone_controls, sequence
from gpu_backend import requested_device
from linguistic_encoding import MARGIN
from linguistic_inputs import BIRCH_TRAIN, CACHE, OUT, RATE, SOURCE, STORIES, corpus
from phoneme_cohort_encoding import design
from phoneme_cohort_features import EVENT_DATA
from retest_lexical_mtrf import LAGS, calculate_r2
from retest_phone_qc import sha
from retest_word_timing import fit, split_stats


def streams(n, rows, record, keys, restricted):
    fields = {k: i for i, k in enumerate(record["fields"])}
    values = np.zeros((n, len(keys), 3), dtype=np.float32)
    selected = []
    for event in record["events"]:
        if restricted and not event["grammar"]:
            continue
        word, phone = event["word"], event["phone"]
        time = float(rows[word]["rows"][phone]["phone_start"])
        i = int(np.floor(time * RATE))
        if not 0 <= i < n:
            continue
        lookup = np.asarray(event["predictors"])
        values[i] += lookup[[fields[k] for k in keys]] - lookup[fields["frequency"]]
        selected.append((word, phone))
    return values.reshape(n, -1), selected


def whole_word_streams(n, rows, events, bits):
    if len(rows) != len(bits) or bits[0] is not None or not np.isfinite(bits[1:]).all():
        raise ValueError("Whole-word surprisal disagrees with the annotated transcript")
    values = np.zeros((n, 2), dtype=np.float32)
    onsets = np.floor([row["start"] * RATE for row in rows[1:]]).astype(int)
    inside = (onsets >= 0) & (onsets < n)
    np.add.at(values[:, 0], onsets[inside], np.asarray(bits[1:])[inside])
    for event in events:
        word, phone = event["word"], event["phone"]
        if bits[word] is None:
            raise ValueError("Missing whole-word surprisal at an analysed phoneme")
        time = float(rows[word]["rows"][phone]["phone_start"])
        tick = int(np.floor(time * RATE))
        if 0 <= tick < n:
            values[tick, 1] += bits[word]
    return values


def specs(width, shared, keys):
    cols = np.arange(width)
    raw = {"frequency": cols < shared}
    for j, k in enumerate(keys):
        raw[k] = (cols < shared) | ((cols >= shared + 3 * j) & (cols < shared + 3 * (j + 1)))
    return {
        name: np.r_[np.flatnonzero(np.tile(mask, len(LAGS))), width * len(LAGS)]
        for name, mask in raw.items()
    }


def time_blocks(matrix, meg, weights, spec, variance, people, contrasts, device):
    ticks = np.arange(MARGIN, len(meg) + int(LAGS.min()))
    norm = (variance / len(ticks)).clamp_min(1e-12)
    curves = np.empty((len(ticks), people, len(contrasts)), dtype=np.float32)
    selections = {k: torch.as_tensor(spec[k], device=device) for k in weights}
    for a in range(0, len(ticks), 512):
        batch = slice(a, a + 512)
        indices = ticks[batch]
        x = matrix[indices[:, None] - LAGS].reshape(len(indices), -1)
        x = torch.as_tensor(np.column_stack((x, np.ones(len(x), dtype=np.float32))), device=device)
        observed = torch.as_tensor(np.array(meg[indices]), device=device)
        residuals = {k: observed - x[:, selections[k]] @ coef for k, coef in weights.items()}
        for j, (real, alternatives) in enumerate(contrasts.values()):
            error = sum(
                (residuals[k] - residuals[real]) * (residuals[k] + residuals[real]) for k in alternatives
            ) / len(alternatives)
            curves[batch, :, j] = (
                (100 * (error / norm).reshape(len(indices), people, -1).mean(2)).cpu().numpy()
            )
    out = {name: {} for name in contrasts}
    for seconds in (30, 60):
        starts = np.arange(0, len(ticks), seconds * RATE)
        counts = np.diff(np.r_[starts, len(ticks)]).tolist()
        sums = np.add.reduceat(curves.astype(float), starts, axis=0)
        for j, name in enumerate(contrasts):
            out[name][str(seconds)] = {"samples": counts, "summed_gain": sums[:, :, j].tolist()}
    return out


def configuration(label, restricted):
    if restricted:
        return ("grammar", "word"), {
            "grammar_vs_frequency": ("grammar", ("frequency",)),
            "word_vs_grammar": ("word", ("grammar",)),
            "word_vs_frequency": ("word", ("frequency",)),
        }
    keys = ("word", "word_donor1", "word_donor2", "word_donor3")
    contrasts = {"word_vs_donors": ("word", keys[1:]), "word_vs_frequency": ("word", ("frequency",))}
    if label == "rugpt":
        tokens = ("token", "token_donor1", "token_donor2", "token_donor3")
        keys += tokens
        contrasts.update(token_vs_donors=("token", tokens[1:]), word_vs_token=("word", ("token",)))
    return keys, contrasts


def compare_fits(baseline, alternate, draws, key="word_vs_frequency"):
    differences = {}
    for story in STORIES:
        old, new = (result["folds"][story] for result in (baseline, alternate))
        if old["phonemes"] != new["phonemes"]:
            raise ValueError(f"{story}: language-model cohorts differ")
        a, b = old["counts"][key], new["counts"][key]
        blocks = {}
        for seconds in ("30", "60"):
            left, right = a["blocks"][seconds], b["blocks"][seconds]
            if left["samples"] != right["samples"]:
                raise ValueError(f"{story}: different time blocks")
            blocks[seconds] = {
                "samples": left["samples"],
                "summed_gain": (np.asarray(right["summed_gain"]) - left["summed_gain"]).tolist(),
            }
        differences[story] = {"point": np.asarray(b["point"]) - a["point"], "blocks": blocks}
    summary = {}
    groups = {"main": BIRCH_TRAIN, "all": STORIES, **{s: (s,) for s in STORIES}}
    for name, group in groups.items():
        summary[name] = {
            **interval(np.mean([differences[s]["point"] for s in group], axis=0), draws),
            "blocks": {
                str(seconds): block_summary(differences, group, draws, SEED + seconds, seconds)
                for seconds in (30, 60)
            },
        }
    return summary


def cross_fit_history(rows, response):
    phones = {s: sequence(rows[s]) for s in STORIES}
    controls = {}
    for held in STORIES:
        controls[held] = {}
        for story in STORIES:
            training = [s for s in STORIES if s not in {held, story}]
            model = fit_phone_counts(row for s in training for row in phones[s])
            controls[held][story], _ = phone_controls(phones[story], model, len(response[story]))
    return controls


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=CHECKPOINTS, required=True)
    parser.add_argument("--scale", action="store_true", help="Use the Qwen-only comparison protocol.")
    parser.add_argument(
        "--whole-word-control", action="store_true", help="Include genuine whole-word surprisal in all fits."
    )
    parser.add_argument("--grid", type=Path, default=WORKSPACE / 'cache/MEG_article_causal_25hz')
    args = parser.parse_args()
    if args.scale and args.model == "rugpt":
        parser.error("--scale uses Qwen checkpoints")
    if args.whole_word_control and not args.scale:
        parser.error("--whole-word-control requires --scale")
    torch.set_num_threads(6)
    device = requested_device("mps")
    archive = read_json(EVENT_DATA)
    rows, hashes = corpus()
    manifest = SCALE_MANIFEST if args.scale else MANIFEST
    manifest_sha = sha(manifest)
    if hashes != archive["sources"] or hashes != read_json(manifest)["hashes"]:
        raise ValueError("Corpus changed from complete-word plan")
    model = read_json(OUT / "phoneme_cohort_encoding.json")
    lm = None if args.scale else read_json(OUT / "surprisal.json")
    audit = read_json((WORKSPACE / 'retests') / "phone_boundary_check_anchored.json")["stories"]
    people = len(model["people"])
    labels = {p: i for i, p in enumerate(model["phoneme_controls"])}
    shared, response, records = {}, {}, {}
    output_label = f"{args.model}_scale" if args.scale else args.model
    if args.whole_word_control:
        control = read_json(DIRECTORY / f"{LEXICAL_CONTROL}_{args.model}.json")
        if (
            control["source"] != manifest_sha
            or control["revision"] != CHECKPOINTS[args.model][1]
            or control["label"] != args.model
        ):
            raise ValueError("Whole-word surprisal uses a different transcript or checkpoint")
    for s in STORIES:
        record = read_json(DIRECTORY / f"complete_{output_label}_{s}.json")
        h = read_json(args.grid / f"{s}.json")
        y = np.load(CACHE / f"{s}.npy", mmap_mode="r", allow_pickle=False)
        if (
            record["source"] != manifest_sha
            or record["revision"] != CHECKPOINTS[args.model][1]
            or h["people"] != model["people"]
            or y.shape != (h["length"], people * len(h["channels"]))
            or sha(SOURCE[s]) != audit[s]["source_audio_sha256"]
        ):
            raise ValueError(f"{s}: source mismatch")
        common, cuts, counts = design(
            rows[s],
            None if lm is None else lm["stories"][s],
            archive["stories"][s]["events"],
            s,
            len(y),
            labels,
        )
        if counts != model["included"][s]:
            raise ValueError(f"{s}: different original phone coverage")
        acoustic, _ = extra_controls(rows[s], SOURCE[s], len(y))
        controls = [common[:, : cuts[1]], acoustic]
        if args.whole_word_control:
            controls.append(whole_word_streams(len(y), rows[s], record["events"], control["surprisal_bits"][s]))
        shared[s] = np.column_stack(controls)
        response[s] = y
        records[s] = record

    draws = np.random.default_rng(SEED).integers(0, people, (BOOTSTRAP_DRAWS, people))
    result = {}
    history = cross_fit_history(rows, response) if args.scale else None
    sensors = h["channels"]
    maps = {}
    restricted_modes = (False,) if args.whole_word_control else (False, True)
    for restricted in restricted_modes:
        keys, contrasts = configuration(args.model, restricted)
        statistics, designs, matrices, folds = {}, {}, {}, {}
        for s in STORIES:
            x, events = streams(len(response[s]), rows[s], records[s], keys, restricted)
            designs[s] = x
            if history is None:
                matrices[s] = np.column_stack((shared[s], x))
                statistics[s] = moments(matrices[s], response[s], device)
            folds[s] = {"phonemes": len(events), "words": len({w for w, _ in events}), "counts": {}}
        for s in STORIES:
            training = tuple(a for a in STORIES if a != s)
            shared_width = shared[s].shape[1]
            if history is not None:
                shared_width += history[s][s].shape[1]
                matrices = {a: np.column_stack((shared[a], history[s][a], designs[a])) for a in STORIES}
                statistics = {a: moments(matrices[a], response[a], device) for a in STORIES}
            spec = specs(matrices[s].shape[1], shared_width, keys)
            weights, scores = {}, {}
            alpha = 30.0 if args.scale else model["folds"][s]["alpha"]
            for k in spec:
                subset = stats_for(statistics, spec[k], device)
                weights[k] = fit(split_stats(subset, training), alpha)
                scores[k] = calculate_r2(weights[k], subset[s], people)
            if args.scale and not restricted and not args.whole_word_control:
                coefs = weights["word"][:-1].reshape(len(LAGS), shared_width + 3, people, len(sensors))
                maps[s] = coefs[:, -2:].mean(dim=2).cpu().numpy()
            blocks = time_blocks(
                matrices[s], response[s], weights, spec, statistics[s][-1], people, contrasts, device
            )
            for name, (real, alt) in contrasts.items():
                expected = 100 * (scores[real] - np.mean([scores[k] for k in alt], axis=0))
                first = blocks[name]["30"]
                reconstructed = np.sum(first["summed_gain"], axis=0) / sum(first["samples"])
                np.testing.assert_allclose(reconstructed, expected, rtol=0, atol=0.000018)
                folds[s]["counts"][name] = {"point": expected.tolist(), "blocks": blocks[name]}
            print(
                args.model,
                "grammar" if restricted else "shared",
                s,
                folds[s]["phonemes"],
                {k: round(np.mean(v["point"]), 7) for k, v in folds[s]["counts"].items()},
                flush=True,
            )
        summaries = {}
        groups = {"main": BIRCH_TRAIN, "all": STORIES, **{s: (s,) for s in STORIES}}
        for g, group in groups.items():
            summaries[g] = {}
            for name in contrasts:
                a = {s: folds[s]["counts"][name] for s in group}
                summaries[g][name] = {
                    **interval(np.mean([j["point"] for j in a.values()], axis=0), draws),
                    "blocks": {
                        str(seconds): block_summary(a, group, draws, SEED + seconds, seconds)
                        for seconds in (30, 60)
                    },
                }
        result["grammar" if restricted else "shared"] = {"folds": folds, "summary": summaries}
        del statistics, matrices, subset, weights
    if args.whole_word_control:
        reference = read_json(DIRECTORY / f"complete_encoding_{output_label}.json")
        if reference["source"] != manifest_sha:
            raise ValueError("Unadjusted fit uses a different phoneme cohort")
        result["adjusted_minus_unadjusted"] = {
            name: compare_fits(reference["shared"], result["shared"], draws, key=name)
            for name in ("word_vs_donors", "word_vs_frequency")
        }
        result["whole_word_control"] = {
            "checkpoint": control["revision"],
            "predictors": ["at_word_onset", "at_each_analysed_phoneme"],
            "scored_words": {s: len(control["surprisal_bits"][s]) - 1 for s in STORIES},
        }
        output_label = f"{output_label}_{LEXICAL_CONTROL}"
    elif args.model == "qwen" and not args.scale:
        reference = read_json(DIRECTORY / "complete_encoding_rugpt.json")
        if reference["source"] != manifest_sha:
            raise ValueError("The ruGPT3 and Qwen candidate manifests differ")
        result["qwen_minus_rugpt"] = compare_fits(reference["shared"], result["shared"], draws)
    elif args.model == "qwen8" and args.scale:
        reference = read_json(DIRECTORY / "complete_encoding_qwen_scale.json")
        if reference["source"] != manifest_sha:
            raise ValueError("The 4B and 8B candidates differ")
        for contrast in ("word_vs_frequency", "word_vs_donors"):
            result.setdefault("8b_minus_4b", {})[contrast] = compare_fits(
                reference["shared"], result["shared"], draws, key=contrast
            )
    if maps:
        np.savez_compressed(
            DIRECTORY / f"{output_label}_maps.npz", channels=sensors, lags_ms=LAGS * 1000 / RATE, **maps
        )
    if args.scale:
        result["phone_surprisal_bits"] = {
            s: float(
                np.mean([row["predictors"][record["fields"].index("word")][1] for row in record["events"]])
            )
            for s, record in records.items()
        }
    publish_json(DIRECTORY / f"complete_encoding_{output_label}.json", dict(source=manifest_sha, **result))


if __name__ == "__main__":
    main()
