"""Locate the archived inputs used by the paper's three analyses."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

STORIES = ("hedgehog", "wombat", "birch", "2mothers")
PRIMARY = tuple(story for story in STORIES if story != "birch")
ANNOTATION_CODES = ("HG", "WB", "BR", "M")
ANALYSES = ("encoding", "retrieval", "transfer")
MODELS = {"4b": "qwen", "8b": "qwen8"}
REVISIONS = {
    "4b": "906bfd4b4dc7f14ee4320094d8b41684abff8539",
    "8b": "49e3418fbbbca6ecbdf9608b4d22e5a407081db4",
}

CONTEXT = Path("linguistic_meg/context_matched")
COHORT = CONTEXT / "qwen_scale_cohorts.json"
SENSOR_CACHE = Path("cache/MEG_brainmagick_sensor_cache")
ALIGNMENT = Path("cache/MEG_alignment_QC_trigger_augmented")
FIF = Path("cache/MEG_audio_dataset")
AUDIO_CACHE = Path("cache/MEG_brainmagick_full")
REFINEMENT = Path("brainmagick_retrieval_refinement")
FORWARD = Path("meg_forward_retrieval")
NOISE = FORWARD / "temporal_noise"
FUSION = NOISE / "architectures/fusion"
MULTIBAND = FUSION / "multiband"
SHARED = MULTIBAND / "shared_response"
SCRATCH = Path("meg_scratch_encoder")


def cache_file(root: Path, value: str) -> Path:
    path = Path(value)
    for old in (Path("/tmp"), Path("/private/tmp")):
        if path.is_relative_to(old):
            return root / "cache" / path.relative_to(old)
    return root / path


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path: Path) -> str | None:
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def nonempty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def models_needed(selection: str) -> tuple[str, ...]:
    return ("4b",) if selection == "4b" else ("4b", "8b")


def score_ready(path: Path, signature: str | None, revision: str) -> bool:
    if signature is None or not nonempty(path):
        return False
    try:
        data = read_json(path)
        return data["source"] == signature and data["revision"] == revision
    except (KeyError, TypeError, ValueError, OSError):
        return False


def phoneme_scores_ready(root: Path, model: str) -> bool:
    signature = file_hash(root / COHORT)
    return all(score_ready(root / CONTEXT / f"complete_{MODELS[model]}_scale_{story}.json",
                           signature, REVISIONS[model]) for story in STORIES)


def word_scores_ready(root: Path, model: str) -> bool:
    return score_ready(root / CONTEXT / f"whole_word_control_{MODELS[model]}.json",
                       file_hash(root / COHORT), REVISIONS[model])


def reference_ready(root: Path, model: str) -> bool:
    path = root / CONTEXT / f"complete_encoding_{MODELS[model]}_scale.json"
    if not nonempty(path):
        return False
    try:
        return read_json(path)["source"] == file_hash(root / COHORT)
    except (KeyError, TypeError, ValueError, OSError):
        return False


def require_checkpoint(root: Path, relative: Path, missing: list[str], *, tokenizer=True) -> None:
    folder = root / relative
    needed = ("config.json", "tokenizer.json") if tokenizer else ("config.json",)
    missing.extend(str(relative / name) for name in needed if not nonempty(folder / name))
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        try:
            names = set(read_json(index)["weight_map"].values())
            if not names or not all(Path(name).name == name for name in names):
                raise ValueError("invalid weights index")
            missing.extend(str(relative / name) for name in sorted(names) if not nonempty(folder / name))
        except (KeyError, TypeError, ValueError, OSError):
            missing.append(f"{relative}/model.safetensors.index.json (unreadable or invalid)")
    elif not nonempty(folder / "model.safetensors"):
        missing.append(f"{relative}/model.safetensors (or a complete sharded checkpoint)")


def acquisition_inputs(root: Path, missing: list[str]) -> list[Path]:
    paths = [Path("cache/MEG_events_all_stories.csv"), SENSOR_CACHE / "sensor_roster.json"]
    paths.extend(AUDIO_CACHE / f"{story}.wav2vec.npy" for story in STORIES)
    roster_file = root / SENSOR_CACHE / "sensor_roster.json"
    if nonempty(roster_file):
        try:
            subjects = read_json(roster_file)["subjects"]
            if (len(subjects) != 35 or len(set(subjects)) != 35
                    or not all(isinstance(p, str) and p and Path(p).name == p for p in subjects)):
                raise ValueError("expected 35 unique subjects")
        except (KeyError, TypeError, ValueError, OSError):
            missing.append(f"{SENSOR_CACHE}/sensor_roster.json (invalid 35-listener roster)")
        else:
            for directory, template in ((FIF, "{}_{}_raw_tsss_mc_trans.fif"),
                                        (ALIGNMENT, "{}_{}_raw_tsss_mc_trans.json"),
                                        (SENSOR_CACHE, "{}_{}.brain.npy")):
                count = sum(not nonempty(root / directory / template.format(subject, story))
                            for subject in subjects for story in STORIES)
                if count:
                    missing.append(f"{directory}/ ({count} missing files for the roster)")
    return paths


def missing_inputs(root: Path, analysis: str, model: str, stories, whole_word: bool) -> list[str]:
    required = [Path("content_words/data_audit.json"), Path("content_words/annotations.npz")]
    required.extend(Path(f"inputs/annotations/{code}_phoneme_alignment_MFA_largelex_metrics.csv")
                    for code in ANNOTATION_CODES)
    for story in STORIES:
        if analysis != "transfer":
            required.append(Path(f"inputs/audio/{story}.wav"))
    missing: list[str] = []

    if analysis == "encoding":
        required.extend((COHORT, Path("linguistic_meg/phoneme_cohort_events.json"),
                         Path("linguistic_meg/phoneme_cohort_encoding.json"),
                         Path("retests/phone_boundary_check_anchored.json")))
        for story in STORIES:
            required.extend((Path(f"cache/MEG_mtrf_study_25hz/{story}.npy"),
                             Path(f"cache/MEG_article_causal_25hz/{story}.json")))
        for size in models_needed(model):
            reference_only = model == "8b" and size == "4b"
            if reference_only and reference_ready(root, size):
                continue
            if not phoneme_scores_ready(root, size) or (
                whole_word and not reference_only and not word_scores_ready(root, size)
            ):
                require_checkpoint(root, Path(f"models/qwen3-{size}-base"), missing)
    else:
        required.extend(acquisition_inputs(root, missing))
        if analysis == "transfer":
            require_checkpoint(root, Path("models/rubert-tiny2"), missing)
            required.extend(Path(f"followups/transfer_{story}/best.pt") for story in stories)
        else:
            required.extend((Path("brainmagick_architecture_selection/selected_models.json"),
                             SCRATCH / "temporal_alternatives/summary.json"))
            roots = (SHARED / "attention", SHARED, MULTIBAND, FUSION,
                     NOISE / "refit", FORWARD / "expanded_mix", SCRATCH, SCRATCH / "longer")
            for story in stories:
                required.extend(directory / story / "comparison.json" for directory in roots)
                path = REFINEMENT / story / "cache.json"
                required.append(path)
                if nonempty(root / path):
                    try:
                        bank = read_json(root / path)["files"]
                        if "test" not in bank or not bank:
                            raise ValueError("missing fixed bank")
                        required.extend(cache_file(root, name) for name in bank.values())
                    except (KeyError, TypeError, ValueError, OSError):
                        missing.append(f"{path} (invalid cache manifest)")
    for path in required:
        if not nonempty(root / path):
            missing.append(str(path.relative_to(root) if path.is_relative_to(root) else path))
    return list(dict.fromkeys(missing))
