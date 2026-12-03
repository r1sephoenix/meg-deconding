# Prepared workspace

The repository provides the analysis source and aggregate estimates. Computations on the original study require access to the recordings, annotations, prepared caches, and checkpoints. Keep those in a separate local workspace. The CLI checks the expected layout, and workers verify the archived input and checkpoint signatures when they run.

The four recording keys are **hedgehog**, **wombat**, **birch**, and **2mothers**. Encoding uses each recording as the test recording in turn. Retrieval and transfer use hedgehog, wombat, and 2mothers as primary test recordings. Birch is available for training in those folds.

## Encoding

| Path relative to the workspace | Contents |
| --- | --- |
| `inputs/annotations/` | Four phoneme alignment CSVs named `{HG,WB,BR,M}_phoneme_alignment_MFA_largelex_metrics.csv`. |
| `inputs/audio/{story}.wav` | Audio used for the annotation and acoustic-feature audit. |
| `content_words/` | `annotations.npz` and `data_audit.json` from the audited content-word selection. |
| `linguistic_meg/` | `phoneme_cohort_events.json` and `phoneme_cohort_encoding.json` with the phone cohort, listener roster, and sensor inventory. |
| `linguistic_meg/context_matched/qwen_scale_cohorts.json` | The exact target phonemes, word candidates, and matched contexts. |
| `retests/phone_boundary_check_anchored.json` | Audited audio hashes and phoneme boundaries. |
| `cache/MEG_mtrf_study_25hz/{story}.npy` | Float32 responses, time × flattened listener/sensor. |
| `cache/MEG_article_causal_25hz/{story}.json` | Companion grid metadata with listeners and ordered channels. |
| `models/qwen3-4b-base/` and `models/qwen3-8b-base/` | Local copies of the pinned checkpoints with tokenizer, config, and all safetensors shards. |

Use the original [Qwen3-4B-Base revision](https://huggingface.co/Qwen/Qwen3-4B-Base/tree/906bfd4b4dc7f14ee4320094d8b41684abff8539) or [Qwen3-8B-Base revision](https://huggingface.co/Qwen/Qwen3-8B-Base/tree/49e3418fbbbca6ecbdf9608b4d22e5a407081db4). Compatible cached scores can be reused. The 8B comparison needs a 4B fit. If it is absent, the CLI computes that reference before fitting 8B. Output JSON files are written under `linguistic_meg/context_matched/`.

With `--whole-word-control`, the CLI produces the unadjusted fit, adjusted fit, and paired change. A fresh inference pass loads weights from the workspace.

## Retrieval and calibration

Both commands require the content annotations and the original 120-Hz retrieval inputs:

- `cache/MEG_events_all_stories.csv`.
- `cache/MEG_brainmagick_sensor_cache/` with the 35-listener roster and a sensor array per listener and recording.
- `cache/MEG_audio_dataset/` with FIF recordings, `cache/MEG_alignment_QC_trigger_augmented/` with corresponding clock alignments, and `cache/MEG_brainmagick_full/` with wav2vec arrays.
- Saved training-fold reports, weights, and validation settings. Preserve file names, hashes, and modification times where the archived input fingerprint uses them.

For **retrieval**, provide the audited WAVs and the `brainmagick_architecture_selection/`, `brainmagick_retrieval_refinement/`, `meg_forward_retrieval/`, and `meg_scratch_encoder/` archives. The refinement cache manifests reference the candidate-score matrices. Paths of the form `/tmp/<cache>/<file>` in the manifests resolve to `cache/<cache>/<file>` in the workspace. Evaluation results go to `runs/retrieval/`.

For **transfer**, provide `followups/transfer_{story}/best.pt` and `models/rubert-tiny2/` used in the lexical comparison. Results and calibration controls go to `runs/transfer/`.

## Execution environment

The original analyses used PyTorch MPS on Apple Silicon. `--device auto` selects MPS, CUDA, or CPU in that order. The workers use POSIX file locks and run on macOS or Linux. Device differences can affect numerical checks against archived training results. Full models require substantial memory. Use `meg-decode <command> --help` for batch controls and inputs.

Run `meg-decode results --format json` to inspect aggregate results without the study assets.
