# Speech context and retrieval from MEG

Does the preceding phrase help predict the MEG response to an unfolding word? How much does neighbouring speech help a decoder select the correct audio excerpt from a fixed bank?

![Context effects and fixed-bank retrieval accuracy](docs/results.svg)

## What the study found

| Analysis | Result |
| --- | --- |
| **Context while a word unfolds** | On 3,510 phonemes from four recordings, the actual phrase predicted MEG better than timing-matched alternatives after controlling for whole-word predictability. The gains were **+0.00070 pp** with Qwen3-4B-Base and **+0.00079 pp** with Qwen3-8B-Base. |
| **Audio retrieval at annotated word onsets** | At 3 s, the modified model reached **59.87% word-form Top-1** and **58.40% exact-clip Top-1**. At 30 s, word-form Top-1 reached **99.46%** and fell to **18.88%** when the neighbouring MEG windows were displaced. |
| **Calibration for a new listener** | Across seven held-out listeners, one minute of synchronised MEG and audio from another recording raised 9-s word-form Top-1 from **59.56% to 68.81%**. |

Retrieval uses audio candidates from the test recording and known word onsets. The 30-s span can include up to 16 s of speech after the target begins. The context comparison uses identical phoneme events and tests on each recording in turn.

## Quick start

Install with Python 3.12 or later. The aggregate results and workspace checks run with the standard library.

```bash
git clone https://github.com/r1sephoenix/meg-deconding.git
cd meg-deconding
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
meg-decode results
meg-decode results --format json
```

## Run the analyses

Install the analysis dependencies with `python -m pip install '.[analysis]'`. Point the CLI at a [prepared study workspace](docs/workspace.md).

```bash
meg-decode check encoding --workspace ./study-workspace --whole-word-control
meg-decode encoding --workspace ./study-workspace --model both --whole-word-control
meg-decode retrieval --workspace ./study-workspace --stories hedgehog wombat 2mothers
meg-decode transfer --workspace ./study-workspace --stories hedgehog wombat 2mothers
```

| Command | Purpose |
| --- | --- |
| `results` | View aggregate tables or export them as JSON. |
| `check` | List missing inputs for encoding, retrieval, or listener calibration. |
| `encoding` | Refit phoneme response models with genuine and matched phrases. The whole-word control is optional. |
| `retrieval` | Rerun fixed-bank retrieval with the control that displaces neighbouring MEG windows. |
| `transfer` | Evaluate held-out listeners with synchronised calibration, MEG-only calibration, and displaced-audio controls. |

The [workspace guide](docs/workspace.md) lists input files, devices, and where results are written. The [analysis notes](docs/analysis.md) describe the comparisons and interpretation.
