"""Paths shared by the command-line analysis workers."""

import os
from pathlib import Path

from meg_speech_decode.study.workspace import cache_file

WORKSPACE = Path(os.environ.get("MEG_STUDY_WORKSPACE", ".")).expanduser().resolve()
ANNOTATIONS = WORKSPACE / "inputs/annotations"


def cache_path(value):
    """Relocate archived paths while leaving their content hashes verifiable."""
    return cache_file(WORKSPACE, value)


def clear_device_cache():
    import torch

    device = os.environ.get("MEG_STUDY_DEVICE", "mps")
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()
