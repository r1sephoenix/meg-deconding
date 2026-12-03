"""Measure saturation of word retrieval as the synchronized recording gets longer."""

import argparse
from pathlib import Path

from linguistic_inputs import BIRCH_TRAIN
from meg_context_retrieval import OUT as SHORT, run


OUT = SHORT.parent / 'long_context'
DURATIONS = (4.5, 9, 12, 15, 18, 24, 30)
WINDOWS = {4.5: (-.75, .75)}
for seconds in DURATIONS[1:]:
    steps = (seconds - 3) // 3
    WINDOWS[seconds] = tuple(1.5 * n for n in range(-steps, steps + 1) if n)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held', nargs='+', choices=BIRCH_TRAIN, default=list(BIRCH_TRAIN))
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    run(args.held, WINDOWS, args.output)
