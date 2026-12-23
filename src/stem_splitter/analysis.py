"""Estimate which stems contain sound."""

import math
from pathlib import Path

import numpy as np
import soundfile as sf

BLOCK_FRAMES = 44100


def measure_loudness(path: Path) -> float:
    """Return the RMS level of the loudest one-second block, in dBFS.

    Silence gives negative infinity. The loudest block is used instead of the
    whole file so that an instrument playing only briefly is still noticed.
    """
    loudest_mean_square = 0.0
    for block in sf.blocks(path, blocksize=BLOCK_FRAMES, dtype="float64"):
        loudest_mean_square = max(loudest_mean_square, float(np.mean(block**2)))

    if loudest_mean_square == 0:
        return -math.inf
    return 10 * math.log10(loudest_mean_square)


def detect_present_stems(
    stems: dict[str, Path], threshold_dbfs: float
) -> dict[str, bool]:
    """Tell for each stem whether it is at least as loud as the threshold.

    This is an estimate: sound leaking from another instrument can make an
    absent instrument look present.
    """
    return {
        name: measure_loudness(path) >= threshold_dbfs for name, path in stems.items()
    }
