"""Keep the finished start of each stem while the rest is being separated.

Each stem has one file of raw samples that only grows. The separation process
appends to it while the web server reads it.
"""

from pathlib import Path

import numpy as np

CHANNELS = 2
SAMPLE_TYPE = np.dtype("<f4")
FRAME_BYTES = CHANNELS * SAMPLE_TYPE.itemsize


def _path(directory: Path, stem: str) -> Path:
    return directory / f"{stem}.f32"


def append_preview(directory: Path, stems: dict[str, np.ndarray]) -> None:
    """Add the next samples [samples, 2] to the end of each stem."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, samples in stems.items():
        with _path(directory, name).open("ab") as file:
            file.write(samples.astype(SAMPLE_TYPE).tobytes())


def count_preview_samples(directory: Path, stems: tuple[str, ...]) -> int:
    """Return how many samples are ready in all stems."""
    try:
        sizes = [_path(directory, name).stat().st_size for name in stems]
    except FileNotFoundError:
        return 0
    return min(sizes) // FRAME_BYTES


def read_preview(directory: Path, stem: str, start: int, stop: int) -> np.ndarray:
    """Return samples [stop - start, 2] of one stem."""
    samples = np.fromfile(
        _path(directory, stem),
        SAMPLE_TYPE,
        count=(stop - start) * CHANNELS,
        offset=start * FRAME_BYTES,
    )
    return samples.reshape(-1, CHANNELS)
