"""Run a model over a whole song in overlapping windows."""

from collections.abc import Callable

import torch
import torch.nn.functional as F

# Maps one window [channels, samples] to [stems, channels, samples].
WindowFunction = Callable[[torch.Tensor], torch.Tensor]
Change = Callable[[torch.Tensor], torch.Tensor]


def _keep(audio: torch.Tensor) -> torch.Tensor:
    return audio


def _invert(audio: torch.Tensor) -> torch.Tensor:
    return -audio


def _swap_channels(audio: torch.Tensor) -> torch.Tensor:
    return audio.flip(-2)


# The input of each pass is changed in one of these ways. Every change undoes
# itself, so the same function restores the output. The model makes slightly
# different errors in each pass, and averaging reduces them.
PASS_CHANGES: tuple[Change, ...] = (_keep, _invert, _swap_channels)


def run_model(
    model: WindowFunction,
    audio: torch.Tensor,
    chunk: int,
    overlap: int,
    passes: int,
    on_progress: Callable[[float], None],
) -> torch.Tensor:
    """Separate audio [2, samples] into [stems, 2, samples].

    `chunk` is the window length in samples and `overlap` is how many windows
    cover each sample. `on_progress` receives the finished fraction.
    """
    if not 1 <= passes <= len(PASS_CHANGES):
        raise ValueError(f"passes must be from 1 to {len(PASS_CHANGES)}")

    length = audio.shape[-1]
    step = chunk // overlap
    # With this padding `overlap` windows also cover the start and the end.
    left = chunk - step
    right = left + (-length) % step
    mode = "reflect" if length > right else "constant"
    padded = F.pad(audio[None], (left, right), mode=mode)[0]

    # The model is less accurate near the edges of a window, so they count less.
    fade = torch.hamming_window(chunk, periodic=False)
    starts = range(0, padded.shape[-1] - chunk + 1, step)
    weights = torch.zeros(padded.shape[-1])
    for start in starts:
        weights[start : start + chunk] += fade

    total = None
    finished = 0
    for change in PASS_CHANGES[:passes]:
        for start in starts:
            window = padded[:, start : start + chunk]
            stems = change(model(change(window)))
            if total is None:
                total = torch.zeros(*stems.shape[:-1], padded.shape[-1])
            total[..., start : start + chunk] += stems * fade
            finished += 1
            on_progress(finished / (len(starts) * passes))

    inside = slice(left, left + length)
    return total[..., inside] / (weights[inside] * passes)
