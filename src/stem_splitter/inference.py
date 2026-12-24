"""Run a model over a whole song in overlapping windows."""

import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor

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


class _WindowQueue:
    """Hand out windows to several models that work at the same time."""

    def __init__(self, windows: list[tuple[Change, int]], model_count: int) -> None:
        self._windows = deque(windows)
        # How long each model took for its latest window.
        self._seconds: list[float | None] = [None] * model_count
        self._lock = threading.Lock()

    def take(self, model_index: int) -> tuple[Change, int] | None:
        """Return the next window, or None if the model has to stop."""
        with self._lock:
            if not self._windows or self._would_finish_last(model_index):
                return None
            return self._windows.popleft()

    def _would_finish_last(self, model_index: int) -> bool:
        # A slow model must not start a window when the first model can finish
        # all of the remaining ones sooner, because everything would wait for it.
        first, own = self._seconds[0], self._seconds[model_index]
        if model_index == 0 or first is None or own is None:
            return False
        return len(self._windows) * first < own

    def record_time(self, model_index: int, seconds: float) -> None:
        with self._lock:
            self._seconds[model_index] = seconds

    def clear(self) -> None:
        """Make all models stop after their current window."""
        with self._lock:
            self._windows.clear()


def run_model(
    models: Sequence[WindowFunction],
    audio: torch.Tensor,
    chunk: int,
    overlap: int,
    passes: int,
    on_progress: Callable[[float], None],
    on_ready: Callable[[int, torch.Tensor], None] | None = None,
) -> torch.Tensor:
    """Separate audio [2, samples] into [stems, 2, samples].

    `models` are copies of one model, for example on the GPU and on the CPU. They
    share the windows and run at the same time. The fastest one must be first.
    `chunk` is the window length in samples and `overlap` is how many windows
    cover each sample. `on_progress` receives the finished fraction. `on_ready`
    receives each part of the result as soon as it is final, in order and with
    the position of its first sample.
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

    # All passes over one place come before the next place, so that the start of
    # the song is ready early.
    windows = [(change, start) for start in starts for change in PASS_CHANGES[:passes]]
    queue = _WindowQueue(windows, len(models))
    result_lock = threading.Lock()
    total = None
    finished = 0
    unfinished_windows = Counter(start for _, start in windows)
    inside = slice(left, left + length)
    ready_end = left

    def average(part: slice) -> torch.Tensor:
        return total[..., part] / (weights[part] * passes)

    def report_ready_part() -> None:
        nonlocal ready_end
        # Windows do not always finish in order when there are several models.
        # Nothing after the start of an unfinished window is final.
        end = min(+unfinished_windows, default=inside.stop)
        end = min(end, inside.stop)
        if end > ready_end:
            on_ready(ready_end - left, average(slice(ready_end, end)))
            ready_end = end

    def work(model_index: int) -> None:
        nonlocal total, finished
        try:
            while (window := queue.take(model_index)) is not None:
                change, start = window
                began = time.perf_counter()
                stems = change(models[model_index](change(padded[:, start : start + chunk])))
                queue.record_time(model_index, time.perf_counter() - began)
                with result_lock:
                    if total is None:
                        total = torch.zeros(*stems.shape[:-1], padded.shape[-1])
                    total[..., start : start + chunk] += stems * fade
                    finished += 1
                    unfinished_windows[start] -= 1
                    if on_ready is not None:
                        report_ready_part()
                    on_progress(finished / len(windows))
        except BaseException:
            queue.clear()
            raise

    with ThreadPoolExecutor(max_workers=len(models)) as executor:
        futures = [executor.submit(work, index) for index in range(len(models))]
    for future in futures:
        future.result()

    return average(inside)
