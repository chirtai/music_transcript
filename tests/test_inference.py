import threading
import time

import pytest
import torch

from stem_splitter.inference import run_model


def noise(samples):
    return torch.randn(2, samples, generator=torch.Generator().manual_seed(0))


def ignore_progress(fraction):
    pass


@pytest.mark.parametrize("samples", [1, 500, 8000, 100_003])
@pytest.mark.parametrize("overlap, passes", [(1, 1), (4, 1), (4, 3)])
def test_windows_are_joined_without_changing_the_signal(samples, overlap, passes):
    audio = noise(samples)
    stems = run_model(
        [lambda window: torch.stack([window, window / 2])],
        audio, 8000, overlap, passes, ignore_progress,
    )
    assert stems.shape == (2, 2, samples)
    torch.testing.assert_close(stems[0], audio, atol=1e-5, rtol=0)
    torch.testing.assert_close(stems[1], audio / 2, atol=1e-5, rtol=0)


def test_each_pass_changes_the_input_and_restores_the_output():
    audio = noise(1000)
    seen = []

    def model(window):
        seen.append(window.clone())
        # Only the left channel is kept, so a swap that is not undone shows.
        return torch.stack([window * torch.tensor([[1.0], [0.0]])])

    stems = run_model([model], audio, 1000, 1, 3, ignore_progress)
    torch.testing.assert_close(torch.stack(seen), torch.stack([audio, -audio, audio.flip(0)]))
    # The swapped pass keeps the right channel, the two others the left one.
    torch.testing.assert_close(stems[0], audio * torch.tensor([[2 / 3], [1 / 3]]))


def test_progress_rises_to_one():
    fractions = []
    run_model([lambda window: window[None]], noise(5000), 1000, 4, 2, fractions.append)
    assert fractions == sorted(set(fractions))
    assert fractions[-1] == 1


@pytest.mark.parametrize("passes", [0, 4])
def test_unsupported_number_of_passes_is_an_error(passes):
    with pytest.raises(ValueError):
        run_model([lambda window: window[None]], noise(10), 10, 1, passes, ignore_progress)


def test_two_models_share_the_windows_and_give_the_same_result():
    audio = noise(20_000)
    windows = []

    def make_model(name):
        def model(window):
            windows.append((name, window.sum().item()))
            time.sleep(0.005)
            return window[None]

        return model

    alone = run_model([make_model("alone")], audio, 1000, 4, 1, ignore_progress)
    expected = sorted(total for _, total in windows)
    windows.clear()

    fractions = []
    models = [make_model("first"), make_model("second")]
    together = run_model(models, audio, 1000, 4, 1, fractions.append)
    torch.testing.assert_close(together, alone, atol=1e-5, rtol=0)
    assert sorted(total for _, total in windows) == expected
    assert {name for name, _ in windows} == {"first", "second"}
    assert fractions == sorted(set(fractions))
    assert fractions[-1] == 1


def test_slow_model_does_not_delay_the_end():
    finished = []

    def make_model(name, seconds):
        def model(window):
            time.sleep(seconds)
            finished.append(name)
            return window[None]

        return model

    models = [make_model("fast", 0.02), make_model("slow", 0.2)]
    run_model(models, noise(30_000), 1000, 1, 1, ignore_progress)
    assert len(finished) == 30
    assert "slow" in finished
    assert finished[-1] == "fast"


@pytest.mark.parametrize("broken_index", [0, 1])
def test_error_in_one_model_stops_all(broken_index):
    has_failed = threading.Event()
    windows_after_error = []

    def broken(window):
        has_failed.set()
        raise RuntimeError("model crashed")

    def working(window):
        assert has_failed.wait(5)
        time.sleep(0.05)
        windows_after_error.append(window)
        return window[None]

    models = [working, working]
    models[broken_index] = broken
    with pytest.raises(RuntimeError, match="model crashed"):
        run_model(models, noise(50_000), 1000, 1, 1, ignore_progress)
    assert len(windows_after_error) <= 1


@pytest.mark.parametrize("samples", [1, 500, 8000, 30_001])
@pytest.mark.parametrize("passes, model_count", [(1, 1), (3, 1), (3, 2)])
def test_ready_parts_join_to_the_result(samples, passes, model_count):
    def model(window):
        # Makes two models finish their windows out of order.
        time.sleep(0.002 * float(window.abs().max() % 0.1 > 0.05))
        return torch.stack([window, window**2])

    parts = []

    def on_ready(start, part):
        assert start == sum(earlier.shape[-1] for earlier in parts)
        parts.append(part.clone())

    stems = run_model(
        [model] * model_count, noise(samples), 2000, 4, passes, ignore_progress, on_ready
    )
    # Equal, not only close: a part must not change after it was reported.
    assert torch.equal(torch.cat(parts, dim=-1), stems)


@pytest.mark.parametrize("passes", [1, 3])
def test_start_is_ready_as_soon_as_its_windows_are_finished(passes):
    window_count = 0
    ready = []

    def model(window):
        nonlocal window_count
        window_count += 1
        return window[None]

    run_model(
        [model], noise(100_000), 4000, 4, passes, ignore_progress,
        lambda start, part: ready.append((window_count, part.shape[-1])),
    )
    # Four windows cover each sample, then every window completes one step.
    assert ready[:3] == [(4 * passes, 1000), (5 * passes, 1000), (6 * passes, 1000)]


def test_part_after_an_unfinished_window_is_not_ready():
    slow_has_started = threading.Event()
    others_are_finished = threading.Event()
    fast_windows = []
    ready = []
    ready_before_the_end = None

    def fast(window):
        nonlocal ready_before_the_end
        # The fast model has the first window, so the slow one gets the second.
        assert slow_has_started.wait(5)
        fast_windows.append(window)
        if len(fast_windows) == 9:
            ready_before_the_end = sum(ready)
            others_are_finished.set()
        return window[None]

    def slow(window):
        slow_has_started.set()
        assert others_are_finished.wait(5)
        return window[None]

    run_model(
        [fast, slow], noise(10_000), 1000, 1, 1, ignore_progress,
        lambda start, part: ready.append(part.shape[-1]),
    )
    assert ready_before_the_end == 1000
    assert sum(ready) == 10_000
