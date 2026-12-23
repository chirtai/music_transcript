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
        lambda window: torch.stack([window, window / 2]),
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

    stems = run_model(model, audio, 1000, 1, 3, ignore_progress)
    torch.testing.assert_close(torch.stack(seen), torch.stack([audio, -audio, audio.flip(0)]))
    # The swapped pass keeps the right channel, the two others the left one.
    torch.testing.assert_close(stems[0], audio * torch.tensor([[2 / 3], [1 / 3]]))


def test_progress_rises_to_one():
    fractions = []
    run_model(lambda window: window[None], noise(5000), 1000, 4, 2, fractions.append)
    assert fractions == sorted(set(fractions))
    assert fractions[-1] == 1


@pytest.mark.parametrize("passes", [0, 4])
def test_unsupported_number_of_passes_is_an_error(passes):
    with pytest.raises(ValueError):
        run_model(lambda window: window[None], noise(10), 10, 1, passes, ignore_progress)
