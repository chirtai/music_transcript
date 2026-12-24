import hashlib

import librosa
import pytest
import torch
from torch import nn

from stem_splitter import models
from stem_splitter.config import ModelFile, Settings
from stem_splitter.inference import run_model
from stem_splitter.models import (
    GroupedTransformer,
    MemoryLimits,
    ModelFileError,
    WindowModel,
    fetch_model_file,
    load_hyperace,
    load_sw,
    select_device,
)

CPU = torch.device("cpu")
CONTENT = b"weights"


@pytest.fixture
def model_file(tmp_path):
    source = tmp_path / "published"
    source.write_bytes(CONTENT)
    return ModelFile("model.bin", source.as_uri(), hashlib.sha256(CONTENT).hexdigest())


def test_missing_file_is_downloaded_once(model_file, tmp_path):
    directory = tmp_path / "models"
    path = fetch_model_file(model_file, directory)
    assert path.read_bytes() == CONTENT
    (tmp_path / "published").unlink()
    assert fetch_model_file(model_file, directory) == path


def test_download_with_wrong_checksum_is_not_kept(model_file, tmp_path):
    (tmp_path / "published").write_bytes(b"something else")
    with pytest.raises(ModelFileError):
        fetch_model_file(model_file, tmp_path / "models")
    assert not list((tmp_path / "models").iterdir())


def test_existing_file_with_wrong_checksum_is_rejected(model_file, tmp_path):
    (tmp_path / "model.bin").write_bytes(b"something else")
    with pytest.raises(ModelFileError):
        fetch_model_file(model_file, tmp_path)


def test_changed_hyperace_code_is_not_run(tmp_path):
    (tmp_path / models.HYPERACE_CODE.filename).write_text("raise SystemExit('code ran')")
    with pytest.raises(ModelFileError):
        load_hyperace(Settings(model_dir=tmp_path), CPU)


def test_missing_gpu_selects_the_cpu_with_a_warning(monkeypatch, caplog):
    monkeypatch.setattr(torch.xpu, "is_available", lambda: False)
    assert select_device() == CPU
    assert "No supported GPU" in caplog.text


class Transformer(nn.Module):
    """Has the structure that GroupedTransformer reads, and records its calls."""

    def __init__(self):
        super().__init__()
        attention = nn.Linear(4, 4)
        attention.heads = 2
        self.layers = nn.ModuleList([nn.ModuleList([attention])])
        self.group_sizes = []

    def forward(self, x):
        self.group_sizes.append(len(x))
        return self.layers[0][0](x)


@pytest.mark.parametrize("keep_layers_in_ram", [False, True])
def test_groups_respect_the_budget_and_do_not_change_the_result(keep_layers_in_ram):
    transformer = Transformer()
    limits = MemoryLimits()
    limits.keep_layers_in_ram = keep_layers_in_ram
    x = torch.randn(7, 5, 4)
    expected = transformer(x)
    transformer.group_sizes.clear()

    limits.attention_budget = 3 * 2 * 5**2
    torch.testing.assert_close(GroupedTransformer(transformer, limits, True)(x), expected)
    assert transformer.group_sizes == [3, 3, 1]


class FullGpu(nn.Module):
    """Run out of memory a number of times, then return the input."""

    def __init__(self, failures):
        super().__init__()
        self.failures = failures

    def forward(self, x):
        if self.failures:
            self.failures -= 1
            raise torch.OutOfMemoryError
        return x


def test_full_gpu_lowers_memory_use_step_by_step(caplog):
    window = torch.randn(2, 10)
    limits = MemoryLimits()
    # Three halvings bring the budget below the minimum, then RAM is used.
    result = WindowModel(FullGpu(failures=4), limits, CPU)(window)
    torch.testing.assert_close(result, window[None])
    assert limits.attention_budget == models.INITIAL_ATTENTION_BUDGET / 8
    assert limits.keep_layers_in_ram
    assert "runs on the CPU" not in caplog.text


def test_window_runs_on_the_cpu_when_nothing_else_helps(caplog):
    window = torch.randn(2, 10)
    result = WindowModel(FullGpu(failures=5), MemoryLimits(), CPU)(window)
    torch.testing.assert_close(result, window[None])
    assert "this window runs on the CPU" in caplog.text


@pytest.fixture(scope="module")
def music():
    """Five seconds of real music, [2, samples]."""
    song = librosa.ex("fishin", hq=True)
    audio, _ = librosa.load(song, sr=44100, mono=False, offset=40, duration=5)
    # The networks only return whole STFT steps of 512 samples.
    return torch.from_numpy(audio[:, : audio.shape[1] // 512 * 512])


@pytest.mark.slow
@pytest.mark.parametrize("load, stems", [(load_sw, 6), (load_hyperace, 1)])
def test_gpu_gives_the_same_result_as_the_cpu(load, stems, music):
    if not torch.xpu.is_available():
        pytest.skip("needs an Intel GPU")
    # The song has nearly empty frequency bands. The networks normalise every
    # band, which amplifies rounding errors there so much that even two CPU runs
    # differ by -53 dB after a change of 1e-7. Quiet noise fills these bands.
    noise = torch.randn(music.shape, generator=torch.Generator().manual_seed(0))
    audio = music + 1e-4 * noise
    on_gpu = load(Settings(), torch.device("xpu"))(audio)
    on_cpu = load(Settings(), CPU)(audio)
    assert on_cpu.shape == (stems, *music.shape)
    error = (on_gpu - on_cpu).square().mean()
    ratio_db = 10 * torch.log10(on_cpu.square().mean() / error)
    print(f"signal/error: {ratio_db:.1f} dB")
    assert ratio_db > 60


@pytest.mark.slow
def test_gpu_and_cpu_together_give_the_same_result_as_the_gpu(music):
    if not torch.xpu.is_available():
        pytest.skip("needs an Intel GPU")
    # See the test above for the reason for the noise.
    noise = torch.randn(music.shape, generator=torch.Generator().manual_seed(0))
    audio = music + 1e-4 * noise
    devices = [torch.device("xpu"), CPU]
    networks = [load_sw(Settings(), device) for device in devices]
    used = []

    def track(device, network):
        def model(window):
            used.append(device.type)
            return network(window)

        return model

    together = [track(*pair) for pair in zip(devices, networks)]
    # Shorter windows than in the application keep this test fast.
    alone = run_model(networks[:1], audio, 240 * 512, 4, 1, lambda fraction: None)
    both = run_model(together, audio, 240 * 512, 4, 1, lambda fraction: None)
    assert set(used) == {"xpu", "cpu"}
    error = (both - alone).square().mean()
    assert 10 * torch.log10(alone.square().mean() / error) > 60


@pytest.mark.slow
def test_raw_sw_stems_add_up_to_the_input(music):
    # The model was not trained to do this, so it shows that the network, its
    # weights and the output are put together correctly.
    stems = load_sw(Settings(), select_device())(music)
    residual = stems.sum(0) - music
    assert residual.square().mean().sqrt() < 0.1 * music.square().mean().sqrt()
