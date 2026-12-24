import librosa
import numpy as np
import pytest
import soundfile as sf
import torch

from stem_splitter import models, separator
from stem_splitter.config import Quality, Settings
from stem_splitter.preview import count_preview_samples, read_preview
from stem_splitter.separator import STEM_NAMES, SeparationError, StemSeparator

# How much of its input each fake SW stem contains.
SW_SHARES = {"bass": 0.1, "drums": 0.2, "vocals": 0.05, "guitar": 0.15, "piano": 0.25, "other": 0.9}
HYPERACE_SHARE = 0.4


@pytest.fixture
def calls(monkeypatch):
    """Replace both models. Return the names of the loaded models and windows."""
    calls = []

    def fake_loader(name, shares):
        def load(settings, device):
            calls.append(f"load {name}")

            def model(window):
                calls.append(name)
                return torch.stack([window * share for share in shares])

            return model

        return load

    sw_shares = [SW_SHARES[name] for name in models.SW_STEMS]
    monkeypatch.setattr(models, "load_sw", fake_loader("sw", sw_shares))
    monkeypatch.setattr(models, "load_hyperace", fake_loader("hyperace", [HYPERACE_SHARE]))
    return calls


@pytest.fixture
def make_song(tmp_path):
    def create(peak=0.5):
        noise = np.random.default_rng(0).uniform(-peak, peak, (4410, 2))
        path = tmp_path / "song.wav"
        sf.write(path, noise, 44100, subtype="FLOAT")
        return path

    return create


def separate(song, tmp_path, quality, use_cpu=False):
    fractions = []
    paths = StemSeparator(Settings()).separate(
        song, tmp_path / "out", quality, use_cpu, fractions.append
    )
    assert tuple(paths) == STEM_NAMES
    stems = {name: sf.read(path, always_2d=True)[0] for name, path in paths.items()}
    return stems, fractions


def test_low_quality_uses_only_sw(calls, make_song, tmp_path):
    song = make_song()
    stems, _ = separate(song, tmp_path, Quality.LOW)
    assert calls == ["load sw"] + ["sw"] * 4
    original = sf.read(song)[0]
    np.testing.assert_allclose(stems["vocals"], original * SW_SHARES["vocals"], atol=1e-6)


@pytest.mark.parametrize("quality, passes", [(Quality.MEDIUM, 1), (Quality.HIGH, 3)])
def test_higher_quality_runs_sw_on_the_song_without_vocals(
    calls, make_song, tmp_path, quality, passes
):
    song = make_song()
    stems, _ = separate(song, tmp_path, quality)
    windows = 4 * passes
    assert calls == ["load hyperace"] + ["hyperace"] * windows + ["load sw"] + ["sw"] * windows
    original = sf.read(song)[0]
    np.testing.assert_allclose(stems["vocals"], original * HYPERACE_SHARE, atol=1e-6)
    rest = original * (1 - HYPERACE_SHARE)
    np.testing.assert_allclose(stems["piano"], rest * SW_SHARES["piano"], atol=1e-6)


@pytest.mark.parametrize("quality", Quality)
def test_stems_add_up_to_the_song(calls, make_song, tmp_path, quality):
    song = make_song()
    stems, _ = separate(song, tmp_path, quality)
    np.testing.assert_allclose(sum(stems.values()), sf.read(song)[0], atol=1e-6)


@pytest.mark.parametrize(
    "gpu, use_cpu, expected",
    [("xpu", False, ["xpu"]), ("xpu", True, ["xpu", "cpu"]), ("cpu", True, ["cpu"])],
)
def test_cpu_works_next_to_the_gpu_only_if_wanted(
    calls, monkeypatch, make_song, tmp_path, gpu, use_cpu, expected
):
    devices = {"load_hyperace": [], "load_sw": []}
    for name, used in devices.items():
        load = getattr(models, name)

        def record(settings, device, load=load, used=used):
            used.append(device.type)
            return load(settings, device)

        monkeypatch.setattr(models, name, record)
    monkeypatch.setattr(models, "select_device", lambda: torch.device(gpu))

    song = make_song()
    stems, fractions = separate(song, tmp_path, Quality.MEDIUM, use_cpu)
    assert devices == {"load_hyperace": expected, "load_sw": expected}
    np.testing.assert_allclose(sum(stems.values()), sf.read(song)[0], atol=1e-6)
    assert fractions == sorted(set(fractions))


def test_progress_rises_to_one(calls, make_song, tmp_path):
    _, fractions = separate(make_song(), tmp_path, Quality.MEDIUM)
    assert fractions == sorted(set(fractions))
    assert fractions[-1] == pytest.approx(1)


def test_loud_stems_are_lowered_together(calls, make_song, tmp_path):
    song = make_song(peak=5)
    stems, _ = separate(song, tmp_path, Quality.LOW)
    assert max(np.abs(stem).max() for stem in stems.values()) == pytest.approx(1, abs=1e-5)
    original = sf.read(song)[0]
    gain = np.abs(sum(stems.values())).max() / np.abs(original).max()
    assert gain < 1
    for name in ("vocals", "piano", "guitar", "bass", "drums"):
        np.testing.assert_allclose(stems[name], original * SW_SHARES[name] * gain, atol=1e-5)


def test_silence_stays_silent(calls, make_song, tmp_path):
    stems, _ = separate(make_song(peak=0), tmp_path, Quality.MEDIUM)
    assert not any(stem.any() for stem in stems.values())


def test_invalid_samples_are_an_error(calls, monkeypatch, make_song, tmp_path):
    def load_broken_model(settings, device):
        return lambda window: torch.full((6, *window.shape), torch.nan)

    monkeypatch.setattr(models, "load_sw", load_broken_model)
    with pytest.raises(SeparationError):
        separate(make_song(), tmp_path, Quality.LOW)
    assert not (tmp_path / "out").exists()


@pytest.mark.slow
def test_real_models_split_a_short_song(monkeypatch, tmp_path):
    # Shorter windows than in the application keep this test fast.
    monkeypatch.setattr(separator, "HYPERACE_CHUNK", 480 * 512)
    monkeypatch.setattr(separator, "SW_CHUNK", 480 * 512)
    song = librosa.ex("fishin", hq=True)
    excerpt, rate = librosa.load(song, sr=44100, mono=False, offset=40, duration=2)
    source = tmp_path / "song.wav"
    sf.write(source, excerpt.T, rate, subtype="FLOAT")
    stems, _ = separate(source, tmp_path, Quality.MEDIUM)
    assert all(stem.shape == excerpt.T.shape for stem in stems.values())
    np.testing.assert_allclose(sum(stems.values()), excerpt.T, atol=1e-5)
    # This part of the song has singing and drums.
    level = {name: np.sqrt(np.mean(stem**2)) for name, stem in stems.items()}
    assert min(level["vocals"], level["drums"]) > 0.01


@pytest.mark.parametrize("quality", Quality)
def test_preview_has_the_same_samples_as_the_stems(calls, make_song, tmp_path, quality):
    StemSeparator(Settings()).separate(
        make_song(), tmp_path / "out", quality, False, lambda fraction: None, tmp_path / "preview"
    )
    for name in STEM_NAMES:
        stem = sf.read(tmp_path / "out" / f"{name}.wav")[0]
        preview = read_preview(tmp_path / "preview", name, 0, len(stem))
        np.testing.assert_allclose(preview, stem, atol=1e-6)


def test_preview_grows_only_while_the_last_model_runs(calls, monkeypatch, make_song, tmp_path):
    monkeypatch.setattr(separator, "HYPERACE_CHUNK", 800)
    monkeypatch.setattr(separator, "SW_CHUNK", 800)
    ready = []

    def record(fraction):
        ready.append((fraction, count_preview_samples(tmp_path / "preview", STEM_NAMES)))

    StemSeparator(Settings()).separate(
        make_song(), tmp_path / "out", Quality.MEDIUM, False, record, tmp_path / "preview"
    )
    first_model = [count for fraction, count in ready if fraction <= separator.HYPERACE_TIME_SHARE]
    last_model = [count for fraction, count in ready if fraction > separator.HYPERACE_TIME_SHARE]
    assert set(first_model) == {0}
    assert last_model == sorted(last_model)
    assert 0 < last_model[len(last_model) // 2] < last_model[-1] == 4410
