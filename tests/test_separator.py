import librosa
import numpy as np
import pytest
import soundfile as sf

from stem_splitter.config import Settings
from stem_splitter.separator import STEM_NAMES, SeparationError, StemSeparator


class FakeBackend:
    """Return the input scaled by a different factor for each stem."""

    def __init__(self, names):
        self.names = names

    def separate_numpy(self, audio, sample_rate):
        return {name: audio * (i + 1) / 10 for i, name in enumerate(self.names)}


def test_writes_each_stem_to_its_own_file(make_tone, tmp_path):
    source = make_tone()
    # The model uses its own order and capitalisation.
    names = ["Bass", "Drums", "Other", "Vocals", "Guitar", "Piano"]
    paths = StemSeparator(Settings(), FakeBackend(names)).separate(source, tmp_path / "out")

    assert tuple(paths) == STEM_NAMES
    original, rate = sf.read(source, always_2d=True)
    for i, name in enumerate(names):
        samples, stem_rate = sf.read(paths[name.lower()], always_2d=True)
        assert stem_rate == rate
        np.testing.assert_allclose(samples, original * (i + 1) / 10, atol=1e-4)


def test_missing_stem_is_an_error(make_tone, tmp_path):
    separator = StemSeparator(Settings(), FakeBackend(["vocals", "drums"]))
    with pytest.raises(SeparationError, match="bass, guitar, other, piano"):
        separator.separate(make_tone(), tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.slow
def test_real_model_returns_stems_that_add_up_to_the_input(tmp_path):
    # Real music is needed: the model was not trained on synthetic tones, and
    # its stems for a pure sine wave add up to a signal that is 20 % off.
    # librosa downloads this sample song once and then caches it.
    song = librosa.ex("fishin", hq=True)
    excerpt, rate = librosa.load(song, sr=44100, mono=False, offset=40, duration=3)
    source = tmp_path / "song.wav"
    sf.write(source, excerpt.T, rate)
    paths = StemSeparator(Settings()).separate(source, tmp_path / "out")

    original, rate = sf.read(source, always_2d=True)
    stems = [sf.read(path, always_2d=True)[0] for path in paths.values()]
    assert all(stem.shape == (len(original), 2) for stem in stems)
    residual = sum(stems) - original
    assert np.sqrt(np.mean(residual**2)) < 0.1 * np.sqrt(np.mean(original**2))
