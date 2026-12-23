import math

import numpy as np
import pytest
import soundfile as sf

from stem_splitter.analysis import detect_present_stems, measure_loudness

RATE = 44100


@pytest.fixture
def write_wav(tmp_path):
    def write(name, samples):
        path = tmp_path / f"{name}.wav"
        sf.write(path, samples, RATE, subtype="PCM_16")
        return path

    return write


def sine(amplitude, seconds):
    return amplitude * np.sin(2 * np.pi * 440 * np.arange(int(RATE * seconds)) / RATE)


def test_loudness_of_sine_wave(write_wav):
    # The RMS of a sine wave is its amplitude divided by the square root of 2.
    expected = 20 * math.log10(0.5 / math.sqrt(2))
    assert measure_loudness(write_wav("sine", sine(0.5, 2))) == pytest.approx(expected, abs=0.01)


def test_silence_has_no_loudness(write_wav):
    assert measure_loudness(write_wav("silence", np.zeros(RATE))) == -math.inf


def test_short_part_in_long_silence_is_noticed(write_wav):
    samples = np.concatenate([np.zeros(RATE * 60), sine(0.5, 1)])
    assert measure_loudness(write_wav("brief", samples)) == pytest.approx(-9.03, abs=0.01)


def test_detect_present_stems(write_wav):
    stems = {
        "vocals": write_wav("vocals", sine(0.5, 1)),
        "guitar": write_wav("guitar", sine(0.0005, 1)),  # about -69 dBFS
        "piano": write_wav("piano", np.zeros(RATE)),
    }
    assert detect_present_stems(stems, threshold_dbfs=-60) == {
        "vocals": True, "guitar": False, "piano": False,
    }
