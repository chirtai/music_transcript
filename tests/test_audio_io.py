import subprocess

import numpy as np
import pytest
import soundfile as sf

from stem_splitter.audio_io import (
    AudioError,
    AudioInfo,
    convert_to_wav,
    encode_mp3,
    probe_audio,
    validate_audio,
)
from stem_splitter.config import Settings


@pytest.mark.parametrize("extension", ["mp3", "wav", "flac", "m4a", "ogg"])
def test_supported_formats_convert_to_model_input(make_tone, tmp_path, extension):
    source = make_tone(f"tone.{extension}", seconds=2, rate=48000)
    target = tmp_path / "converted.wav"

    assert probe_audio(source).duration_seconds == pytest.approx(2, abs=0.1)
    convert_to_wav(source, target)

    info = probe_audio(target)
    assert (info.codec, info.sample_rate, info.channels) == ("pcm_f32le", 44100, 2)
    assert info.duration_seconds == pytest.approx(2, abs=0.1)


def test_format_is_detected_from_content_not_extension(make_tone, tmp_path):
    disguised = make_tone("tone.mp3").rename(tmp_path / "tone.txt")
    assert probe_audio(disguised).codec == "mp3"


@pytest.mark.parametrize("content", [b"", b"this is not audio" * 100])
def test_probe_rejects_non_audio(tmp_path, content):
    path = tmp_path / "fake.mp3"
    path.write_bytes(content)
    with pytest.raises(AudioError):
        probe_audio(path)


def test_probe_rejects_playlist_that_points_to_another_file(make_tone, tmp_path):
    tone = make_tone()
    playlist = tmp_path / "list.mp3"
    playlist.write_text(f"ffconcat version 1.0\nfile '{tone.name}'\n")
    with pytest.raises(AudioError):
        probe_audio(playlist)


def test_probe_rejects_file_without_audio_stream(tmp_path):
    video = tmp_path / "silent.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi",
            "-i", "color=size=64x64:duration=0.2", "-c:v", "mpeg4", str(video),
        ],
        check=True,
    )
    with pytest.raises(AudioError, match="does not contain any audio"):
        probe_audio(video)


def test_encode_mp3(make_tone, tmp_path):
    target = tmp_path / "result.mp3"
    encode_mp3(make_tone(seconds=2), target)
    info = probe_audio(target)
    assert info.codec == "mp3"
    assert info.duration_seconds == pytest.approx(2, abs=0.1)


def test_unusual_file_name_is_not_read_as_an_option(make_tone, tmp_path):
    source = make_tone("-y http:song's ; name.wav")
    target = tmp_path / "converted.wav"
    convert_to_wav(source, target)
    assert target.exists()


def test_conversion_keeps_peaks_above_full_scale(tmp_path):
    source = tmp_path / "loud.wav"
    sf.write(source, np.full((4410, 2), 1.5), 44100, subtype="FLOAT")
    target = tmp_path / "converted.wav"
    convert_to_wav(source, target)
    assert sf.read(target)[0].max() == pytest.approx(1.5)


def test_failed_conversion_leaves_no_files(tmp_path):
    source = tmp_path / "broken.mp3"
    source.write_bytes(b"broken")
    target = tmp_path / "converted.wav"
    with pytest.raises(AudioError):
        convert_to_wav(source, target)
    assert list(tmp_path.iterdir()) == [source]


@pytest.mark.parametrize("duration, is_valid", [(0, False), (900, True), (900.1, False)])
def test_validate_audio_limits(duration, is_valid):
    info = AudioInfo(duration, "mp3", 44100, 2)
    if is_valid:
        validate_audio(info, Settings())
    else:
        with pytest.raises(AudioError):
            validate_audio(info, Settings())
