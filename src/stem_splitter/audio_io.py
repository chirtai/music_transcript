"""Inspect and convert audio files with FFmpeg."""

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from stem_splitter.config import Settings

SAMPLE_RATE = 44100

# FFmpeg demuxer names for mp3, wav, flac, m4a and ogg files. Playlist formats
# are left out because they can make FFmpeg open other files or URLs.
ALLOWED_DEMUXERS = "mp3,wav,flac,mov,ogg"
SAFE_INPUT_OPTIONS = [
    "-protocol_whitelist", "file",
    "-format_whitelist", ALLOWED_DEMUXERS,
]


class AudioError(Exception):
    """The audio file cannot be used. The message is safe to show to the user."""


@dataclass(frozen=True)
class AudioInfo:
    """Basic properties of an audio file."""

    duration_seconds: float
    codec: str
    sample_rate: int
    channels: int


def probe_audio(path: Path) -> AudioInfo:
    """Read the properties of the first audio stream in a file."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", *SAFE_INPUT_OPTIONS,
            "-select_streams", "a:0",
            "-show_entries",
            "format=duration:stream=codec_name,sample_rate,channels",
            "-of", "json", _file_url(path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise AudioError("The file is not a supported audio file.")

    metadata = json.loads(result.stdout)
    if not metadata.get("streams"):
        raise AudioError("The file does not contain any audio.")

    stream = metadata["streams"][0]
    try:
        return AudioInfo(
            duration_seconds=float(metadata["format"]["duration"]),
            codec=stream["codec_name"],
            sample_rate=int(stream["sample_rate"]),
            channels=int(stream["channels"]),
        )
    except (KeyError, ValueError) as error:
        raise AudioError("The audio properties could not be read.") from error


def validate_audio(info: AudioInfo, settings: Settings) -> None:
    """Raise AudioError if the audio is empty or longer than allowed."""
    if info.duration_seconds <= 0:
        raise AudioError("The audio is empty.")
    if info.duration_seconds > settings.max_duration_seconds:
        limit_minutes = settings.max_duration_seconds / 60
        raise AudioError(f"The audio is longer than {limit_minutes:g} minutes.")


def convert_to_wav(source: Path, target: Path) -> None:
    """Convert audio to the 44.1 kHz stereo WAV format the model expects.

    Float samples keep peaks above full scale, which loud MP3 files often have.
    """
    _run_ffmpeg(
        source,
        target,
        ["-ar", str(SAMPLE_RATE), "-ac", "2", "-c:a", "pcm_f32le", "-f", "wav"],
    )


def encode_mp3(source: Path, target: Path, bitrate: str = "320k") -> None:
    """Encode an audio file as MP3."""
    _run_ffmpeg(
        source, target, ["-c:a", "libmp3lame", "-b:a", bitrate, "-f", "mp3"]
    )


def _run_ffmpeg(source: Path, target: Path, output_options: list[str]) -> None:
    # Write to a temporary name so that a failed run never leaves a partial
    # file under the final name.
    partial = target.with_name(target.name + ".part")
    try:
        result = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-v", "error", "-y", *SAFE_INPUT_OPTIONS,
                "-i", _file_url(source),
                "-map", "0:a:0", *output_options, _file_url(partial),
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise AudioError("The audio could not be converted.")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def _file_url(path: Path) -> str:
    # The prefix stops FFmpeg from reading names such as "-x" or "http:a" as
    # options or protocols.
    return f"file:{path}"
