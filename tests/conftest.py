"""Shared test helpers."""

import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest


@pytest.fixture
def make_tone(tmp_path: Path) -> Callable[..., Path]:
    """Return a function that creates a sine wave file with FFmpeg."""

    def create(name: str = "tone.wav", seconds: float = 1.0, rate: int = 44100) -> Path:
        path = tmp_path / name
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y", "-f", "lavfi",
                "-i", f"sine=frequency=440:duration={seconds}:sample_rate={rate}",
                f"file:{path}",
            ],
            check=True,
        )
        return path

    return create
