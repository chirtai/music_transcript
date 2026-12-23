"""Separate a song into stems with a pretrained model."""

import logging
from pathlib import Path
from typing import Protocol

import numpy as np
import soundfile as sf

from stem_splitter.config import Settings

STEM_NAMES = ("vocals", "piano", "guitar", "bass", "drums", "other")


class SeparationError(Exception):
    """The model did not produce the expected stems."""


class SeparationBackend(Protocol):
    """The part of the audio-separator API that this module relies on."""

    def separate_numpy(
        self, audio: np.ndarray, sample_rate: int
    ) -> dict[str, np.ndarray]: ...


class StemSeparator:
    """Split WAV files into one WAV file per stem."""

    def __init__(
        self, settings: Settings, backend: SeparationBackend | None = None
    ) -> None:
        self._settings = settings
        self._backend = backend

    def separate(self, wav_path: Path, output_dir: Path) -> dict[str, Path]:
        """Write the stems of a WAV file and return their paths by stem name."""
        # Loading takes seconds and may download the model, so wait until needed.
        if self._backend is None:
            self._backend = _load_backend(self._settings)

        audio, sample_rate = sf.read(wav_path, dtype="float32", always_2d=True)
        stems = {
            name.lower(): samples
            for name, samples in self._backend.separate_numpy(audio, sample_rate).items()
        }
        missing = set(STEM_NAMES) - stems.keys()
        if missing:
            raise SeparationError(f"Missing stems: {', '.join(sorted(missing))}")

        output_dir.mkdir(parents=True, exist_ok=True)
        paths = {}
        for name in STEM_NAMES:
            paths[name] = output_dir / f"{name}.wav"
            sf.write(paths[name], stems[name], sample_rate, subtype="PCM_16")
        return paths


def _load_backend(settings: Settings) -> SeparationBackend:
    # Imported here because it loads PyTorch, which other modules do not need.
    from audio_separator.separator import Separator

    settings.model_dir.mkdir(parents=True, exist_ok=True)
    separator = Separator(
        model_file_dir=str(settings.model_dir),
        log_level=logging.WARNING,
        # The default of 0.9 lowers loud stems separately, which would change
        # their balance. At 1.0 only stems that would clip are lowered.
        normalization_threshold=1.0,
    )
    # audio-separator downloads the model if needed and verifies its SHA-256.
    separator.load_model(settings.model_filename)
    return separator
