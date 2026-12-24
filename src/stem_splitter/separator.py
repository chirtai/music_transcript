"""Separate a song into stems with pretrained models."""

import gc
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import soundfile as sf

from stem_splitter.config import (
    HYPERACE_CHUNK,
    QUALITY_PRESETS,
    SW_CHUNK,
    Quality,
    Settings,
)
from stem_splitter.preview import append_preview

if TYPE_CHECKING:
    import torch

STEM_NAMES = ("vocals", "piano", "guitar", "bass", "drums", "other")

# HyperACE takes this part of the time when both models run, measured on an
# Intel Arc A370M.
HYPERACE_TIME_SHARE = 0.57
# The highest sample value that a 24-bit file can store.
FULL_SCALE = 1 - 2**-23


class SeparationError(Exception):
    """The models did not produce usable stems."""


class StemSeparator:
    """Split WAV files into one WAV file per stem."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def separate(
        self,
        wav_path: Path,
        output_dir: Path,
        quality: Quality,
        use_cpu: bool,
        on_progress: Callable[[float], None],
        preview_dir: Path | None = None,
    ) -> dict[str, Path]:
        """Write the stems of a 44.1 kHz stereo WAV file and return their paths.

        With `use_cpu` the CPU works next to the GPU, if there is one.
        `on_progress` receives the finished fraction of the separation. While the
        last model runs, the finished start of each stem is kept in `preview_dir`.
        """
        # Imported here because PyTorch is slow to load and the web server,
        # which imports this module, does not need it.
        import torch

        samples, sample_rate = sf.read(wav_path, dtype="float32", always_2d=True)
        song = torch.from_numpy(samples.T)

        def write_preview(start: int, part: dict[str, "torch.Tensor"]) -> None:
            end = start + part["other"].shape[-1]
            stems = _complete_stems(song[:, start:end], part)
            # The gain below is not known yet, so loud songs can be louder here.
            append_preview(
                preview_dir, {name: stem.numpy().T for name, stem in stems.items()}
            )

        stems = _complete_stems(
            song,
            self._run_models(
                song, quality, use_cpu, on_progress, write_preview if preview_dir else None
            ),
        )

        # One gain for all stems keeps their balance.
        peak = max(float(stem.abs().max()) for stem in stems.values())
        gain = min(1.0, FULL_SCALE / peak) if peak > 0 else 1.0

        output_dir.mkdir(parents=True, exist_ok=True)
        paths = {}
        for name in STEM_NAMES:
            paths[name] = output_dir / f"{name}.wav"
            sf.write(
                paths[name], (stems[name] * gain).numpy().T, sample_rate, subtype="PCM_24"
            )
        return paths

    def _run_models(
        self,
        song: "torch.Tensor",
        quality: Quality,
        use_cpu: bool,
        on_progress: Callable[[float], None],
        on_ready: Callable[[int, dict[str, "torch.Tensor"]], None] | None,
    ) -> dict[str, "torch.Tensor"]:
        import torch

        from stem_splitter import models
        from stem_splitter.inference import run_model

        preset = QUALITY_PRESETS[quality]
        devices = [models.select_device()]
        if use_cpu and devices[0].type != "cpu":
            devices.append(torch.device("cpu"))

        vocals = None
        sw_input = song
        sw_progress_start = 0.0
        if preset.uses_hyperace:
            hyperace = [models.load_hyperace(self._settings, device) for device in devices]
            vocals = run_model(
                hyperace,
                song,
                HYPERACE_CHUNK,
                preset.overlap,
                preset.passes,
                lambda fraction: on_progress(HYPERACE_TIME_SHARE * fraction),
            )[models.HYPERACE_STEMS.index("vocals")]
            # The GPU has no room for both models.
            del hyperace
            gc.collect()
            if devices[0].type == "xpu":
                torch.xpu.empty_cache()
            sw_input = song - vocals
            sw_progress_start = HYPERACE_TIME_SHARE

        def name_stems(start: int, output: "torch.Tensor") -> dict[str, "torch.Tensor"]:
            stems = dict(zip(models.SW_STEMS, output, strict=True))
            if vocals is not None:
                stems["vocals"] = vocals[:, start : start + output.shape[-1]]
            return stems

        sw = [models.load_sw(self._settings, device) for device in devices]
        output = run_model(
            sw,
            sw_input,
            SW_CHUNK,
            preset.overlap,
            preset.passes,
            lambda fraction: on_progress(
                sw_progress_start + (1 - sw_progress_start) * fraction
            ),
            on_ready and (lambda start, part: on_ready(start, name_stems(start, part))),
        )
        return name_stems(0, output)


def _complete_stems(
    song: "torch.Tensor", stems: dict[str, "torch.Tensor"]
) -> dict[str, "torch.Tensor"]:
    """Replace "other" and check the samples.

    Everything the models did not assign to a stem goes to "other", so the stems
    always add up to the song.
    """
    named = {name: stems[name] for name in STEM_NAMES if name != "other"}
    completed = {**named, "other": song - sum(named.values())}
    if not all(stem.isfinite().all() for stem in completed.values()):
        raise SeparationError("The models returned invalid samples.")
    return completed
