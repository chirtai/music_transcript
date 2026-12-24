"""Replacements for the real model.

They live in an importable module because they run in a separate process.
"""

import time

import soundfile as sf

from stem_splitter.jobs import PREVIEW_DIR_NAME
from stem_splitter.preview import append_preview
from stem_splitter.separator import STEM_NAMES


def copy_input(settings, wav_path, output_dir, quality, use_cpu, progress):
    output_dir.mkdir()
    audio, sample_rate = sf.read(wav_path)
    for name in STEM_NAMES:
        sf.write(output_dir / f"{name}.wav", audio, sample_rate, subtype="PCM_24")


def crash(settings, wav_path, output_dir, quality, use_cpu, progress):
    raise RuntimeError("model crashed")


def run_until_stopped(settings, wav_path, output_dir, quality, use_cpu, progress):
    output_dir.mkdir()
    progress.value = 0.25
    (output_dir / "started").touch()
    time.sleep(60)
    (output_dir / "survived").touch()


def write_options(settings, wav_path, output_dir, quality, use_cpu, progress):
    copy_input(settings, wav_path, output_dir, quality, use_cpu, progress)
    (output_dir / "options").write_text(f"{quality} {use_cpu}")


def write_first_half(settings, wav_path, output_dir, quality, use_cpu, progress):
    audio, _ = sf.read(wav_path, dtype="float32")
    half = audio[: len(audio) // 2]
    append_preview(output_dir.with_name(PREVIEW_DIR_NAME), dict.fromkeys(STEM_NAMES, half))
    progress.value = 0.5
    time.sleep(60)
