"""Replacements for the real model.

They live in an importable module because they run in a separate process.
"""

import time

import soundfile as sf

from stem_splitter.separator import STEM_NAMES


def copy_input(settings, wav_path, output_dir, quality, progress):
    output_dir.mkdir()
    audio, sample_rate = sf.read(wav_path)
    for name in STEM_NAMES:
        sf.write(output_dir / f"{name}.wav", audio, sample_rate, subtype="PCM_24")


def crash(settings, wav_path, output_dir, quality, progress):
    raise RuntimeError("model crashed")


def run_until_stopped(settings, wav_path, output_dir, quality, progress):
    output_dir.mkdir()
    progress.value = 0.25
    (output_dir / "started").touch()
    time.sleep(60)
    (output_dir / "survived").touch()


def write_quality(settings, wav_path, output_dir, quality, progress):
    copy_input(settings, wav_path, output_dir, quality, progress)
    (output_dir / "quality").write_text(quality)
