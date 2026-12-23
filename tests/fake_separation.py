"""Replacements for the real model.

They live in an importable module because they run in a separate process.
"""

import shutil
import time

from stem_splitter.separator import STEM_NAMES


def copy_input(settings, wav_path, output_dir):
    output_dir.mkdir()
    for name in STEM_NAMES:
        shutil.copy(wav_path, output_dir / f"{name}.wav")


def crash(settings, wav_path, output_dir):
    raise RuntimeError("model crashed")


def run_until_stopped(settings, wav_path, output_dir):
    output_dir.mkdir()
    (output_dir / "started").touch()
    time.sleep(60)
    (output_dir / "survived").touch()
