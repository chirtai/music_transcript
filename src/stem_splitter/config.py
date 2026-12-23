"""Application settings."""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Quality(StrEnum):
    """How much processing time to spend on a song."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass(frozen=True)
class QualityPreset:
    """How the models are run for one quality level."""

    # Separate the vocals with HyperACE first, then the rest with SW.
    uses_hyperace: bool
    # How many windows cover each moment of the song.
    overlap: int
    # How many variants of the song are separated and averaged.
    passes: int


QUALITY_PRESETS = {
    Quality.LOW: QualityPreset(uses_hyperace=False, overlap=4, passes=1),
    Quality.MEDIUM: QualityPreset(uses_hyperace=True, overlap=4, passes=1),
    Quality.HIGH: QualityPreset(uses_hyperace=True, overlap=4, passes=3),
}

# Window lengths in samples at 44.1 kHz: 13.35 and 21.8 seconds.
SW_CHUNK = 588_800
HYPERACE_CHUNK = 960_000


@dataclass(frozen=True)
class ModelFile:
    """A file to download, with the checksum it must have."""

    filename: str
    url: str
    sha256: str


_SW_URL = (
    "https://github.com/nomadkaraoke/python-audio-separator/releases/download/"
    "model-configs"
)
SW_CONFIG = ModelFile(
    "BS-Roformer-SW.yaml",
    f"{_SW_URL}/BS-Roformer-SW.yaml",
    "b558996f1e25eb48798bd6502505a5de94c4f966d6edfb1a0420f06cc40b501a",
)
SW_WEIGHTS = ModelFile(
    "BS-Roformer-SW.ckpt",
    f"{_SW_URL}/BS-Roformer-SW.ckpt",
    "24e7d35ee9c64415673d3fd33e06a67cac2c103c5df6267ba1576459c775916e",
)

# The commit is fixed because the network code of this model is executed.
_HYPERACE_URL = (
    "https://huggingface.co/pcunwa/BS-Roformer-HyperACE/resolve/"
    "5b1f8283125d5e4a3614d0e3635a636e09c84059/v2_voc"
)
HYPERACE_CODE = ModelFile(
    "hyperace_v2_voc.py",
    f"{_HYPERACE_URL}/bs_roformer.py",
    "48571e20d70ea8f245cffc6afbfa279f62042e7ba16fbaa3fe43dd2cbc25e1db",
)
HYPERACE_CONFIG = ModelFile(
    "hyperace_v2_voc.yaml",
    f"{_HYPERACE_URL}/config.yaml",
    "033e57abee226a480ef410e0631b9fe00e8b7bc9a3bb5fe55659d0b43a238701",
)
HYPERACE_WEIGHTS = ModelFile(
    "bs_roformer_voc_hyperacev2.ckpt",
    f"{_HYPERACE_URL}/bs_roformer_voc_hyperacev2.ckpt",
    "54cf516f621f2f460bf660ed137e244b8931bf7a2ce85ddceecff816dbc4d668",
)


@dataclass(frozen=True)
class Settings:
    """Paths, model name and limits used by the application."""

    model_dir: Path = PROJECT_ROOT / "models"
    jobs_dir: Path = PROJECT_ROOT / "data" / "jobs"
    model_filename: str = "BS-Roformer-SW.ckpt"
    max_upload_bytes: int = 200 * 1024 * 1024
    max_duration_seconds: float = 15 * 60
    silence_threshold_dbfs: float = -60.0
    max_job_age_seconds: float = 24 * 60 * 60
