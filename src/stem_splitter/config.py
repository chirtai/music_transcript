"""Application settings."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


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
