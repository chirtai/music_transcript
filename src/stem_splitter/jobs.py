"""Queue separation jobs and run them one at a time."""

import logging
import multiprocessing
import shutil
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Protocol

import numpy as np
import soundfile as sf

from stem_splitter.analysis import detect_present_stems
from stem_splitter.audio_io import AudioError, convert_to_wav, probe_audio, validate_audio
from stem_splitter.config import Quality, Settings
from stem_splitter.preview import count_preview_samples, read_preview
from stem_splitter.separator import STEM_NAMES, StemSeparator

logger = logging.getLogger(__name__)

CANCEL_CHECK_SECONDS = 0.2
# Directory next to the stems with the part that is already separated.
PREVIEW_DIR_NAME = "preview"


class JobStatus(StrEnum):
    QUEUED = "queued"
    CONVERTING = "converting"
    SEPARATING = "separating"
    ANALYZING = "analyzing"
    DONE = "done"
    FAILED = "failed"

    @property
    def is_final(self) -> bool:
        return self in (JobStatus.DONE, JobStatus.FAILED)


@dataclass
class Job:
    """One song to separate, with its progress and results."""

    id: str
    original_name: str
    directory: Path
    quality: Quality = Quality.MEDIUM
    # Whether the CPU works next to the GPU.
    use_cpu: bool = False
    status: JobStatus = JobStatus.QUEUED
    error: str | None = None
    present_stems: dict[str, bool] = field(default_factory=dict)
    started_at: float | None = None
    finished_at: float | None = None
    # Finished fraction of the separation, which takes almost all of the time.
    progress: float = 0.0
    # Length of the song at 44.1 kHz, or 0 until it was converted.
    total_samples: int = 0
    separation_started_at: float | None = None
    expected_separation_end: float | None = None
    cancelled: threading.Event = field(default_factory=threading.Event, repr=False)

    @property
    def source_path(self) -> Path:
        return self.directory / "source"

    @property
    def stems_dir(self) -> Path:
        return self.directory / "stems"

    @property
    def preview_dir(self) -> Path:
        return self.directory / PREVIEW_DIR_NAME

    @property
    def has_final_stems(self) -> bool:
        return self.status in (JobStatus.ANALYZING, JobStatus.DONE)

    @property
    def ready_samples(self) -> int:
        """How many samples from the start can already be played."""
        if self.has_final_stems:
            return self.total_samples
        if self.status is not JobStatus.SEPARATING:
            return 0
        return count_preview_samples(self.preview_dir, STEM_NAMES)

    def read_samples(self, stem: str, start: int, stop: int) -> np.ndarray:
        """Return samples [stop - start, 2] of a stem. They must be ready."""
        if not self.has_final_stems:
            return read_preview(self.preview_dir, stem, start, stop)
        samples, _ = sf.read(
            self.stem_path(stem), start=start, stop=stop, dtype="float32", always_2d=True
        )
        return samples

    @property
    def elapsed_seconds(self) -> float:
        """Processing time so far, not counting time spent in the queue."""
        if self.started_at is None:
            return 0.0
        end = time.monotonic() if self.finished_at is None else self.finished_at
        return end - self.started_at

    @property
    def remaining_seconds(self) -> float | None:
        """Estimated time until the separation ends, or None if unknown."""
        if (
            self.status is not JobStatus.SEPARATING
            or self.expected_separation_end is None
        ):
            return None
        return max(0.0, self.expected_separation_end - time.monotonic())

    def record_progress(self, fraction: float) -> None:
        """Update the progress and the estimated end of the separation."""
        # The estimate changes only when a window is finished. Otherwise it
        # would grow while waiting for the next one.
        if fraction <= self.progress or self.separation_started_at is None:
            return
        now = time.monotonic()
        seconds_per_fraction = (now - self.separation_started_at) / fraction
        self.expected_separation_end = now + seconds_per_fraction * (1 - fraction)
        self.progress = fraction

    def stem_path(self, stem: str) -> Path:
        return self.stems_dir / f"{stem}.wav"


class JobCancelled(Exception):
    """The job was deleted while it was running."""


class SharedProgress(Protocol):
    """A number in memory that is shared between two processes."""

    value: float


SeparateFunction = Callable[
    [Settings, Path, Path, Quality, bool, SharedProgress], None
]


def separate_song(
    settings: Settings,
    wav_path: Path,
    output_dir: Path,
    quality: Quality,
    use_cpu: bool,
    progress: SharedProgress,
) -> None:
    """Load the models and separate one song. Runs in its own process."""

    def report(fraction: float) -> None:
        progress.value = fraction

    StemSeparator(settings).separate(
        wav_path,
        output_dir,
        quality,
        use_cpu,
        report,
        output_dir.with_name(PREVIEW_DIR_NAME),
    )


class JobManager:
    """Keep jobs in memory and process them one by one in the background."""

    def __init__(
        self, settings: Settings, separate: SeparateFunction = separate_song
    ) -> None:
        self._settings = settings
        self._separate = separate
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        # One worker, because the GPU has no room for two separations.
        self._executor = ThreadPoolExecutor(max_workers=1)

    def submit(
        self,
        upload_path: Path,
        original_name: str,
        quality: Quality = Quality.MEDIUM,
        use_cpu: bool = False,
    ) -> Job:
        """Take over an uploaded file and queue it. Raise AudioError if invalid."""
        validate_audio(probe_audio(upload_path), self._settings)

        job_id = uuid.uuid4().hex
        job = Job(
            job_id, original_name, self._settings.jobs_dir / job_id, quality, use_cpu
        )
        job.directory.mkdir(parents=True)
        shutil.move(upload_path, job.source_path)
        with self._lock:
            self._jobs[job_id] = job
        self._executor.submit(self._run, job)
        return job

    def get(self, job_id: str) -> Job | None:
        """Return a job, or None if it does not exist."""
        with self._lock:
            return self._jobs.get(job_id)

    def delete(self, job_id: str) -> bool:
        """Stop a job if needed and remove its files. Return False if unknown."""
        with self._lock:
            job = self._jobs.pop(job_id, None)
            if job is None:
                return False
            job.cancelled.set()
            is_running = not (job.status.is_final or job.status is JobStatus.QUEUED)
        # While a job runs, the worker still writes to the directory, so the
        # worker removes it after stopping.
        if not is_running:
            shutil.rmtree(job.directory, ignore_errors=True)
        return True

    def close(self) -> None:
        """Stop the running job and drop all queued jobs."""
        with self._lock:
            job_ids = list(self._jobs)
            unfinished = [i for i in job_ids if not self._jobs[i].status.is_final]
        for job_id in unfinished:
            self.delete(job_id)
        self._executor.shutdown()

    def _run(self, job: Job) -> None:
        try:
            self._process(job)
        except JobCancelled:
            pass
        except AudioError as error:
            self._finish(job, JobStatus.FAILED, str(error))
        except Exception:
            logger.exception("Job %s failed", job.id)
            self._finish(job, JobStatus.FAILED, "The song could not be separated.")
        else:
            self._finish(job, JobStatus.DONE)

        if job.cancelled.is_set():
            shutil.rmtree(job.directory, ignore_errors=True)

    def _process(self, job: Job) -> None:
        self._advance(job, JobStatus.CONVERTING)
        wav_path = job.directory / "input.wav"
        convert_to_wav(job.source_path, wav_path)
        job.total_samples = sf.info(wav_path).frames

        self._advance(job, JobStatus.SEPARATING)
        self._separate_in_process(job, wav_path)

        self._advance(job, JobStatus.ANALYZING)
        stems = {name: job.stem_path(name) for name in STEM_NAMES}
        job.present_stems = detect_present_stems(
            stems, self._settings.silence_threshold_dbfs
        )
        wav_path.unlink()
        job.source_path.unlink()
        shutil.rmtree(job.preview_dir, ignore_errors=True)

    def _separate_in_process(self, job: Job, wav_path: Path) -> None:
        # A running model cannot be interrupted inside a thread, but a process
        # can be stopped at any time. "spawn" is used because forking a process
        # that has several threads can deadlock.
        context = multiprocessing.get_context("spawn")
        # Without a lock, because a process stopped while holding the lock would
        # block this thread forever. Only one process writes the number.
        progress = context.Value("d", 0.0, lock=False)
        process = context.Process(
            target=self._separate,
            args=(
                self._settings,
                wav_path,
                job.stems_dir,
                job.quality,
                job.use_cpu,
                progress,
            ),
            daemon=True,
        )
        job.separation_started_at = time.monotonic()
        process.start()
        while process.is_alive():
            if job.cancelled.wait(CANCEL_CHECK_SECONDS):
                process.kill()
                process.join()
                raise JobCancelled
            job.record_progress(progress.value)
        process.join()
        if process.exitcode != 0:
            raise RuntimeError(f"Separation process exited with {process.exitcode}")
        job.record_progress(1.0)

    def _advance(self, job: Job, status: JobStatus) -> None:
        with self._lock:
            if job.cancelled.is_set():
                raise JobCancelled
            job.status = status
            if job.started_at is None:
                job.started_at = time.monotonic()

    def _finish(self, job: Job, status: JobStatus, error: str | None = None) -> None:
        with self._lock:
            job.error = error
            job.finished_at = time.monotonic()
            job.status = status


def cleanup_old_jobs(settings: Settings) -> None:
    """Remove files left by earlier runs once they are old enough."""
    if not settings.jobs_dir.exists():
        return
    oldest_allowed = time.time() - settings.max_job_age_seconds
    for path in settings.jobs_dir.iterdir():
        if path.stat().st_mtime >= oldest_allowed:
            continue
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)
