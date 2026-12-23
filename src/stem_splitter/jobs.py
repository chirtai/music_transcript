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

from stem_splitter.analysis import detect_present_stems
from stem_splitter.audio_io import AudioError, convert_to_wav, probe_audio, validate_audio
from stem_splitter.config import Quality, Settings
from stem_splitter.separator import STEM_NAMES, StemSeparator

logger = logging.getLogger(__name__)

CANCEL_CHECK_SECONDS = 0.2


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
    status: JobStatus = JobStatus.QUEUED
    error: str | None = None
    present_stems: dict[str, bool] = field(default_factory=dict)
    started_at: float | None = None
    finished_at: float | None = None
    cancelled: threading.Event = field(default_factory=threading.Event, repr=False)

    @property
    def source_path(self) -> Path:
        return self.directory / "source"

    @property
    def stems_dir(self) -> Path:
        return self.directory / "stems"

    @property
    def elapsed_seconds(self) -> float:
        """Processing time so far, not counting time spent in the queue."""
        if self.started_at is None:
            return 0.0
        end = time.monotonic() if self.finished_at is None else self.finished_at
        return end - self.started_at

    def stem_path(self, stem: str) -> Path:
        return self.stems_dir / f"{stem}.wav"


class JobCancelled(Exception):
    """The job was deleted while it was running."""


SeparateFunction = Callable[[Settings, Path, Path], None]


def separate_song(settings: Settings, wav_path: Path, output_dir: Path) -> None:
    """Load the model and separate one song. Runs in its own process."""
    StemSeparator(settings).separate(
        wav_path, output_dir, Quality.MEDIUM, on_progress=lambda fraction: None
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
        # One worker, because a single separation already uses all CPU cores.
        self._executor = ThreadPoolExecutor(max_workers=1)

    def submit(self, upload_path: Path, original_name: str) -> Job:
        """Take over an uploaded file and queue it. Raise AudioError if invalid."""
        validate_audio(probe_audio(upload_path), self._settings)

        job_id = uuid.uuid4().hex
        job = Job(job_id, original_name, self._settings.jobs_dir / job_id)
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

        self._advance(job, JobStatus.SEPARATING)
        self._separate_in_process(job, wav_path)

        self._advance(job, JobStatus.ANALYZING)
        stems = {name: job.stem_path(name) for name in STEM_NAMES}
        job.present_stems = detect_present_stems(
            stems, self._settings.silence_threshold_dbfs
        )
        wav_path.unlink()
        job.source_path.unlink()

    def _separate_in_process(self, job: Job, wav_path: Path) -> None:
        # A running model cannot be interrupted inside a thread, but a process
        # can be stopped at any time. "spawn" is used because forking a process
        # that has several threads can deadlock.
        process = multiprocessing.get_context("spawn").Process(
            target=self._separate,
            args=(self._settings, wav_path, job.stems_dir),
            daemon=True,
        )
        process.start()
        while process.is_alive():
            if job.cancelled.wait(CANCEL_CHECK_SECONDS):
                process.kill()
                process.join()
                raise JobCancelled
        process.join()
        if process.exitcode != 0:
            raise RuntimeError(f"Separation process exited with {process.exitcode}")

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
