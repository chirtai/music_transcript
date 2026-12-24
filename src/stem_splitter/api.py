"""HTTP API of the application."""

import shutil
import tempfile
import threading
import uuid
import zipfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import (
    Depends,
    FastAPI,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.responses import FileResponse
from pydantic import BaseModel
from starlette.background import BackgroundTask
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.staticfiles import StaticFiles

from stem_splitter.analysis import measure_peaks
from stem_splitter.audio_io import SAMPLE_RATE, AudioError, encode_mp3
from stem_splitter.config import Quality, Settings
from stem_splitter.jobs import (
    Job,
    JobManager,
    JobStatus,
    SeparateFunction,
    cleanup_old_jobs,
    separate_song,
)
from stem_splitter.separator import STEM_NAMES

COPY_CHUNK_BYTES = 1024 * 1024
STATIC_DIR = Path(__file__).parent / "static"
# Longest part of a track in one response, because it is held in memory.
MAX_PART_SAMPLES = 60 * SAMPLE_RATE
# The page draws ten bars for each second.
PEAK_BLOCK_SAMPLES = SAMPLE_RATE // 10

StemName = StrEnum("StemName", {name.upper(): name for name in STEM_NAMES})


class AudioFormat(StrEnum):
    WAV = "wav"
    MP3 = "mp3"


MEDIA_TYPES = {AudioFormat.WAV: "audio/wav", AudioFormat.MP3: "audio/mpeg"}


class PageFiles(StaticFiles):
    """Serve the web page so that a new version is noticed at once.

    Without this header, browsers keep using their copy of an old version.
    They still store the files, but ask each time whether they have changed.
    """

    def file_response(self, *args, **kwargs) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


class StemView(BaseModel):
    name: str
    present: bool


class JobView(BaseModel):
    """The state of a job as sent to the browser."""

    id: str
    name: str
    quality: Quality
    use_cpu: bool
    status: JobStatus
    error: str | None
    elapsed_seconds: float
    progress: float
    remaining_seconds: float | None
    # Both at 44.1 kHz. The ready samples can be played before the job is done.
    total_samples: int
    ready_samples: int
    stems: list[StemView]

    @classmethod
    def from_job(cls, job: Job) -> "JobView":
        is_done = job.status is JobStatus.DONE
        remaining = job.remaining_seconds
        return cls(
            id=job.id,
            name=job.original_name,
            quality=job.quality,
            use_cpu=job.use_cpu,
            status=job.status,
            error=job.error,
            elapsed_seconds=round(job.elapsed_seconds, 1),
            progress=round(job.progress, 3),
            remaining_seconds=None if remaining is None else round(remaining, 1),
            total_samples=job.total_samples,
            ready_samples=job.ready_samples,
            stems=[
                StemView(name=name, present=present)
                for name, present in job.present_stems.items()
            ]
            if is_done
            else [],
        )


def get_manager(request: Request) -> JobManager:
    return request.app.state.manager


Manager = Annotated[JobManager, Depends(get_manager)]


def get_job(job_id: str, manager: Manager) -> Job:
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(404, "Song not found.")
    return job


def get_finished_job(job: Annotated[Job, Depends(get_job)]) -> Job:
    if job.status is not JobStatus.DONE:
        raise HTTPException(409, "The tracks are not ready.")
    return job


FinishedJob = Annotated[Job, Depends(get_finished_job)]


def read_part(
    job: Annotated[Job, Depends(get_job)],
    stem: StemName,
    start: Annotated[int, Query(ge=0)],
    stop: Annotated[int, Query(ge=1)],
) -> np.ndarray:
    """Return the samples of a track from start to stop, if they are ready."""
    if not 0 < stop - start <= MAX_PART_SAMPLES:
        raise HTTPException(422, "Invalid part of the track.")
    if stop > job.ready_samples:
        raise HTTPException(409, "This part is not ready.")
    return job.read_samples(stem, start, stop)


TrackPart = Annotated[np.ndarray, Depends(read_part)]


def create_app(
    settings: Settings | None = None, separate: SeparateFunction = separate_song
) -> FastAPI:
    """Build the application. Tests pass their own settings and separation."""
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cleanup_old_jobs(settings)
        app.state.manager = JobManager(settings, separate)
        yield
        app.state.manager.close()

    app = FastAPI(title="Stem splitter", lifespan=lifespan)
    # Stops other websites from reaching this local server through a domain
    # name that they point to 127.0.0.1.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    mp3_lock = threading.Lock()

    @app.post("/api/jobs", status_code=201)
    def create_job(
        file: UploadFile,
        manager: Manager,
        quality: Annotated[Quality, Form()] = Quality.MEDIUM,
        use_cpu: Annotated[bool, Form()] = False,
    ) -> JobView:
        settings.jobs_dir.mkdir(parents=True, exist_ok=True)
        upload_path = settings.jobs_dir / f"{uuid.uuid4().hex}.upload"
        try:
            _save_upload(file, upload_path, settings.max_upload_bytes)
            job = manager.submit(upload_path, file.filename or "song", quality, use_cpu)
        except AudioError as error:
            raise HTTPException(422, str(error)) from error
        finally:
            upload_path.unlink(missing_ok=True)
        return JobView.from_job(job)

    @app.get("/api/jobs/{job_id}")
    def read_job(job: Annotated[Job, Depends(get_job)]) -> JobView:
        return JobView.from_job(job)

    @app.delete("/api/jobs/{job_id}", status_code=204)
    def delete_job(job_id: str, manager: Manager) -> Response:
        if not manager.delete(job_id):
            raise HTTPException(404, "Song not found.")
        return Response(status_code=204)

    @app.get("/api/jobs/{job_id}/stems/{stem}")
    def read_stem(
        job: FinishedJob, stem: StemName, format: AudioFormat = AudioFormat.WAV
    ) -> FileResponse:
        return FileResponse(
            _stem_file(job, stem, format, mp3_lock),
            media_type=MEDIA_TYPES[format],
            filename=_download_name(job, stem, format),
        )

    @app.get("/api/jobs/{job_id}/stems/{stem}/samples")
    def read_samples(part: TrackPart) -> Response:
        """Send interleaved stereo samples as 32-bit little-endian floats."""
        return Response(part.astype("<f4").tobytes(), media_type="application/octet-stream")

    @app.get("/api/jobs/{job_id}/stems/{stem}/peaks")
    def read_peaks(part: TrackPart) -> list[float]:
        return measure_peaks(part, PEAK_BLOCK_SAMPLES)

    @app.get("/api/jobs/{job_id}/archive")
    def read_archive(
        job: FinishedJob, stems: str, format: AudioFormat = AudioFormat.WAV
    ) -> FileResponse:
        names = _parse_stems(stems)
        files = {
            _download_name(job, name, format): _stem_file(job, name, format, mp3_lock)
            for name in names
        }
        with tempfile.NamedTemporaryFile(
            dir=job.directory, suffix=".zip", delete=False
        ) as temporary:
            archive_path = Path(temporary.name)
        # Audio barely shrinks, so storing it uncompressed is much faster.
        with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_STORED) as archive:
            for file_name, path in files.items():
                archive.write(path, file_name)
        return FileResponse(
            archive_path,
            media_type="application/zip",
            filename=f"{_song_title(job)} - tracks.zip",
            background=BackgroundTask(archive_path.unlink, missing_ok=True),
        )

    # Added last, because it matches every path the API does not.
    app.mount("/", PageFiles(directory=STATIC_DIR, html=True))
    return app


def _save_upload(file: UploadFile, target: Path, max_bytes: int) -> None:
    if file.size is not None and file.size > max_bytes:
        limit_megabytes = max_bytes / (1024 * 1024)
        raise HTTPException(413, f"The file is larger than {limit_megabytes:g} MB.")
    with target.open("wb") as output:
        shutil.copyfileobj(file.file, output, COPY_CHUNK_BYTES)


def _parse_stems(text: str) -> list[StemName]:
    try:
        # dict.fromkeys removes duplicates and keeps the order.
        return [StemName(name) for name in dict.fromkeys(text.split(","))]
    except ValueError as error:
        raise HTTPException(422, "Unknown track name.") from error


def _stem_file(
    job: Job, stem: StemName, audio_format: AudioFormat, mp3_lock: threading.Lock
) -> Path:
    wav_path = job.stem_path(stem)
    if audio_format is AudioFormat.WAV:
        return wav_path

    mp3_path = wav_path.with_suffix(".mp3")
    # Two requests for the same track must not write the file together.
    with mp3_lock:
        if not mp3_path.exists():
            encode_mp3(wav_path, mp3_path)
    return mp3_path


def _song_title(job: Job) -> str:
    return Path(job.original_name).stem or "song"


def _download_name(job: Job, stem: StemName, audio_format: AudioFormat) -> str:
    return f"{_song_title(job)} - {stem}.{audio_format}"


app = create_app()
