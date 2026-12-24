import os
import time

import numpy as np
import pytest
import soundfile as sf

import fake_separation
from stem_splitter import jobs
from stem_splitter.audio_io import AudioError
from stem_splitter.config import Quality, Settings
from stem_splitter.jobs import Job, JobManager, JobStatus, cleanup_old_jobs


@pytest.fixture
def settings(tmp_path):
    return Settings(jobs_dir=tmp_path / "jobs")


@pytest.fixture
def make_manager(settings):
    managers = []

    def create(separate=fake_separation.copy_input):
        managers.append(JobManager(settings, separate))
        return managers[-1]

    yield create
    for manager in managers:
        manager.close()


def wait_until(condition, timeout=10):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def test_successful_job(make_manager, make_tone):
    manager = make_manager()
    upload = make_tone("upload.mp3")
    job = manager.submit(upload, "My song.mp3")
    wait_until(lambda: job.status.is_final)

    assert job.status is JobStatus.DONE
    assert job.error is None
    assert manager.get(job.id) is job
    assert job.present_stems == dict.fromkeys(job.present_stems, True)
    assert len(job.present_stems) == 6
    assert job.elapsed_seconds > 0
    assert not upload.exists()
    # Only the results are kept.
    assert [path.name for path in job.directory.iterdir()] == ["stems"]


@pytest.mark.parametrize("use_cpu", [False, True])
@pytest.mark.parametrize("quality", Quality)
def test_options_reach_the_separation(make_manager, make_tone, quality, use_cpu):
    manager = make_manager(fake_separation.write_options)
    job = manager.submit(make_tone(), "a.wav", quality, use_cpu)
    wait_until(lambda: job.status.is_final)
    assert (job.stems_dir / "options").read_text() == f"{quality} {use_cpu}"


def test_progress_is_read_from_the_running_separation(make_manager, make_tone):
    job = make_manager(fake_separation.run_until_stopped).submit(make_tone(), "a.wav")
    assert (job.progress, job.remaining_seconds) == (0, None)
    wait_until(lambda: job.progress > 0)
    assert job.progress == 0.25
    assert job.remaining_seconds > 0


def test_finished_job_has_full_progress_and_no_remaining_time(make_manager, make_tone):
    job = make_manager().submit(make_tone(), "a.wav")
    wait_until(lambda: job.status.is_final)
    assert (job.progress, job.remaining_seconds) == (1, None)


def test_remaining_time_counts_down_between_updates(monkeypatch, tmp_path):
    now = 100.0
    monkeypatch.setattr(jobs.time, "monotonic", lambda: now)
    job = Job("id", "a.wav", tmp_path, status=JobStatus.SEPARATING)
    job.separation_started_at = now
    now = 110.0
    job.record_progress(0.25)
    assert job.remaining_seconds == pytest.approx(30)
    now = 115.0
    job.record_progress(0.25)
    assert job.remaining_seconds == pytest.approx(25)
    now = 200.0
    assert job.remaining_seconds == 0


def test_invalid_upload_creates_no_job(make_manager, settings, tmp_path):
    upload = tmp_path / "fake.mp3"
    upload.write_bytes(b"not audio")
    with pytest.raises(AudioError):
        make_manager().submit(upload, "fake.mp3")
    assert not settings.jobs_dir.exists()


def test_crash_fails_the_job_but_not_the_queue(make_manager, make_tone):
    manager = make_manager(fake_separation.crash)
    first = manager.submit(make_tone("a.wav"), "a.wav")
    second = manager.submit(make_tone("b.wav"), "b.wav")
    wait_until(lambda: second.status.is_final)

    assert first.status is second.status is JobStatus.FAILED
    assert first.error == "The song could not be separated."


def test_deleting_a_running_job_stops_it_and_starts_the_next(make_manager, make_tone):
    manager = make_manager(fake_separation.run_until_stopped)
    first = manager.submit(make_tone("a.wav"), "a.wav")
    second = manager.submit(make_tone("b.wav"), "b.wav")
    wait_until(lambda: (first.stems_dir / "started").exists())
    assert second.status is JobStatus.QUEUED

    assert manager.delete(first.id)
    assert manager.get(first.id) is None
    wait_until(lambda: (second.stems_dir / "started").exists())
    assert not first.directory.exists()


def test_deleting_a_queued_job_removes_it_at_once(make_manager, make_tone):
    manager = make_manager(fake_separation.run_until_stopped)
    first = manager.submit(make_tone("a.wav"), "a.wav")
    second = manager.submit(make_tone("b.wav"), "b.wav")
    wait_until(lambda: (first.stems_dir / "started").exists())

    assert manager.delete(second.id)
    assert not second.directory.exists()
    assert first.status is JobStatus.SEPARATING


def test_deleting_a_finished_job_removes_its_files(make_manager, make_tone):
    manager = make_manager()
    job = manager.submit(make_tone(), "tone.wav")
    wait_until(lambda: job.status.is_final)
    assert manager.delete(job.id)
    assert not job.directory.exists()
    assert not manager.delete(job.id)


def test_close_stops_unfinished_jobs(make_manager, make_tone):
    manager = make_manager(fake_separation.run_until_stopped)
    job = manager.submit(make_tone(), "tone.wav")
    wait_until(lambda: (job.stems_dir / "started").exists())
    started = time.monotonic()
    manager.close()
    assert time.monotonic() - started < 5
    assert not job.directory.exists()


def test_cleanup_removes_only_old_jobs(settings):
    old = settings.jobs_dir / "old"
    new = settings.jobs_dir / "new"
    for directory in (old, new):
        directory.mkdir(parents=True)
    two_days_ago = time.time() - 2 * 24 * 60 * 60
    os.utime(old, (two_days_ago, two_days_ago))
    cleanup_old_jobs(settings)
    assert not old.exists()
    assert new.exists()


def test_first_half_can_be_read_while_the_rest_is_separated(make_manager, make_tone):
    manager = make_manager(fake_separation.write_first_half)
    job = manager.submit(make_tone(seconds=2), "a.wav")
    wait_until(lambda: job.ready_samples > 0)
    assert (job.ready_samples, job.total_samples) == (44100, 88200)
    assert np.abs(job.read_samples("bass", 100, 1100)).max() > 0.05

    assert manager.delete(job.id)
    wait_until(lambda: not job.directory.exists())


def test_all_samples_are_ready_after_the_separation(make_manager, make_tone):
    job = make_manager().submit(make_tone(seconds=2), "a.wav")
    wait_until(lambda: job.status.is_final)
    assert job.ready_samples == job.total_samples == 88200
    stem, _ = sf.read(job.stem_path("drums"), dtype="float32")
    np.testing.assert_array_equal(job.read_samples("drums", 500, 900), stem[500:900])
