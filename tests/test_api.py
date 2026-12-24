import io
import re
import time
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient

import fake_separation
from stem_splitter.api import create_app
from stem_splitter.audio_io import probe_audio
from stem_splitter.config import Settings


@pytest.fixture
def make_client(tmp_path):
    clients = []

    def create(separate=fake_separation.copy_input, **limits):
        settings = Settings(jobs_dir=tmp_path / "jobs", **limits)
        client = TestClient(create_app(settings, separate), base_url="http://127.0.0.1")
        clients.append(client.__enter__())
        return clients[-1]

    yield create
    for client in clients:
        client.__exit__(None, None, None)


def upload(client, path, name=None, **fields):
    with path.open("rb") as file:
        files = {"file": (name or path.name, file)}
        return client.post("/api/jobs", files=files, data=fields)


def finished_job(client, path, name=None):
    job = upload(client, path, name).json()
    deadline = time.monotonic() + 10
    while job["status"] not in ("done", "failed"):
        assert time.monotonic() < deadline, job
        time.sleep(0.02)
        job = client.get(f"/api/jobs/{job['id']}").json()
    return job


def test_upload_and_download_tracks(make_client, make_tone, tmp_path):
    client = make_client()
    job = finished_job(client, make_tone("tone.mp3", seconds=2), "Bài hát.mp3")
    assert job["status"] == "done"
    assert job["name"] == "Bài hát.mp3"
    assert {stem["name"] for stem in job["stems"]} == {
        "vocals", "piano", "guitar", "bass", "drums", "other",
    }

    for audio_format, codec in (("wav", "pcm_s24le"), ("mp3", "mp3")):
        response = client.get(
            f"/api/jobs/{job['id']}/stems/vocals", params={"format": audio_format}
        )
        assert response.status_code == 200
        assert "attachment" in response.headers["content-disposition"]
        path = tmp_path / f"download.{audio_format}"
        path.write_bytes(response.content)
        info = probe_audio(path)
        assert info.codec == codec
        assert info.duration_seconds == pytest.approx(2, abs=0.1)


def test_archive_contains_only_chosen_tracks(make_client, make_tone, tmp_path):
    client = make_client()
    job = finished_job(client, make_tone(), "Bài hát.wav")
    response = client.get(
        f"/api/jobs/{job['id']}/archive", params={"stems": "piano,bass", "format": "mp3"}
    )
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert archive.testzip() is None
        assert archive.namelist() == ["Bài hát - piano.mp3", "Bài hát - bass.mp3"]
    # The temporary archive is not left behind.
    assert not list((tmp_path / "jobs").rglob("*.zip"))


def test_seeking_in_a_track_is_supported(make_client, make_tone):
    client = make_client()
    job = finished_job(client, make_tone())
    response = client.get(
        f"/api/jobs/{job['id']}/stems/drums", headers={"Range": "bytes=100-199"}
    )
    assert response.status_code == 206
    assert len(response.content) == 100


def test_quality_is_chosen_with_the_upload(make_client, make_tone):
    client = make_client()
    assert upload(client, make_tone()).json()["quality"] == "medium"
    assert upload(client, make_tone(), quality="high").json()["quality"] == "high"


def test_use_of_the_cpu_is_chosen_with_the_upload(make_client, make_tone):
    client = make_client()
    assert upload(client, make_tone()).json()["use_cpu"] is False
    assert upload(client, make_tone(), use_cpu="true").json()["use_cpu"] is True


@pytest.mark.parametrize("fields", [{"quality": "best"}, {"use_cpu": "maybe"}])
def test_unknown_options_are_rejected_and_not_stored(make_client, make_tone, tmp_path, fields):
    assert upload(make_client(), make_tone(), **fields).status_code == 422
    assert not (tmp_path / "jobs").exists()


def test_progress_and_remaining_time_are_reported(make_client, make_tone):
    client = make_client(fake_separation.run_until_stopped)
    job = upload(client, make_tone()).json()
    assert (job["progress"], job["remaining_seconds"]) == (0, None)
    deadline = time.monotonic() + 10
    while job["progress"] == 0:
        assert time.monotonic() < deadline, job
        time.sleep(0.02)
        job = client.get(f"/api/jobs/{job['id']}").json()
    assert job["progress"] == 0.25
    assert job["remaining_seconds"] > 0


def test_invalid_audio_is_rejected_and_not_stored(make_client, tmp_path):
    fake = tmp_path / "fake.mp3"
    fake.write_bytes(b"not audio")
    response = upload(make_client(), fake)
    assert response.status_code == 422
    assert response.json()["detail"] == "The file is not a supported audio file."
    assert not list((tmp_path / "jobs").iterdir())


@pytest.mark.parametrize(
    "limits, status", [({"max_upload_bytes": 1000}, 413), ({"max_duration_seconds": 0.5}, 422)]
)
def test_limits(make_client, make_tone, tmp_path, limits, status):
    assert upload(make_client(**limits), make_tone()).status_code == status
    assert not list((tmp_path / "jobs").iterdir())


def test_running_job_has_no_tracks_and_can_be_deleted(make_client, make_tone):
    client = make_client(fake_separation.run_until_stopped)
    job = upload(client, make_tone()).json()
    url = f"/api/jobs/{job['id']}"
    assert client.get(f"{url}/stems/vocals").status_code == 409
    assert client.get(f"{url}/archive", params={"stems": "vocals"}).status_code == 409
    assert client.delete(url).status_code == 204
    assert client.get(url).status_code == 404
    assert client.delete(url).status_code == 404


def test_failed_job_reports_error(make_client, make_tone):
    job = finished_job(make_client(fake_separation.crash), make_tone())
    assert job["status"] == "failed"
    assert job["error"] == "The song could not be separated."


@pytest.mark.parametrize(
    "path",
    [
        "stems/violin", "stems/vocals?format=exe", "stems/..%2F..%2Fsource",
        "archive?stems=", "archive?stems=vocals,../source", "archive",
    ],
)
def test_unknown_tracks_and_formats_are_rejected(make_client, make_tone, path):
    client = make_client()
    job = finished_job(client, make_tone())
    assert client.get(f"/api/jobs/{job['id']}/{path}").status_code in (404, 422)


def test_foreign_host_name_is_rejected(make_client):
    response = make_client().get("/api/jobs/x", headers={"Host": "evil.example"})
    assert response.status_code == 400


def test_web_page_and_its_files_are_served(make_client):
    client = make_client()
    page = client.get("/")
    assert page.headers["content-type"].startswith("text/html")
    for name in ("app.js", "listen.js", "player.js", "style.css", "waveform.js"):
        assert name in page.text
        assert client.get(f"/{name}").status_code == 200
    # The page also uses the font Venusian, which must not be in the repository.
    fonts = re.findall(r'url\("(fonts/plus-.+?)"\)', client.get("/style.css").text)
    assert len(fonts) == 3
    for name in fonts:
        assert client.get(f"/{name}").status_code == 200


@pytest.mark.parametrize("path", ["/", "/app.js", "/style.css"])
def test_browser_asks_for_new_versions_of_the_page(make_client, path):
    client = make_client()
    response = client.get(path)
    assert response.headers["cache-control"] == "no-cache"
    unchanged = client.get(path, headers={"If-None-Match": response.headers["etag"]})
    assert unchanged.status_code == 304
    assert unchanged.headers["cache-control"] == "no-cache"


def test_ready_part_can_be_played_before_the_job_is_done(make_client, make_tone):
    client = make_client(fake_separation.write_first_half)
    job = upload(client, make_tone(seconds=2)).json()
    url = f"/api/jobs/{job['id']}"
    deadline = time.monotonic() + 10
    while job["ready_samples"] == 0:
        assert time.monotonic() < deadline, job
        time.sleep(0.02)
        job = client.get(url).json()
    assert (job["ready_samples"], job["total_samples"]) == (44100, 88200)

    part = {"start": 0, "stop": 44100}
    samples = np.frombuffer(client.get(f"{url}/stems/bass/samples", params=part).content, "<f4")
    assert samples.shape == (2 * 44100,)
    peaks = client.get(f"{url}/stems/bass/peaks", params=part).json()
    assert len(peaks) == 10
    assert max(peaks) == pytest.approx(np.abs(samples).max(), abs=1e-3)

    later = {"start": 44100, "stop": 44101}
    assert client.get(f"{url}/stems/bass/samples", params=later).status_code == 409
    assert client.get(f"{url}/stems/bass").status_code == 409


@pytest.mark.parametrize("start, stop", [(-1, 5), (5, 5), (6, 5), (0, 61 * 44100), ("a", 5)])
def test_invalid_part_is_rejected(make_client, make_tone, start, stop):
    client = make_client()
    job = finished_job(client, make_tone())
    response = client.get(
        f"/api/jobs/{job['id']}/stems/bass/samples", params={"start": start, "stop": stop}
    )
    assert response.status_code == 422
