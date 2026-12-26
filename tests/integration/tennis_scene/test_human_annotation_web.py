"""Real HTTP range delivery, exact frames, saving and export through the browser API."""

import asyncio
import itertools
import json
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from time import monotonic, sleep
from typing import IO

import cv2
import numpy as np
import pytest
from anyio import AsyncFile
from fastapi.testclient import TestClient
from starlette.types import Message

from src.tennis_scene.human_annotation.storage import load_annotation
from src.tennis_scene.human_annotation.web import app as web_app
from src.tennis_scene.human_annotation.web.app import create_app
from tests.support.tennis_scene.human_annotation.web_fixtures import (
    small_match as small_match,
)


@pytest.fixture
def web_client(small_match):
    runtime, project = small_match
    with TestClient(create_app(runtime, project)) as client:
        yield client, runtime


def test_ranged_media_and_exact_source_frame(web_client):
    client, runtime = web_client
    assert client.get("/").status_code == 200
    response = client.get("/api/media/0", headers={"Range": "bytes=0-15"})
    assert response.status_code == 206
    assert len(response.content) == 16
    for index in (0, 7, 29):
        frame = client.get(f"/api/frame/1/{index}")
        assert frame.headers["content-type"] == "image/jpeg"
        image = cv2.imdecode(
            np.frombuffer(frame.content, dtype=np.uint8), cv2.IMREAD_COLOR
        )
        assert image is not None
        assert image.mean() == pytest.approx(7 * index, abs=3)
    # Nothing outside a recording is ever answered with a neighbouring frame.
    for path in ("/api/frame/1/30", "/api/frame/1/-1", "/api/frame/2/0", "/api/media/99"):
        assert client.get(path).status_code == 404
    assert client.get("/api/frame/1/7.5").status_code == 422


def test_a_recording_that_can_no_longer_be_read_is_reported_in_words(web_client):
    client, runtime = web_client
    runtime.video_paths[1].write_bytes(b"")
    response = client.get("/api/frame/1/7")
    assert response.status_code == 500
    assert response.json() == {"detail": "コマ 7 を取り出せませんでした"}


def test_media_stops_reading_and_closes_file_after_disconnect(web_client, monkeypatch):
    client, runtime = web_client
    file_size = 16 * 1024 * 1024
    with runtime.video_paths[0].open("r+b") as video:
        video.truncate(file_size)

    original_read = AsyncFile.read
    bytes_read = 0
    opened_file: IO[bytes] | None = None

    async def track_read(file: AsyncFile[bytes], size: int = -1) -> bytes:
        nonlocal bytes_read, opened_file
        # Keep a reference to verify explicit file closure during response cleanup.
        opened_file = file.wrapped
        data: bytes = await original_read(file, size)
        bytes_read += len(data)
        return data

    monkeypatch.setattr(AsyncFile, "read", track_read)

    async def request_media() -> None:
        body_started = asyncio.Event()
        request_received = False
        status = None

        async def receive() -> Message:
            nonlocal request_received
            if not request_received:
                request_received = True
                return {"type": "http.request", "body": b"", "more_body": False}
            await body_started.wait()
            return {"type": "http.disconnect"}

        async def send(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            elif message["body"]:
                body_started.set()
            # Uvicorn's send returns without raising after disconnect.

        await asyncio.wait_for(
            client.app(
                {
                    "type": "http",
                    "asgi": {"version": "3.0", "spec_version": "2.3"},
                    "http_version": "1.1",
                    "method": "GET",
                    "scheme": "http",
                    "path": "/api/media/0",
                    "query_string": b"",
                    "headers": [(b"host", b"localhost"), (b"range", b"bytes=0-")],
                },
                receive,
                send,
            ),
            timeout=5,
        )
        assert status == 206
        assert body_started.is_set()

    asyncio.run(request_media())
    assert 0 < bytes_read < file_size // 2
    assert opened_file is not None and opened_file.closed


def test_export_states_belong_to_the_revision_they_were_asked_for(web_client):
    client, _ = web_client
    assert client.get("/api/review?revision=0").json()["clips"] == []
    assert (
        client.post(
            "/api/edit",
            json={"revision": 0, "action": "create", "start_sec": 0.5, "end_sec": 1.0},
        ).status_code
        == 200
    )
    assert client.get("/api/review?revision=0").status_code == 409
    assert client.get("/api/review?revision=1").json()["counts"] == {"unexported": 1}


def test_a_request_sent_again_is_carried_out_once(web_client, monkeypatch):
    client, _ = web_client
    create = {"revision": 0, "action": "create", "start_sec": 0.5, "end_sec": 1.0}

    def send(path: str, body: dict[str, object], name: str):
        return client.post(path, json=body, headers={"X-Annotation-Request": name})

    first = send("/api/edit", create, "a").json()
    assert send("/api/edit", create, "a").json() == first
    assert first["revision"] == client.get("/api/project").json()["revision"] == 1
    assert send("/api/edit", create, "b").status_code == 409, "somebody else's change"

    started = itertools.count(1)
    monkeypatch.setattr(
        client.app.state.jobs, "start", lambda job: {"number": next(started)}
    )
    export = {"revision": 1, "kind": "export"}
    assert [send("/api/jobs", export, name).json()["number"] for name in "ccd"] == [1, 1, 2]


def test_saving_does_not_wait_for_the_comparison_with_the_exported_videos(
    web_client, monkeypatch
):
    client, _ = web_client
    comparing, saved = threading.Event(), threading.Event()

    def on_a_busy_disk(project, infos, layout, digest):
        comparing.set()
        assert saved.wait(10)
        return {"clips": [clip.name for clip in project.clips]}

    monkeypatch.setattr(web_app, "review_catalog", on_a_busy_disk)
    with ThreadPoolExecutor(1) as other_connection:
        comparison = other_connection.submit(client.get, "/api/review?revision=0")
        assert comparing.wait(10)
        create = {"revision": 0, "action": "create", "start_sec": 0.5, "end_sec": 1.0}
        assert client.post("/api/edit", json=create).json()["revision"] == 1
        saved.set()
        assert comparison.result().json() == {"clips": []}, "the state it was asked for"


def test_page_and_api_stay_at_the_version_the_server_was_started_with(
    small_match, tmp_path, monkeypatch
):
    # The checkout is updated by a timer while an annotator works for hours.
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("<p>first version</p>")
    (static / "studio.js").write_text("first();")
    (static / "notes.txt").write_text("not part of the page")
    monkeypatch.setattr(web_app, "STATIC", static)
    with TestClient(create_app(*small_match)) as client:
        (static / "index.html").write_text("<p>second version</p>")
        (static / "studio.js").unlink()
        page = client.get("/")
        assert page.text == "<p>first version</p>"
        assert page.headers["content-type"].startswith("text/html")
        script = client.get("/static/studio.js")
        assert script.text == "first();"
        assert script.headers["content-type"].startswith("text/javascript")
        for name in ("notes.txt", "missing.js", "..%2F..%2Fapp.py"):
            assert client.get(f"/static/{name}").status_code == 404


def test_a_page_of_an_earlier_server_cannot_write_after_a_restart(small_match):
    # Revisions restart at zero, so only the session tells the two servers apart.
    runtime, project = small_match
    edit = {"revision": 0, "action": "create", "start_sec": 0.5, "end_sec": 1.0}
    with TestClient(create_app(runtime, project)) as first:
        old = first.get("/api/project").json()["session"]
    with TestClient(create_app(runtime, project)) as second:
        new = second.get("/api/project").json()["session"]
        assert new != old
        stale = second.post("/api/edit", json=edit, headers={"X-Annotation-Session": old})
        assert stale.status_code == 409
        assert load_annotation(runtime.export.layout)[0].clips == []
        saved = second.post("/api/edit", json=edit, headers={"X-Annotation-Session": new})
        assert saved.status_code == 200 and saved.json()["session"] == new


def test_a_match_without_sound_says_so_and_cannot_be_aligned_by_sound(web_client):
    client, _ = web_client
    deadline = monotonic() + 30
    while any(
        camera["status"] in {"waiting", "reading"}
        for camera in client.get("/api/audio").json()["cameras"]
    ):
        assert monotonic() < deadline
        sleep(0.02)
    cameras = client.get("/api/audio").json()["cameras"]
    assert [camera["status"] for camera in cameras] == ["failed", "failed"]
    assert all("No audio stream" in camera["message"] for camera in cameras)
    assert client.get("/api/audio/0").status_code == 404
    client.post("/api/jobs", json={"revision": 0, "kind": "sync"}).raise_for_status()
    job = wait_job(client)
    assert job["status"] == "failed" and "音声がありません" in job["message"]
    assert client.get("/api/project").json()["sources"][1]["offset_sec"] == 0.2


def test_read_only_review_rejects_every_write_route_and_keeps_original(web_client):
    from src.tennis_scene.human_annotation.review import load_review_project
    from src.tennis_scene.human_annotation.web.jobs import JobRequest
    from src.tennis_scene.human_annotation.web.service import Edit

    client, runtime = web_client
    client.post(
        "/api/edit",
        json={"revision": 0, "action": "create", "start_sec": 0.5, "end_sec": 1.0},
    ).raise_for_status()
    client.post(
        "/api/edit",
        json={
            "revision": 1,
            "action": "set_match",
            "match": {
                "sides": {"A": "青", "B": "赤"},
                "rules": {"type": "soft_tennis", "match_games": 7},
                "first_server": "A",
            },
        },
    ).raise_for_status()
    client.post(
        "/api/edit",
        json={
            "revision": 2,
            "action": "set_score",
            "name": "clip_000",
            "score": {
                "status": "confirmed",
                "before": {"games": [0, 0], "points": [2, 1]},
                "before_source": "anchor",
                "server": None,
                "server_source": "auto",
                "winner": "A",
                "note": "",
            },
        },
    ).raise_for_status()
    before = _annotation_bytes(runtime)
    with TestClient(
        create_app(runtime, load_review_project(runtime), read_only=True)
    ) as review:
        saved = review.get("/api/project").json()
        assert saved["read_only"]
        assert saved["clips"][0]["score"]["winner"] == "A"
        assert saved["score_views"]["clip_000"]["after"]["points"] == [3, 1]
        csv = review.get("/api/score-csv?revision=0")
        assert csv.headers["content-type"].startswith("text/csv")
        assert "clip_000,confirmed,,,0,0,2,1,A,A," in csv.text
        assert review.get("/api/score-csv?revision=3").status_code == 409
        for path, body in [
            (
                "/api/edit",
                {"revision": 0, "action": "create", "start_sec": 0.5, "end_sec": 1.0},
            ),
            (
                "/api/edit/preview",
                {
                    "revision": 0,
                    "action": "set_score",
                    "name": "clip_000",
                    "score": None,
                },
            ),
            (
                "/api/edit",
                {
                    "revision": 0,
                    "action": "set_score",
                    "name": "clip_000",
                    "score": None,
                },
            ),
            (
                "/api/edit",
                {"revision": 0, "action": "import_scores", "csv_text": csv.text},
            ),
            ("/api/jobs", {"revision": 0, "kind": "export"}),
            ("/api/jobs", {"revision": 0, "kind": "sync"}),
            ("/api/jobs/cancel", {}),
        ]:
            response = review.post(path, json=body)
            assert response.status_code == 403
            assert "読取専用" in response.json()["detail"]
        with pytest.raises(PermissionError):
            review.app.state.editor.edit(
                Edit(revision=0, action="delete", name="clip_000")
            )
        with pytest.raises(PermissionError):
            review.app.state.jobs.start(JobRequest(revision=0, kind="sync"))
        assert review.get("/api/frame/1/7").status_code == 200
        assert review.get("/api/jobs").json() == {"status": "idle"}
        # Reading the sound would leave a cache behind, so a review has none.
        assert review.get("/api/audio").json() is None
        assert review.get("/api/audio/0").status_code == 404
    assert _annotation_bytes(runtime) == before
    assert not runtime.export.layout.clips_dir.exists()


def _annotation_bytes(runtime):
    return {path: path.read_bytes() for path in runtime.export.layout.annotation_files}


def test_review_requires_existing_matching_project_without_initialization(web_client):
    from src.tennis_scene.human_annotation.review import load_review_project

    _, runtime = web_client
    assert load_review_project(runtime).sources[1].offset_sec == 0.2
    before = _annotation_bytes(runtime)
    with pytest.raises(ValueError, match="一致"):
        load_review_project(replace(runtime, video_paths=runtime.video_paths[:1], camera_ids=("cam0",)))
    assert _annotation_bytes(runtime) == before
    runtime.export.layout.match_json.unlink()
    with pytest.raises(FileNotFoundError):
        load_review_project(runtime)
    assert not runtime.export.layout.match_json.exists()


def _review_arguments(runtime, *more):
    root = runtime.export.layout.root.parents[2]
    return ["--data-root", str(root), "--match-id", "match_001", *more]


def test_review_package_cli_opens_saved_project_read_only(small_match, monkeypatch):
    from src.tennis_scene.human_annotation import __main__ as review_cli

    runtime, project = small_match
    before = _annotation_bytes(runtime)
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]
    launches = []

    def serve(app, listener):
        launches.append(listener.getsockname())
        with TestClient(app) as review:
            snapshot = review.get("/api/project").json()
            assert snapshot["read_only"]
            assert snapshot["match_id"] == project.match_id
            assert review.get("/api/frame/1/7").status_code == 200
            for path, body in [
                ("/api/edit", {"revision": 0, "action": "undo"}),
                ("/api/jobs", {"revision": 0, "kind": "sync"}),
                ("/api/jobs", {"revision": 0, "kind": "export"}),
            ]:
                assert review.post(path, json=body).status_code == 403

    monkeypatch.setattr(review_cli, "serve", serve)
    review_cli.main(_review_arguments(runtime, "--port", str(port)))
    assert launches == [("127.0.0.1", port)]
    assert _annotation_bytes(runtime) == before
    assert not runtime.export.layout.clips_dir.exists()
    assert not runtime.audio_cache_dir.exists()

    with (
        socket.create_server(("127.0.0.1", port)),
        pytest.raises(SystemExit, match=str(port)),
    ):
        review_cli.main(_review_arguments(runtime, "--port", str(port)))
    assert len(launches) == 1


def test_review_package_cli_does_not_initialize_missing_project(
    small_match, monkeypatch
):
    from src.tennis_scene.human_annotation import __main__ as review_cli

    runtime, _ = small_match
    runtime.export.layout.match_json.unlink()

    def serve(*args, **kwargs):
        pytest.fail("review CLI must reject a missing project before server startup")

    monkeypatch.setattr(review_cli, "serve", serve)
    with pytest.raises(FileNotFoundError):
        review_cli.main(_review_arguments(runtime))
    assert not runtime.export.layout.match_json.exists()
    assert not runtime.export.layout.clips_dir.exists()


def test_autosave_revision_and_cross_origin_protection(web_client):
    client, runtime = web_client
    body = {"revision": 0, "action": "create", "start_sec": 0.5, "end_sec": 1.0}
    assert (
        client.post(
            "/api/edit", json=body, headers={"Origin": "https://evil.example"}
        ).status_code
        == 403
    )
    assert client.post("/api/edit", json=body).status_code == 200
    assert runtime.export.layout.match_json.is_file()
    assert client.post("/api/edit", json=body).status_code == 409
    assert (
        client.post("/api/edit", json={"revision": 1, "action": "undo"}).json()["clips"]
        == []
    )


def wait_job(client):
    # Spawn imports the existing dataset/pipeline packages (including torch).
    # Allow bootstrap separately from the strict post-cancellation stop budget.
    deadline = monotonic() + 60
    while monotonic() < deadline:
        job = client.get("/api/jobs").json()
        if job["status"] != "running":
            return job
        sleep(0.03)
    pytest.fail("Background job timed out")


def test_real_export_and_whole_batch_preflight(web_client):
    client, runtime = web_client
    client.post(
        "/api/edit",
        json={"revision": 0, "action": "create", "start_sec": 0.5, "end_sec": 1.0},
    )
    client.post("/api/jobs", json={"revision": 1, "kind": "export"})
    assert wait_job(client)["status"] == "done"
    assert (
        runtime.export.layout.root / "clips/clip_000/media/cam0.mp4"
    ).is_file()
    layout = runtime.export.layout
    assert sorted(layout.relative(path) for path in layout.root.rglob("*") if path.is_file()) == [
        "clips/clip_000/clip.json", "clips/clip_000/media/cam0.mp4",
        "clips/clip_000/media/cam1.mp4", "human_annotation/clips.json",
        "human_annotation/score.json", "human_annotation/sync.json", "match.json",
        "raw/cam0.mp4", "raw/cam1.mp4",
    ]
    saved, _ = load_annotation(layout)
    assert (saved.clips[0].start_sec, saved.clips[0].end_sec) == (0.5, 1.0)
    assert saved.sources[1].offset_sec == 0.2
    # A later invalid clip must fail the batch before any earlier new clip is written.
    client.post(
        "/api/edit",
        json={"revision": 1, "action": "create", "start_sec": 1.0, "end_sec": 1.5},
    )
    client.post(
        "/api/edit",
        json={"revision": 2, "action": "create", "start_sec": 2.0, "end_sec": 5.0},
    )
    client.post(
        "/api/jobs",
        json={"revision": 3, "kind": "export", "clip_names": ["clip_001", "clip_002"]},
    )
    assert wait_job(client)["status"] == "failed"
    assert not (runtime.export.layout.root / "clips/clip_001").exists()


def test_batch_skips_verified_outputs_but_rejects_changed_edits(web_client):
    client, runtime = web_client
    client.post(
        "/api/edit",
        json={"revision": 0, "action": "create", "start_sec": 0.5, "end_sec": 1.0},
    )
    client.post("/api/jobs", json={"revision": 1, "kind": "export"})
    assert wait_job(client)["status"] == "done"
    video = runtime.export.layout.root / "clips/clip_000/media/cam0.mp4"
    before = video.stat().st_mtime_ns
    client.post(
        "/api/edit",
        json={"revision": 1, "action": "create", "start_sec": 1.0, "end_sec": 1.5},
    )
    client.post("/api/jobs", json={"revision": 2, "kind": "export"})
    result = wait_job(client)
    assert result["status"] == "done"
    assert result["completed"] == 1
    assert result["skipped"] == ["clip_000"]
    assert video.stat().st_mtime_ns == before
    client.post("/api/jobs", json={"revision": 2, "kind": "export"})
    repeated = wait_job(client)
    assert repeated["status"] == "done"
    assert repeated["completed"] == 0
    assert repeated["skipped"] == ["clip_000", "clip_001"]
    # Missing media are not mistaken for a completed export.
    missing = video.with_name("cam1.mp4")
    saved_media = missing.read_bytes()
    missing.unlink()
    client.post("/api/jobs", json={"revision": 2, "kind": "export"})
    assert wait_job(client)["status"] == "failed"
    missing.write_bytes(saved_media)
    # Same name with changed timing is not a valid skip.
    client.post(
        "/api/edit",
        json={
            "revision": 2,
            "action": "update",
            "name": "clip_000",
            "start_sec": 0.6,
            "end_sec": 1.0,
        },
    )
    client.post("/api/jobs", json={"revision": 3, "kind": "export"})
    result = wait_job(client)
    assert result["status"] == "failed"
    assert "differs" in result["message"]
    assert video.stat().st_mtime_ns == before


def test_a_changed_clip_is_replaced_only_when_it_is_named(web_client):
    client, runtime = web_client
    for revision, start in enumerate((0.5, 1.5)):
        client.post(
            "/api/edit",
            json={
                "revision": revision,
                "action": "create",
                "start_sec": start,
                "end_sec": start + 0.5,
            },
        ).raise_for_status()
    client.post("/api/jobs", json={"revision": 2, "kind": "export"}).raise_for_status()
    first = wait_job(client)
    assert first["status"] == "done" and first["completed"] == 2
    # Two clips of 5 frames from two cameras.
    assert first["batch_frames_completed"] == first["batch_frames_total"] == 20
    assert "GPU を使わない設定" in first["note"], "an export that takes long says why"
    client.post(
        "/api/edit",
        json={
            "revision": 2,
            "action": "update",
            "name": "clip_000",
            "start_sec": 0.5,
            "end_sec": 0.8,
        },
    ).raise_for_status()
    states = client.get("/api/review?revision=3").json()["clips"]
    assert [clip["state"] for clip in states] == ["conflict", "exported"]
    manifest = runtime.export.layout.clip_json("clip_000")
    untouched = runtime.export.layout.clip_video("clip_001", "cam0").stat().st_mtime_ns
    unnamed = {"revision": 3, "kind": "export", "overwrite": True}
    assert client.post("/api/jobs", json=unnamed).status_code == 400
    assert json.loads(manifest.read_text())["num_frames"] == 5
    client.post(
        "/api/jobs", json={**unnamed, "clip_names": ["clip_000"]}
    ).raise_for_status()
    assert wait_job(client)["status"] == "done"
    assert json.loads(manifest.read_text())["num_frames"] == 3
    states = client.get("/api/review?revision=3").json()["clips"]
    assert [clip["state"] for clip in states] == ["exported", "exported"]
    video = runtime.export.layout.clip_video("clip_001", "cam0")
    assert video.stat().st_mtime_ns == untouched


def test_cancel_stops_active_encoder_and_removes_unpublished_output(web_client):
    client, runtime = web_client
    # Long enough to cancel a real active encoder, without depending on sleeps
    # in implementation or mocked progress. The source remains the tiny fixture.
    jobs = client.app.state.jobs
    jobs.export = replace(jobs.export, fps=240.0, width=1920, height=1080)
    client.post(
        "/api/edit",
        json={"revision": 0, "action": "create", "start_sec": 0.2, "end_sec": 2.5},
    )
    client.post("/api/jobs", json={"revision": 1, "kind": "export"})
    # Cold spawned imports can exceed the old 15s before encoding starts.
    deadline = monotonic() + 60
    while monotonic() < deadline:
        job = client.get("/api/jobs").json()
        if job.get("frames_completed", 0) > 0:
            break
        assert job["status"] == "running", job
        sleep(0.02)
    else:
        pytest.fail("No encoding progress")
    assert job["status"] == "running"
    started = monotonic()
    client.post("/api/jobs/cancel")
    job = wait_job(client)
    assert job["status"] == "cancelled", job
    assert monotonic() - started < 5
    assert job["completed"] == 0
    assert not (runtime.export.layout.root / "clips/clip_000").exists()
    assert not (runtime.export.layout.root / "dataset.json").exists()
    assert not list(runtime.export.layout.root.glob(".clip-export-*"))
    # Cancellation must not poison the worker or prevent retrying the clip.
    jobs.export = replace(jobs.export, fps=10.0, width=64, height=48)
    client.post("/api/jobs", json={"revision": 1, "kind": "export"})
    assert wait_job(client)["status"] == "done"


@pytest.mark.parametrize("missing_timestamp", [False, True])
def test_recording_time_startup_notice_and_saved_sync(small_match, missing_timestamp):
    import av

    from src.tennis_scene.human_annotation.initialization import load_or_create_project

    runtime, _ = small_match
    for annotation in runtime.export.layout.annotation_files:
        annotation.unlink()
    paths = []
    for index in range(2):
        path = runtime.export.layout.raw_video(f"cam{index}")
        with av.open(str(path), mode="w") as output:
            if not (missing_timestamp and index == 1):
                output.metadata["creation_time"] = f"2026-07-09T16:08:0{index}Z"
            stream = output.add_stream("libx264", rate=10)
            stream.width = 64
            stream.height = 48
            stream.pix_fmt = "yuv420p"
            for _ in range(30):
                frame = av.VideoFrame.from_ndarray(
                    np.full((48, 64, 3), 80, dtype=np.uint8), format="rgb24"
                )
                output.mux(stream.encode(frame))
            output.mux(stream.encode())
        paths.append(path)
    runtime = replace(runtime, video_paths=tuple(paths), camera_ids=("cam0", "cam1"))
    project, notice = load_or_create_project(runtime)
    assert notice is not None
    assert notice.warning == missing_timestamp
    assert [s.offset_sec for s in project.sources] == (
        [0, 0] if missing_timestamp else [1, 0]
    )
    with TestClient(create_app(runtime, project, startup_notice=notice)) as client:
        response = client.get("/api/startup-notice").json()
        assert response["warning"] == missing_timestamp
        if missing_timestamp:
            assert (
                "cam1" in response["message"] and "creation_time" in response["message"]
            )
        assert (
            client.post(
                "/api/edit",
                json={"revision": 0, "action": "offsets", "offsets_sec": [0.75, 0]},
            ).status_code
            == 200
        )
        assert client.get("/api/startup-notice").json() == response
    project, notice = load_or_create_project(runtime)
    assert [s.offset_sec for s in project.sources] == [0.75, 0]
    with TestClient(create_app(runtime, project, startup_notice=notice)) as client:
        assert client.get("/api/startup-notice").json() is None
