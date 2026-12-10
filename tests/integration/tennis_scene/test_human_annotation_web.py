"""Real HTTP range delivery, exact-frame seek and export through the browser API."""

import asyncio
from dataclasses import replace
from pathlib import Path
from time import monotonic, sleep
from typing import IO

import cv2
import numpy as np
import pytest
from anyio import AsyncFile
from fastapi.testclient import TestClient
from omegaconf import DictConfig, OmegaConf
from starlette.types import Message

from src.tennis_scene.configuration.human_annotation import (
    parse_human_annotation_config,
)
from src.tennis_scene.human_annotation.project import ClipSource, HumanAnnotationProject
from src.tennis_scene.human_annotation.storage import load_annotation, save_annotation
from src.tennis_scene.human_annotation.web.app import create_app


@pytest.fixture
def web_client(tmp_path):
    source = tmp_path / "data/tennis_multiview/matches/match_001/raw"
    source.mkdir(parents=True)
    videos = []
    for camera in range(2):
        video = source / f"cam{camera}.mp4"
        writer = cv2.VideoWriter(
            str(video), cv2.VideoWriter.fourcc(*"mp4v"), 10, (64, 48)
        )
        for index in range(30):
            writer.write(np.full((48, 64, 3), index * 7, dtype=np.uint8))
        writer.release()
        videos.append(video)
    cfg = OmegaConf.load(
        Path(__file__).parents[3] / "src/tennis_scene/configs/human_annotation.yaml"
    )
    assert isinstance(cfg, DictConfig)
    del cfg["defaults"]
    del cfg["hydra"]
    cfg.paths = {
        "project_root": str(tmp_path),
        "data_root": "data",
        "checkpoint_root": "ckpt",
        "artifact_root": "outputs",
        "output_root": "outputs",
        "cache_root": ".cache",
        "external_asset_root": "third_party",
    }
    cfg.export.fps = 10.0
    cfg.export.width = 64
    cfg.export.height = 48
    cfg.match_id = "match_001"
    runtime = parse_human_annotation_config(cfg)
    project = HumanAnnotationProject(
        match_id="match_001",
        sources=[
            ClipSource(videos[0], "cam0"),
            ClipSource(videos[1], "cam1", 0.2),
        ],
    )
    save_annotation(runtime.export.layout, project)
    with TestClient(create_app(runtime, project)) as client:
        yield client, runtime


def test_ranged_media_and_exact_source_frame(web_client):
    client, runtime = web_client
    assert client.get("/").status_code == 200
    response = client.get("/api/media/0", headers={"Range": "bytes=0-15"})
    assert response.status_code == 206
    assert len(response.content) == 16
    frame = client.get("/api/frame/1?time=0.5&revision=0")
    assert frame.headers["x-frame-index"] == "7"
    image = cv2.imdecode(np.frombuffer(frame.content, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert image is not None
    assert image.mean() == pytest.approx(49, abs=3)
    assert client.get("/api/frame/0?time=-1&revision=0").status_code == 204
    assert client.get("/api/frame/0?time=nan&revision=0").status_code == 422
    assert client.get("/api/media/99").status_code == 404


def test_media_stops_reading_and_closes_file_after_disconnect(web_client, monkeypatch):
    client, runtime = web_client
    file_size = 1024 * 1024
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


def test_review_time_mapping_matches_real_jpeg_frames_and_stale_requests(web_client):
    client, _ = web_client
    for time in (-1, 0, 0.55, 2.9, 3.0):
        mapping = client.get(f"/api/correspondence?time={time}&revision=0").json()
        for camera, block in enumerate(mapping["cameras"]):
            response = client.get(f"/api/frame/{camera}?time={time}&revision=0")
            if block["frame_index"] is None:
                assert response.status_code == 204
            else:
                assert int(response.headers["x-frame-index"]) == block["frame_index"]
    assert client.get("/api/correspondence?time=nan&revision=0").status_code == 422
    assert client.get("/api/review?revision=0").json()["clips"] == []
    assert (
        client.post(
            "/api/edit",
            json={"revision": 0, "action": "create", "start_sec": 0.5, "end_sec": 1.0},
        ).status_code
        == 200
    )
    assert client.get("/api/review?revision=0").status_code == 409
    assert client.get("/api/correspondence?time=0&revision=0").status_code == 409
    assert client.get("/api/review?revision=1").json()["counts"] == {"unexported": 1}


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
        assert (
            review.get("/api/frame/1?time=0.5&revision=0").headers["x-frame-index"]
            == "7"
        )
        assert review.get("/api/jobs").json() == {"status": "idle"}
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


def test_review_package_cli_opens_saved_project_read_only(web_client, monkeypatch):
    from src.tennis_scene.human_annotation import __main__ as review_cli

    client, runtime = web_client
    project = client.app.state.editor.project
    before = _annotation_bytes(runtime)
    launches = []

    def run(app, *, host, port):
        launches.append((host, port))
        with TestClient(app) as review:
            snapshot = review.get("/api/project").json()
            assert snapshot["read_only"]
            assert snapshot["match_id"] == project.match_id
            assert review.get("/api/jobs").json() == {"status": "idle"}
            assert (
                review.get("/api/frame/1?time=0.5&revision=0").headers["x-frame-index"]
                == "7"
            )
            for path, body in [
                ("/api/edit", {"revision": 0, "action": "undo"}),
                ("/api/jobs", {"revision": 0, "kind": "sync"}),
                ("/api/jobs", {"revision": 0, "kind": "export"}),
            ]:
                assert review.post(path, json=body).status_code == 403

    monkeypatch.setattr(review_cli.uvicorn, "run", run)
    review_cli.main(
        [
            "--data-root",
            str(runtime.export.layout.root.parents[2]),
            "--match-id",
            "match_001",
            "--port",
            "8904",
        ]
    )
    assert launches == [("127.0.0.1", 8904)]
    assert _annotation_bytes(runtime) == before
    assert not runtime.export.layout.clips_dir.exists()


def test_review_package_cli_does_not_initialize_missing_project(
    web_client, monkeypatch
):
    from src.tennis_scene.human_annotation import __main__ as review_cli

    _, runtime = web_client
    runtime.export.layout.match_json.unlink()

    def run(*args, **kwargs):
        pytest.fail("review CLI must reject a missing project before server startup")

    monkeypatch.setattr(review_cli.uvicorn, "run", run)
    with pytest.raises(FileNotFoundError):
        review_cli.main(
            [
                "--data-root",
                str(runtime.export.layout.root.parents[2]),
                "--match-id",
                "match_001",
            ]
        )
    assert not runtime.export.layout.match_json.exists()
    assert not runtime.export.layout.clips_dir.exists()


def test_sync_controls_share_a_collapsible_media_area_with_video(web_client):
    client, _ = web_client
    index = client.get("/").text
    assert (
        '<button id="sync-toggle" aria-expanded="false" '
        'aria-controls="sync-panel">同期調整を開く</button>'
    ) in index
    assert (
        '<div class="media-check">\n'
        '<div id="viewers" class="viewers focus"></div>\n'
        '<section id="sync-panel" aria-labelledby="sync-title" hidden>'
    ) in index

    stylesheet = client.get("/static/style.css").text
    assert ".media-check{display:grid;grid-template-columns:minmax(0,1fr)" in stylesheet
    assert ".media-check.sync-visible{" in stylesheet
    assert "#sync-panel[hidden]{display:none}" in stylesheet
    assert (
        "@media(max-width:850px){.media-check.sync-visible{grid-template-columns:1fr}"
        in stylesheet
    )


def test_playback_settings_and_fullscreen_stage_are_served(web_client):
    """Rate/step live in the gear menu inside the fullscreen stage with the timeline."""
    client, _ = web_client
    index = client.get("/").text
    stage = index[
        index.index('<section id="stage"') : index.index('<section id="time-review"')
    ]
    menu = stage[stage.index('<div id="settings-menu"') :]
    assert '<select id="rate">' in menu and '<select id="step">' in menu
    for element in ('id="fullscreen"', 'id="viewers"', 'id="seek"', 'id="clip-track"'):
        assert element in stage
    assert '<button id="sync-close">同期終了</button>' in index

    stylesheet = client.get("/static/style.css").text
    assert ".clip-mode #dataset-map,.clip-mode #time-review{display:none}" in stylesheet
    assert "#stage:fullscreen" in stylesheet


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
    assert client.get("/api/frame/0?time=0.5&revision=0").status_code == 409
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


def test_cancel_stops_active_encoder_and_removes_unpublished_output(web_client):
    from dataclasses import replace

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
def test_recording_time_startup_notice_and_saved_sync(web_client, missing_timestamp):
    from dataclasses import replace

    import av

    from src.tennis_scene.human_annotation.initialization import load_or_create_project

    _, runtime = web_client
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
        assert 'id="startup-notice"' in client.get("/").text
        assert client.get("/api/frame/0?time=0&revision=0").headers[
            "x-frame-index"
        ] == ("0" if missing_timestamp else "10")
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
