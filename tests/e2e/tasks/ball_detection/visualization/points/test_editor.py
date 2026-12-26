"""Exercise real point transactions, presentation timestamps and portable JPEG exports."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.tasks.ball_detection.visualization.points.app import create_app
from tests.support.tasks.ball_detection.web import ball, frame, write_web_clip

CLIP = "chat_annotation/test__a__f000000004-000000010"
NEXT = "chat_annotation/test__a__f000000012-000000016"
HEAD = {"X-Point-Editor": "1"}
QUERY = {"scene": CLIP}


@pytest.fixture
def project(tmp_path: Path) -> tuple[Path, Path]:
    data = tmp_path / "data/web"
    root = tmp_path / "out"
    # Four omitted frames before the first sample. Known points sit on either
    # side of a cut. f8 is unresolved and f9 is already labelled off-screen.
    write_web_clip(
        data,
        CLIP,
        [
            frame(0, ball(xy=(13.0, 29.0))),
            frame(1, ball()),
            frame(2),
            frame(3),
            frame(4, ball("unresolved", xy=None)),
            frame(5, ball("out_of_frame", xy=None)),
        ],
    )
    write_web_clip(data, NEXT, [frame(i, ball()) for i in range(4)])
    (root / "sources").mkdir(parents=True)
    movie = root / "sources/test.mp4"
    with av.open(str(movie), "w") as f:
        stream = f.add_stream("mpeg4", rate=30)
        stream.width, stream.height = 64, 48
        stream.pix_fmt = "yuv420p"
        for i in range(24):
            image = av.VideoFrame.from_ndarray(
                np.full((48, 64, 3), i * 9, dtype=np.uint8), format="bgr24"
            )
            image.pts = i
            f.mux(stream.encode(image))
        f.mux(stream.encode())
    digest = hashlib.sha256(movie.read_bytes()).hexdigest()
    (root / "source-index.json").write_text(json.dumps({"test": digest}))
    return data, root


def test_two_points_preserve_identity_and_only_queue_unlabelled_frames(
    project: tuple[Path, Path],
) -> None:
    data, root = project
    original = (data / "hashes.json").read_bytes()
    a = dict(
        id="a", origin=CLIP, start=1, end=5, before=0.1, after=0, phase="confirmed"
    )
    b = dict(
        id="b",
        origin=CLIP,
        start=8,
        end=13,
        before=0,
        after=0.1,
        phase="confirmed",
        scene="practice",
    )
    edit = dict(
        revision=0, points=[a, b], check=dict(status="done", cursor=13, selected="b")
    )
    with TestClient(create_app(data, root), headers=HEAD) as c:
        assert c.get("/").is_success and c.get("/shared/playback.mjs").is_success
        info = c.get("/api/open", params=QUERY).json()
        edit["dataset"] = info["doc"]["dataset"]
        assert (info["source"], info["first"], info["last"]) == (True, 4, 9)
        for f in (3, 12, 2):
            image = c.get("/api/image", params={**QUERY, "frame": f})
            assert image.content[:2] == b"\xff\xd8"
        saved = c.put("/api/edit", params=QUERY, json=edit)
        assert saved.is_success, saved.text
        spans = saved.json()["boundaries"]
        assert spans["a"]["first"] == 0 and spans["b"]["last"] == 16
        assert spans["a"]["pending"] == [1, 2, 3]
        assert spans["b"]["pending"] == [8, 10, 11]
        assert spans["b"]["clips"] == [CLIP, NEXT]
        assert spans["b"]["annotation"] == "pending"
        assert c.put("/api/edit", params=QUERY, json=edit).status_code == 409
        pending = c.get(
            "/api/export", params={**QUERY, "pid": "b", "revision": 1, "pending": True}
        )
        with zipfile.ZipFile(io.BytesIO(pending.content)) as z:
            assert sorted(k for k in z.namelist() if k.endswith(".jpg")) == [
                "frames/000000008.jpg",
                "frames/000000010.jpg",
                "frames/000000011.jpg",
            ]
        # Clicking in the other window must not create a second copy of b.
        copy = dict(id="c", origin=NEXT, start=12, end=16, phase="confirmed")
        conflict = c.put(
            "/api/edit",
            params={"scene": NEXT},
            json={**edit, "revision": 1, "points": [a, b, copy]},
        )
        assert conflict.status_code == 422 and "重なり" in conflict.text
    with TestClient(create_app(data, root), headers=HEAD) as c:
        doc = c.get("/api/open", params={"scene": NEXT}).json()["doc"]
        assert doc["revision"] == 1 and doc["checks"][CLIP]["cursor"] == 13
        b["marks"] = {
            "8": {"kind": "observed", "x": 34, "y": 12},
            "10": {"kind": "out_of_frame"},
            "11": {"kind": "no_active_ball"},
        }
        saved = c.put("/api/edit", params=QUERY, json={**edit, "revision": 1})
        assert saved.json()["boundaries"]["b"]["annotation"] == "complete"
        export = c.get("/api/export", params={**QUERY, "pid": "b", "revision": 2})
        with zipfile.ZipFile(io.BytesIO(export.content)) as z:
            rows = [json.loads(line) for line in z.read("frames.jsonl").splitlines()]
            assert [r["source_frame_index"] for r in rows] == list(range(8, 17))
            assert rows[0]["manual_native"]["x"] == 34
            assert rows[0]["annotation"]["balls"][0]["xy_image"] == [34, 12]
            assert rows[3]["annotation"] == {"balls": [], "presence": "no_active_ball"}
            assert rows[6]["annotation"] is None
            assert rows[0]["original"]["row"]["balls"][0]["kind"] == "unresolved"
            assert rows[1]["original"]["row"]["balls"][0]["kind"] == "out_of_frame"
            assert rows[4]["original"]["clip_id"] == NEXT
            assert rows[6]["state"] == "context" and not rows[6]["is_target"]
            assert rows[4]["source_pts"] == info["pts"][12]
            assert all(row["split"] == "train" for row in rows)
        z1 = c.get("/api/export", params={**QUERY, "pid": "a", "revision": 2})
        with zipfile.ZipFile(io.BytesIO(z1.content)) as z:
            row = json.loads(z.read("frames.jsonl").splitlines()[4])
            assert row["state"] == "inherited"
            assert row["original"]["row"]["balls"][0]["xy_native"] == [13, 29]
    assert (data / "hashes.json").read_bytes() == original


def test_corrupt_or_missing_source_allows_only_drafts_and_hold(
    project: tuple[Path, Path],
) -> None:
    data, root = project
    movie = root / "sources/test.mp4"
    movie.write_bytes(b"different")
    with TestClient(create_app(data, root)) as c:
        info = c.get("/api/open", params=QUERY).json()
        assert not info["source"] and "SHA-256" in info["issue"]
        movie.unlink()
        assert c.get("/api/image", params={**QUERY, "frame": 4}).is_success
        assert c.get("/api/image", params={**QUERY, "frame": 0}).status_code == 422
        a = dict(id="q", origin=CLIP, start=4, end=8, phase="draft")
        payload = dict(
            dataset=info["doc"]["dataset"],
            revision=0,
            points=[a],
            check=dict(status="held", reason="冒頭が欠けている"),
        )
        assert c.put("/api/edit", params=QUERY, json=payload).status_code == 403
        assert (
            c.put(
                "/api/edit",
                headers={**HEAD, "Origin": "https://example.org"},
                params=QUERY,
                json=payload,
            ).status_code
            == 403
        )
        assert (
            c.put(
                "/api/edit",
                headers=HEAD,
                params=QUERY,
                json={**payload, "check": {"status": "held", "reason": " "}},
            ).status_code
            == 422
        )
        assert c.put("/api/edit", headers=HEAD, params=QUERY, json=payload).is_success
        a["phase"] = "confirmed"
        assert (
            c.put(
                "/api/edit", headers=HEAD, params=QUERY, json={**payload, "revision": 1}
            ).status_code
            == 422
        )
        assert c.get("/api/list").json()["items"][0]["status"] == "held"


def test_new_video_candidates_cannot_leak_across_splits(
    project: tuple[Path, Path],
) -> None:
    data, root = project
    digest = json.loads((root / "source-index.json").read_text())["test"]
    candidate = dict(
        recording="test", title="練習", start=16, end=22, split="val", sha256=digest
    )
    inbox = root / "incoming.json"
    inbox.write_text(json.dumps([candidate]))
    with pytest.raises(ValueError, match="split"):
        create_app(data, root)
    inbox.write_text(json.dumps([{**candidate, "recording": "alias"}]))
    with pytest.raises(ValueError, match="split"):
        create_app(data, root)
    candidate["split"] = "train"
    inbox.write_text(json.dumps([candidate]))
    with TestClient(create_app(data, root), headers=HEAD) as c:
        scene = next(r["key"] for r in c.get("/api/list").json()["items"] if r["new"])
        query = {"scene": scene}
        assert c.get("/api/open", params=query).json()["first"] == 16
        sample = dict(
            id="r", origin=scene, start=16, end=21, phase="confirmed", scene="practice"
        )
        edit = dict(
            dataset=c.get("/api/list").json()["digest"],
            revision=0,
            points=[sample],
            check={"status": "done"},
        )
        sample["marks"] = {"21": {"kind": "observed", "x": 64, "y": 12}}
        assert c.put("/api/edit", params=query, json=edit).status_code == 422
        sample["marks"] = {}
        assert c.put("/api/edit", params=query, json=edit).json()["boundaries"]["r"][
            "pending"
        ] == list(range(16, 22))


def test_shared_corrections_reopen_the_other_clip_and_guard_data_version(
    project: tuple[Path, Path],
) -> None:
    data, root = project
    with TestClient(create_app(data, root), headers=HEAD) as c:
        p = dict(id="shared", origin=CLIP, start=7, end=14, phase="confirmed")
        body = dict(revision=0, dataset="other", points=[p], check={"status": "done"})
        assert c.put("/api/edit", params=QUERY, json=body).status_code == 409
        body["dataset"] = c.get("/api/list").json()["digest"]
        result = c.put("/api/edit", params=QUERY, json=body)
        assert result.is_success
        other = {"scene": NEXT}
        body["revision"] = 1
        assert c.put("/api/edit", params=other, json=body).is_success
        body["revision"] = 2
        p["marks"] = {"10": {"kind": "occluded"}}
        response = c.put("/api/edit", params=other, json=body).json()
        assert response["checks"][CLIP]["status"] == "done"
        body["revision"] = 3
        deletion = {**body, "points": [], "check": {"status": "draft"}}
        assert c.put("/api/edit", params=other, json=deletion).status_code == 422
        p["start"] = 6
        assert c.put("/api/edit", params=other, json=body).status_code == 422
        response = c.put("/api/edit", params=QUERY, json=body).json()
        assert response["checks"][CLIP]["status"] == "done"
        assert response["checks"][NEXT]["status"] == "draft"
        previous = c.get("/api/open", params=other).json()["doc"]
        removed = c.put("/api/edit", params=QUERY, json={**deletion, "revision": 4})
        assert removed.json()["points"] == []
        snapshot = root / "reviews" / str(body["dataset"]) / "history/test/4.json"
        assert json.loads(snapshot.read_text()) == previous
        assert (
            c.put("/api/edit", params=QUERY, json={**body, "revision": 5}).json()[
                "points"
            ]
            == previous["points"]
        )


def test_adding_source_hash_and_overlapping_candidate_keeps_prior_work(
    project: tuple[Path, Path],
) -> None:
    data, root = project
    index = root / "source-index.json"
    hashes = index.read_bytes()
    index.unlink()
    with TestClient(create_app(data, root), headers=HEAD) as c:
        edit = dict(
            dataset=c.get("/api/list").json()["digest"],
            revision=0,
            points=[dict(id="old", origin=CLIP, start=4, end=9)],
            check=dict(status="held", reason="元動画がない"),
        )
        assert c.put("/api/edit", params=QUERY, json=edit).is_success
    index.write_bytes(hashes)
    with TestClient(create_app(data, root), headers=HEAD) as c:
        assert c.get("/api/list").json()["items"][0]["status"] == "held"
        assert c.get("/api/open", params=QUERY).json()["source"]
        edit["revision"] = 1
        edit["check"] = dict(status="done")
        edit["points"][0]["phase"] = "confirmed"
        assert c.put("/api/edit", params=QUERY, json=edit).is_success
    new = dict(
        recording="test",
        title="same",
        start=8,
        end=13,
        split="train",
        sha256=json.loads(hashes)["test"],
    )
    (root / "incoming.json").write_text(json.dumps([new]))
    with TestClient(create_app(data, root), headers=HEAD) as c:
        item = c.get("/api/list").json()["items"][-1]
        assert item["new"] and item["pending"] == 1
        z = c.get("/api/export", params={**QUERY, "pid": "old", "revision": 2})
        with zipfile.ZipFile(io.BytesIO(z.content)) as archive:
            assert json.loads(archive.read("point.json"))["span"]["clips"] == [
                CLIP,
                item["key"],
            ]
    index.write_text(json.dumps({"test": "a" * 64}))
    (root / "incoming.json").write_text("[]")
    with TestClient(create_app(data, root), headers=HEAD) as c:
        assert c.get("/api/open", params=QUERY).status_code == 422


def test_seek_cache_pins_original_frame_numbers_and_uses_all_saved_windows(
    project: tuple[Path, Path],
) -> None:
    from threading import Event

    from src.tasks.ball_detection.visualization.points.catalog import Catalog, Recording
    from src.tasks.ball_detection.visualization.points.media import Movie
    from src.tasks.ball_detection.visualization.points.seek import SeekIndex

    data, root = project
    catalog = Catalog(data, root)
    digest = catalog.entries[CLIP].digest
    assert digest
    movie = Movie(root / "sources/test.mp4", digest)
    rec = Recording(catalog, "test", movie)
    window = rec.windows[CLIP]
    assert rec.payload(CLIP)["windows"] == [[CLIP, 4, 9, 4, 9], [NEXT, 12, 15, 12, 15]]
    assert rec.image(13, window) == catalog.store.read_clip(NEXT)[1].image.read_jpeg()
    assert rec.seek
    stop = Event()
    stop.set()
    rec.seek.build(stop)
    assert rec.seek.get(3) is None
    with pytest.raises(InterruptedError):
        rec.image(3, window, stop)
    stop.clear()
    rec.seek.build(stop)
    assert rec.seek.status() == dict(processed=24, total=24, error="")
    assert all(rec.seek.get(i) is None for i in [4, 8, 9, 12, 14])
    for i in [10, 3, 23, 0, 16, 11]:
        assert rec.seek.get(i) == movie.jpeg(i) == rec.image(i, window)
    # Cache pressure must leave direct frame access available.
    rec.seek = SeekIndex(movie, rec.originals, limit=32)
    rec.seek.build(stop)
    assert "容量" in rec.seek.error
    assert rec.image(20, window) == movie.jpeg(20)
    with movie.path.open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="元動画が変わり"):
        rec.image(7, window)


def test_points_can_be_cut_from_verified_source_between_saved_windows(
    project: tuple[Path, Path],
) -> None:
    data, root = project
    with TestClient(create_app(data, root), headers=HEAD) as c:
        source = c.get("/api/open", params=QUERY).json()
        assert len(source["windows"]) == 2
        # No prior annotation covers f10 or f11. They must not borrow f9/f12.
        point = dict(id="gap", origin=CLIP, start=10, end=11, phase="confirmed")
        body = dict(
            revision=0,
            dataset=source["doc"]["dataset"],
            points=[point],
            check={"status": "draft"},
        )
        saved = c.put("/api/edit", params=QUERY, json=body)
        assert saved.is_success
        span = saved.json()["boundaries"]["gap"]
        assert span["pending"] == [10, 11] and not span["clips"]
        assert c.get("/api/list").json()["items"][0]["pending"] == 2
        doc = c.get("/api/open", params={"scene": NEXT}).json()["doc"]
        assert doc["points"][0]["origin"] == CLIP
        assert c.get("/api/seek-status", params=QUERY).json()["total"] == 24
