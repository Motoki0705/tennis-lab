from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.tasks.base.visualization.detection.web import create_detection_app
from tests.support.tasks.ball_detection.quality import quality_service


def test_http_exposes_explicit_review_state_without_gpu_or_checkpoint(
    tmp_path: Path,
) -> None:
    service = quality_service(tmp_path)
    client = TestClient(
        create_detection_app(
            service, task="ball_detection", mode="review", service_config={}
        )
    )
    scenes = client.get(
        "/api/scenes",
        params={"dataset": "web", "source": "web", "review_state": "unreviewed"},
    )
    assert scenes.status_code == 200
    scene = scenes.json()["items"][0]["id"]
    response = client.get("/api/review", params={"scene": scene})
    assert response.status_code == 200
    assert response.json()["positions"]["unreviewed"] == [6]
    assert (
        client.get(
            "/api/scenes", params={"dataset": "web", "split": "invalid"}
        ).status_code
        == 422
    )
    assert client.get("/static/review.mjs").status_code == 200


def test_browse_opens_only_requested_clips_and_reuses_summaries(
    tmp_path: Path, monkeypatch
) -> None:
    from src.tasks.ball_detection.data.datasets.reader import BallDataset
    from tests.support.tasks.ball_detection.web import ball, frame, write_web_clip

    service = quality_service(tmp_path)
    reads = []
    read = BallDataset.read_clip

    def record(dataset, key):
        reads.append(key)
        return read(dataset, key)

    monkeypatch.setattr(BallDataset, "read_clip", record)
    monkeypatch.setattr(
        service, "_scan_checkpoints", lambda: (_ for _ in ()).throw(AssertionError())
    )
    with TestClient(
        create_detection_app(
            service, task="ball_detection", mode="review", service_config={}
        )
    ) as client:
        catalog = client.get("/api/catalog").json()
        assert catalog["browse"] and catalog["datasets"][0]["count"] == 2
        query = {"dataset": "web", "browse": True}
        listing = client.get("/api/scenes", params=query).json()
        assert listing["total"] == 2 and listing["items"][0]["review"]["counts"] is None
        assert reads == []
        scene = "web::chat_annotation/video__clip"
        assert client.get("/api/review", params={"scene": scene}).json()["positions"][
            "unresolved"
        ] == [3, 7]
        assert reads == ["chat_annotation/video__clip"]
        assert client.get("/api/catalog").status_code == 200
        overview = client.get("/api/review-overview?dataset=web").json()
        assert overview["completed"] == overview["total"] == 2
        assert overview["overview"]["point_counts"]["observed"] == 5
        assert overview["overview"]["counts"]["observed"] == 4
        assert (
            client.get(
                "/api/scenes", params={**query, "review_state": "multiple"}
            ).json()["total"]
            == 1
        )
        assert len(reads) == 2
        write_web_clip(
            tmp_path / "data/ball_detection/web",
            "chat_annotation/video__clip",
            [frame(0, ball())],
        )
        reads.clear()  # The fixture writer copies the other clip while publishing.
        assert client.get("/api/catalog").status_code == 200
        assert (
            client.get("/api/review", params={"scene": scene}).json()["positions"][
                "unresolved"
            ]
            == []
        )
        assert reads == ["chat_annotation/video__clip"]


def test_progressive_filter_never_claims_partial_is_complete(
    tmp_path: Path, monkeypatch
) -> None:
    from itertools import count

    from src.tasks.ball_detection.visualization.review import quality

    service = quality_service(tmp_path)
    monkeypatch.setattr(quality, "monotonic", count().__next__)
    service.review_catalog()
    first = service.scenes("web", browse=True, review_state="unresolved")
    assert first["progress"] == {"completed": 1, "total": 2}
    second = service.scenes("web", browse=True, review_state="unresolved")
    assert second["progress"] == {"completed": 2, "total": 2}
    assert second["total"] == 1
    assert second["items"][0]["id"] == "web::chat_annotation/video__clip"
    assert service.review_overview("web")["overview"]["counts"]["frames"] == 12


def test_bad_annotation_is_reported_on_selection_without_blocking_good_clips(
    tmp_path: Path,
) -> None:
    service = quality_service(tmp_path)
    root = tmp_path / "data/ball_detection/web"
    annotation = root / "annotations/video__clip.jsonl"
    original = annotation.read_bytes()
    annotation.write_bytes(original.replace(b'"reviewed":true', b'"reviewed":null'))
    assert annotation.read_bytes() != original
    with TestClient(
        create_detection_app(
            service, task="ball_detection", mode="review", service_config={}
        )
    ) as client:
        assert client.get("/api/catalog").json()["datasets"][0]["count"] == 2
        assert client.get("/api/scenes?dataset=web&browse=true").json()["total"] == 2
        bad = {"scene": "web::chat_annotation/video__clip"}
        assert client.get("/api/review", params=bad).status_code in (409, 422)
        good = {"scene": "web::chat_annotation/video-test__clip"}
        assert client.get("/api/review", params=good).status_code == 200
        annotation.write_bytes(original)
        assert client.get("/api/catalog?refresh=true").status_code == 200
        assert client.get("/api/review", params=bad).status_code == 200
