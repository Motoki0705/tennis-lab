from fastapi.testclient import TestClient

from src.synthetic_data_generation.dataset.court.review.scale_service import (
    ScaleReviewService,
)
from src.synthetic_data_generation.dataset.court.review.web import create_app
from tests.support.court_scale_review import versions as versions
from tests.unit.synthetic_data_generation.dataset.court.conftest import (
    captured_cameras as captured_cameras,
)
from tests.unit.synthetic_data_generation.dataset.court.conftest import (
    multi_court_layout as multi_court_layout,
)


def test_catalog_preserves_real_scene_and_selects_method_version(versions):
    service = ScaleReviewService(versions)
    scenes = service.scenes()
    assert len(scenes) == 2
    assert {s["scene_id"] for s in scenes} == {"B00"}
    assert len({s["id"] for s in scenes}) == 2
    assert {s["method"] for s in scenes} == {"stratified_counter", "sobol"}
    with TestClient(create_app(service)) as client:
        assert len(client.get("/api/catalog").json()) == 2
        for selected in scenes:
            key, revision = selected["id"], selected["revision"]
            summary = client.get(f"/api/scenes/{key}", params={"revision": revision})
            assert summary.status_code == 200, summary.text
            data = summary.json()
            assert data["scene_id"] == "B00"
            assert data["scale"]["method"] == selected["method"]
            empty = data["groups"][0]
            assert empty["samples"] == []
            assert len(empty["planned_points"]) == 257
            assert empty["rejected_points"]
            group = next(g for g in data["groups"] if g["samples"])
            sample = group["samples"][0]
            detail = client.get(
                f"/api/scenes/{key}/samples/{sample['id']}",
                params={"revision": revision},
            )
            assert detail.status_code == 200
            assert detail.json()["qa"] == sample["qa"]
            assert (
                detail.json()["target_binding"]["binding"]["court_instance_id"]
                == sample["target_court"]
            )
            image = client.get(
                f"/api/scenes/{key}/images/{sample['id']}",
                params={"revision": revision, "label_scope": "target"},
            )
            assert image.status_code == 200, image.text
            rejected = data["rejections"]["samples"][0]
            rejection = client.get(
                f"/api/scenes/{key}/rejections/{rejected['id']}",
                params={"revision": revision},
            )
            assert rejection.json()["image_state"] == "not_retained"
            assert (
                client.get(
                    f"/api/scenes/{key}/images/{rejected['id']}",
                    params={"revision": revision},
                ).status_code
                == 404
            )
        assert (
            client.get("/api/scenes/unknown", params={"revision": "x"}).status_code
            == 422
        )
