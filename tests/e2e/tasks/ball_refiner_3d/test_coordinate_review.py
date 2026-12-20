import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.tasks.ball_refiner_3d.visualization.dataset_review.web import create_app
from tests.support.tasks.refiner_review import review as review


def test_review_api_rejects_invalid_contract_and_uses_queue_for_cuda(
    review, monkeypatch
):
    from src.tasks.ball_refiner_3d.visualization.dataset_review import web

    service, request = review
    client = TestClient(create_app(service))
    assert client.get("/").status_code == 200
    assert client.get("/static/no-such.js").status_code == 404
    assert client.get("/shared/scene3d.mjs").status_code == 200
    assert (
        client.post(
            "/api/preview", json=request.model_dump() | {"confidence": [1]}
        ).status_code
        == 422
    )
    wrong = request.model_dump() | {"checkpoint_2d": "retired"}
    assert client.post("/api/infer", json=wrong).status_code == 422
    assert (
        client.post("/api/saved", json=request.model_dump()).json()["source"] == "saved"
    )
    calls = []

    def queued(task, *, service, request):
        calls.append((task, service, request))
        return b'{"source":"gpu-proof"}'

    monkeypatch.setattr(web, "run_queued_inference", queued)
    result = client.post("/api/infer", json=request.model_dump() | {"device": "cuda"})
    assert result.json()["source"] == "gpu-proof"
    assert calls[0][0] == "ball_refiner_3d" and calls[0][2]["device"] == "cuda"
    assert calls[0][1]["data_root"] == str(service.data_root)
    monkeypatch.delenv("TENNIS_RUN_ID", raising=False)
    with pytest.raises(RuntimeError, match="queue"):
        service.infer(request.model_copy(update={"device": "cuda"}))


def test_review_accepts_zero_noise_event_only_profile(review):
    service, request = review
    augmentation = request.augmentation.model_copy(
        update={
            "noise_p95_px": 0.0,
            "jitter_sigma_px": 0.0,
            "outlier_probability": 0.0,
            "isolated_probability": 0.0,
        }
    )
    request = request.model_copy(update={"augmentation": augmentation})
    client = TestClient(create_app(service))
    response = client.post("/api/preview", json=request.model_dump())
    assert response.status_code == 200
    scene = response.json()["scene"]
    assert scene["audit"]["noise_p95_px"] == 0
    assert (
        not {"gt_2d", "input_2d", "missing_2d", "court_2d", "isolated_missing"}
        & scene.keys()
    )
    mask = np.asarray(scene["missing_3d"])
    np.testing.assert_array_equal(mask, scene["event_missing"])
    np.testing.assert_allclose(
        np.asarray(scene["input_3d"])[~mask],
        np.asarray(scene["gt_3d"])[~mask],
        atol=1e-4,
    )
    assert response.json()["schema"] == "ball_refiner_3d.event_review.v2"
    html = client.get("/").text
    assert (
        'id="view-2d"' not in html
        and 'id="camera"' not in html
        and 'id="graph-2d"' not in html
    )
