"""Unit tests for the BLCS inference service catalog, scenes, and inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.tasks.blcs.model_io.checkpoints import load_checkpoint_model
from src.tasks.blcs.visualization.inference.service import (
    InferenceService,
    derive_checkpoint_metadata,
    forms_for_model,
)
from src.utils.paths import PROJECT_ROOT
from tests.support.tasks.blcs.visualization.inference.inference_service_fixtures import (
    MULTI_FORMS,
    REFERENCE_SINGLE_FORMS,
    SINGLE_FORMS,
    _build_dataset,
    _service,
    _single_checkpoint,
    _trajectory_config,
)

REPO_ROOT = Path("/home/kamimura/projects/tennis-lab")
REAL_DATA_ROOT = REPO_ROOT / "data"
REAL_CHECKPOINTS_ROOT = REPO_ROOT / "ckpt" / "blcs"
_AUGMENTATION_CONFIG = (
    Path(__file__).resolve().parents[6]
    / "src/tasks/blcs/configs/data/_augmentation.yaml"
)

REFERENCE_MULTI_FORMS = ("multi_object_camera_view_v2",)


# --------------------------------------------------------------------- configs


# ------------------------------------------------------------------ scene data


def _fail_load(*args: object, **kwargs: object) -> None:
    pytest.fail("no predictor may be loaded during request validation")


# ------------------------------------------------------------------- metadata


def test_derive_checkpoint_metadata_rejects_selector_mismatch() -> None:
    with pytest.raises(ValueError, match="physical_v1"):
        derive_checkpoint_metadata(
            _trajectory_config(name="blcs_multiview_axial", selector="camera_view_v2")
        )


def test_derive_checkpoint_metadata_rejects_unknown_model_and_scene_dir() -> None:
    unknown = _trajectory_config(name="blcs_unknown", selector="physical_v1")
    with pytest.raises(ValueError, match="Unsupported BLCS checkpoint model name"):
        derive_checkpoint_metadata(unknown)
    mismatched = _trajectory_config(
        name="blcs_multiview_axial",
        selector="physical_v1",
        scene_dir="blcs/multi_object",
        input_profile="multiview",
    )
    with pytest.raises(ValueError, match="contradicts model.name"):
        derive_checkpoint_metadata(mismatched)


@pytest.mark.parametrize(
    ("name", "selector", "expected"),
    [("blcs_multiview_axial", "physical_v1", SINGLE_FORMS)],
)
def test_forms_for_model_maps_every_model_to_its_forms(
    name: str,
    selector: str,
    expected: tuple[str, ...],
) -> None:
    assert forms_for_model(name, selector) == expected


# -------------------------------------------------------------------- catalog


def test_named_single_object_snapshot_remains_a_single_object_model() -> None:
    config = _trajectory_config(
        name="blcs_multiview_axial",
        selector="physical_v1",
        scene_dir="blcs/single_object-physics-v3-frozen",
    )
    metadata = derive_checkpoint_metadata(config)
    assert metadata["runnable"] is True
    assert metadata["object_mode"] == "single"


# ---------------------------------------------------------------------- scenes


# ------------------------------------------------------- request validation


def test_validate_inference_request_resolves_without_loading_a_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _build_dataset(tmp_path)
    reference = _single_checkpoint(tmp_path)
    service = _service(tmp_path)
    monkeypatch.setattr(service, "_load_predictor", _fail_load)
    resolved = service.validate_inference_request(
        checkpoint=reference,
        form="single_object",
        scene_id="scene_000000",
        cameras=[0],
        device="cpu",
    )
    assert resolved.cameras == (0,)
    assert resolved.window == 4
    assert resolved.reference_camera_id is None
    assert resolved.device_key == "cpu"
    assert resolved.warnings == ()


def test_validate_inference_request_rejects_bad_requests_before_model_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _build_dataset(tmp_path)
    reference = _single_checkpoint(tmp_path)
    service = _service(tmp_path)
    monkeypatch.setattr(service, "_load_predictor", _fail_load)
    base: dict[str, Any] = {
        "checkpoint": reference,
        "form": "single_object",
        "scene_id": "scene_000000",
        "device": "cpu",
    }
    with pytest.raises(ValueError, match="Unknown checkpoint"):
        service.validate_inference_request(**{**base, "checkpoint": "missing.ckpt"})
    with pytest.raises(ValueError, match="Unknown scene form"):
        service.validate_inference_request(**{**base, "form": "nope"})
    with pytest.raises(ValueError, match="cannot run form"):
        service.validate_inference_request(**{**base, "form": "multi_object"})
    with pytest.raises(ValueError, match="outside 0"):
        service.validate_inference_request(**{**base, "cameras": [9]})
    assert service.validate_inference_request(
        **{**base, "cameras": [0, 1]}
    ).cameras == (0, 1)
    with pytest.raises(ValueError, match="must be a positive integer"):
        service.validate_inference_request(**{**base, "cameras": [0], "window": 0})
    with pytest.raises(ValueError, match="reference_camera_id=null"):
        service.validate_inference_request(
            **{**base, "cameras": [0], "reference_camera_id": "cam_0"}
        )
    with pytest.raises(ValueError, match="CUDA"):
        service.validate_inference_request(
            **{**base, "cameras": [0], "device": "cuda:99"}
        )


def test_validate_inference_request_warns_on_window_clamp_and_shrink(
    tmp_path: Path,
) -> None:
    _build_dataset(tmp_path)
    reference = _single_checkpoint(tmp_path)
    service = _service(tmp_path)
    clamped = service.validate_inference_request(
        checkpoint=reference,
        form="single_object",
        scene_id="scene_000000",
        cameras=[0],
        device="cpu",
        window=999,
    )
    assert clamped.window == 8
    assert any("clamped" in warning for warning in clamped.warnings)
    shrunk = service.validate_inference_request(
        checkpoint=reference,
        form="single_object",
        scene_id="scene_000000",
        cameras=[0],
        device="cpu",
        window=2,
    )
    assert shrunk.window == 2
    assert any("smaller than trained clip length" in w for w in shrunk.warnings)


# -------------------------------------------------------------------- inference


# --------------------------------------------- canonical dataset integration


# ----------------------------------------------------------- local data


@pytest.mark.local_data
def test_real_curated_checkpoints_include_a_strictly_loadable_predictor() -> None:
    if not (REAL_CHECKPOINTS_ROOT.is_dir() and (REAL_DATA_ROOT / "blcs").is_dir()):
        pytest.skip("Local BLCS checkpoints or datasets are unavailable.")
    service = InferenceService(
        PROJECT_ROOT / "outputs" / "blcs",
        REAL_CHECKPOINTS_ROOT,
        REAL_DATA_ROOT,
    )
    catalog = service.catalog()
    assert catalog["checkpoints"]
    runnable = [
        entry for entry in catalog["checkpoints"]
        if entry["root"] == "checkpoints" and entry["runnable"]
    ]
    assert runnable, "Curated BLCS weights must include a working deployment model"
    for entry in runnable:
        binding, _ = load_checkpoint_model(Path(entry["path"]))
        del binding
    for entry in catalog["checkpoints"]:
        if entry["runnable"]:
            assert entry["model_name"] == "blcs_multiview_axial"
            assert entry["allowed_forms"] == ["single_object"]
            assert entry["court_keypoint_selector"] == "physical_v1"
        else:
            assert entry["unavailable_reason"]


@pytest.mark.local_data
@pytest.mark.parametrize(
    "form",
    SINGLE_FORMS + REFERENCE_SINGLE_FORMS + MULTI_FORMS + REFERENCE_MULTI_FORMS,
)
def test_real_form_scene_payloads(form: str) -> None:
    form_dir = REAL_DATA_ROOT / "blcs" / form
    if not (form_dir / "scenes").is_dir():
        pytest.skip(f"Local BLCS form {form!r} is unavailable.")
    service = InferenceService(
        PROJECT_ROOT / "outputs" / "blcs",
        REAL_CHECKPOINTS_ROOT,
        REAL_DATA_ROOT,
    )
    listing = service.scenes(form=form, limit=1)
    assert listing["total"] >= 1
    scene_id = listing["scenes"][0]["id"]
    payload = service.scene(form=form, scene_id=scene_id)
    gt = payload["gt"]
    assert gt["tracks"] == payload["num_balls"]
    assert payload["frame_count"] == gt["frames"]
    assert len(gt["positions"]) == gt["frames"] * gt["tracks"] * 3
    assert len(gt["active"]) == gt["frames"] * gt["tracks"]
