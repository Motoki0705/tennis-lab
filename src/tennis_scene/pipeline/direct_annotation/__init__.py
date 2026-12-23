"""Pinned direct-annotation settings and independent scene/publication receipts."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from src.tennis_scene.archive import load_scene_result
from src.tennis_scene.pipeline.components.events.event_detection import EVENT_DETECTION
from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.pipeline.imports.fixed_geometry import FixedGeometryImporter
from src.tennis_scene.pipeline.imports.video_ball_annotations import (
    BallAnnotationImporter,
)
from src.tennis_scene.pipeline.orchestration.body_artifacts import (
    require_current_body_artifacts,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.scene_index import indexed_scene_path
from src.tennis_scene.schema import SceneResult
from src.utils.checksum import dual_sha256
from src.utils.io import json_value, write_json_atomic

if TYPE_CHECKING:
    from src.submodules.configuration import InferencePrecision
    from src.tasks.annotation.scene_workflow import SceneAnnotationWorkflow
    from src.tasks.base.annotation.paths import AnnotationLayout
    from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
    from src.tennis_scene.pipeline.runtime.model_assets import PeopleModelConfig


@dataclass(frozen=True)
class DirectAnnotationConfig:
    request: Path
    request_sha256: str
    bundle: Path
    bundle_sha256: str
    court_detection: Literal["stored_artifact", "verified_calibration_frame0"]
    publish_dataset: bool
    resume: Literal["workflow", "publication"]

    def workflow(
        self, source: ClipSource, layout: AnnotationLayout
    ) -> SceneAnnotationWorkflow:
        from src.tasks.annotation.scene_workflow import (
            SceneAnnotationRequest,
            SceneAnnotationWorkflow,
        )

        if dual_sha256(self.request) != self.request_sha256:
            raise ValueError("Scene annotation request checksum mismatch")
        request = SceneAnnotationRequest.model_validate_json(self.request.read_bytes())
        if request.configuration.publish_dataset != self.publish_dataset:
            raise ValueError(
                "Dataset publication selection differs from the pinned request"
            )
        videos = request.configuration.videos
        by_camera = {v.annotation.source.camera_id: v for v in videos}
        if len(by_camera) != len(videos) or set(by_camera) != set(source.camera_ids):
            raise ValueError(
                "Scene annotation request must contain exactly one input per source camera"
            )
        expected = {c: v.annotation for c, v in by_camera.items()}
        # Validate the caller's pinned camera/frame identities before any worker starts.
        BallAnnotationImporter(
            {c: Path(v.path) for c, v in by_camera.items()}, expected
        ).validate_source(source)
        if any(
            Path(by_camera[v.camera_id].path).resolve() != v.path for v in source.videos
        ):
            raise ValueError("Scene and annotation original video paths differ")
        return SceneAnnotationWorkflow(layout, request)

    def geometry(self) -> FixedGeometryImporter:
        return FixedGeometryImporter(
            self.bundle, self.bundle_sha256, self.court_detection
        )


def _person_precision(people: PeopleModelConfig) -> dict[str, InferencePrecision]:
    return {
        "dino_detector" if people.detector == "dino" else "rfdetr_l": people.detector_runtime.precision,
        "vitpose" if people.pose == "vitpose-h" else "rtmpose_x": people.pose_runtime.precision,
    }


def scene_settings(config: PipelineRuntimeConfig) -> dict[str, Any]:
    """Settings that the saved scene was computed with.

    The receipt checks the direct annotation inputs separately. Execution modes
    choose between running and loading a component, not its result.
    """
    settings: dict[str, Any] = json_value(config.processing_settings)
    for name in ("direct_annotation", "execution"):
        del settings[name]
    # Replace the pipeline section with the full parameters, which have their own YAML.
    settings["player_association"] = {
        **settings["player_association"], **json_value(config.player_association),
    }
    return settings


def scene_receipt(
    store: ClipStore,
    config: DirectAnnotationConfig,
    request_digest: str,
    archive: Path,
    *,
    people: PeopleModelConfig,
    settings: Mapping[str, Any],
    model_identity: str | None = None,
    event_settings: Mapping[str, Any] | None = None,
) -> dict[str, object]:
    node = "scene_assembly" if event_settings is None else EVENT_DETECTION
    result: dict[str, object] = {
        "status": "complete",
        "source_sha256": store.source_key,
        "request_sha256": request_digest,
        "bundle_sha256": config.bundle_sha256,
        "court_detection": config.court_detection,
        "person_precision": _person_precision(people),
        "settings": settings,
        **({"model_identity": model_identity} if model_identity is not None else {}),
        "scene_artifact": json_value(store.references()[node]),
        **({EVENT_DETECTION: event_settings} if event_settings is not None else {}),
        "archive": str(archive),
        "archive_sha256": dual_sha256(archive),
        "metadata_sha256": dual_sha256(archive.with_suffix(".metadata.json")),
    }
    write_json_atomic(store.root / "scene-completion.json", result)
    return result


def saved_scene(
    store: ClipStore,
    config: DirectAnnotationConfig,
    request_digest: str,
    *,
    people: PeopleModelConfig,
    settings: Mapping[str, Any],
    model_identity: str | None = None,
    event_settings: Mapping[str, Any] | None = None,
    code_identity: str | None = None,
) -> tuple[SceneResult, dict[str, object]]:
    receipt = json.loads((store.root / "scene-completion.json").read_text())
    references = store.references()
    node = "scene_assembly" if event_settings is None else EVENT_DETECTION
    if (
        receipt["status"] != "complete"
        or receipt["source_sha256"] != store.source_key
        or receipt["request_sha256"] != request_digest
        or receipt["bundle_sha256"] != config.bundle_sha256
        or receipt["court_detection"] != config.court_detection
        or receipt.get(EVENT_DETECTION) != event_settings
        or document_digest(receipt["scene_artifact"])
        != document_digest(json_value(references.get(node)))
    ):
        raise ValueError("Saved scene completion differs from the selected workflow")
    saved_precision = receipt.get("person_precision")
    requested_precision = _person_precision(people)
    if saved_precision != requested_precision:
        raise ValueError(
            "Saved scene person precision differs from the selected workflow "
            f"(saved {saved_precision!r}, requested {requested_precision!r})"
        )
    if receipt.get("model_identity") != model_identity:
        raise ValueError("Saved scene model identity differs from the selected workflow")
    if event_settings is not None:
        event_identity = store.descriptor(references[node])["identity"]
        if code_identity is None or event_identity.get("implementation") != code_identity:
            raise ValueError("Saved event_detection implementation differs from the current source identity")
    if "settings" not in receipt:
        raise ValueError("Saved scene completion has no settings record; run the scene again with resume=workflow")
    saved_settings = receipt["settings"]
    if saved_settings != settings:
        changed = sorted(
            name for name in saved_settings.keys() | settings.keys()
            if name not in saved_settings or name not in settings or saved_settings[name] != settings[name]
        )
        raise ValueError(f"Saved scene settings differ from the selected workflow: {changed}")
    archive = Path(receipt["archive"])
    required = require_current_body_artifacts(store.root, json_value(references["scene_assembly"]))
    required[node] = json_value(references[node])
    if indexed_scene_path(store.root / 'scene.json', required_components=required) != archive.resolve():
        raise ValueError('Saved scene archive differs from its current component export')
    if (
        dual_sha256(archive) != receipt["archive_sha256"]
        or dual_sha256(archive.with_suffix(".metadata.json"))
        != receipt["metadata_sha256"]
    ):
        raise ValueError("Saved scene export changed")
    return load_scene_result(archive), receipt
