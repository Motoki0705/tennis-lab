"""Shared dataset completion markers over immutable clip-store exports."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml

from src.tennis_scene.ball_event_schema import BALL_EVENT_FIELDS
from src.tennis_scene.ball_events.annotation import annotation_path
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.pipeline.components.events.event_detection import EVENT_DETECTION
from src.tennis_scene.pipeline.orchestration.clip_inputs import DatasetClipInputs
from src.tennis_scene.pipeline.provenance.appearance_media import (
    APPEARANCE_MEDIA,
    appearance_media_identity,
    require_appearance_media,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.recipes.registry import (
    ECPOSE_RECIPE,
    FASTHMR_RECIPE,
    STANDARD_RECIPE,
    RecipeName,
    parse_recipe,
)
from src.tennis_scene.pipeline.runtime.errors import ReconstructionUnavailable
from src.tennis_scene.pipeline.runtime.model_assets import file_identity
from src.tennis_scene.pipeline.storage.clip_store import clip_store_lock
from src.tennis_scene.pipeline.storage.scene_export import validate_scene_export
from src.tennis_scene.pipeline.storage.scene_index import (
    annotation_scene_path,
    indexed_scene_path,
    read_component_descriptor,
)
from src.tennis_scene.pipeline.storage.scene_pointers import (
    require_stable_scene_pointers,
    stable_scene_pointers,
)
from src.tennis_scene.player_identity_schema import PLAYER_IDENTITY_FIELDS
from src.tennis_scene.schema import (
    SCENE_MASK_FIELDS,
    SCENE_REASON_FIELDS,
    SceneResult,
    validate_scene_result_arrays,
)
from src.utils.inference_recording import span
from src.utils.io import save_json_atomic, utc_now_iso

if TYPE_CHECKING:
    from src.tennis_scene.generate_dataset.manifest import DatasetClipRecord

ANNOTATION_SCHEMA_VERSION = 1
DECLARED_PIPELINE_CONTRACT = "declared_components_v1"


def _publication_recipe(identity: Mapping[str, object]) -> RecipeName:
    return parse_recipe(identity.get("recipe", STANDARD_RECIPE)) if identity.get("schema") == "declared_component_pipeline_v1" else STANDARD_RECIPE


def scene_array_manifest(result: SceneResult) -> dict[str, dict[str, object]]:
    """Shape/dtype of every present scene array, recorded in ``annotation.json``."""
    arrays: dict[str, np.ndarray | None] = {
        "court_kp": result.court_kp,
        "court_vis": result.court_vis,
        "player_position": result.player_position,
        "player_yaw": result.player_yaw,
        "smpl_body_pose": result.smpl_body_pose,
        "smpl_global_orient": result.smpl_global_orient,
        "smpl_betas": result.smpl_betas,
        "smpl_vertices_local": result.smpl_vertices_local,
        "gvhmr_aligned_player_position": result.gvhmr_aligned_player_position,
        "gvhmr_aligned_player_yaw": result.gvhmr_aligned_player_yaw,
        "gvhmr_aligned_smpl_global_orient": (result.gvhmr_aligned_smpl_global_orient),
        "gvhmr_aligned_smpl_vertices_local": (result.gvhmr_aligned_smpl_vertices_local),
        "ball_uv": result.ball_uv,
        "ball_vis": result.ball_vis,
        "ball_3d": result.ball_3d,
        "human_kp_2d": result.human_kp_2d,
        "human_kp_vis": result.human_kp_vis,
        "player_track_ids": result.player_track_ids,
        "player_kp_3d": result.player_kp_3d,
    }
    arrays.update({name: getattr(result, name)
                   for name in (*SCENE_MASK_FIELDS, *SCENE_REASON_FIELDS, *BALL_EVENT_FIELDS, *PLAYER_IDENTITY_FIELDS)})
    return {
        name: {"shape": list(array.shape), "dtype": str(array.dtype)}
        for name, array in arrays.items()
        if array is not None
    }


def validate_dataset_result(result: SceneResult, record: DatasetClipRecord) -> None:
    validate_scene_result_arrays(result)
    problems: list[str] = []
    expected_n = record.num_cameras
    expected_t = record.num_frames
    if result.num_frames != expected_t:
        problems.append(f"num_frames {result.num_frames} != {expected_t}")
    if abs(result.fps - record.fps) > 0.01:
        problems.append(f"fps {result.fps} != {record.fps}")
    if (result.width, result.height) != (record.width, record.height):
        problems.append(
            f"resolution {result.width}x{result.height} != "
            f"{record.width}x{record.height}"
        )

    required_shapes: dict[str, tuple[int | None, ...]] = {
        "court_kp": (expected_n, expected_t, None, 2),
        "court_vis": (expected_n, expected_t, None),
        "player_position": (None, expected_t, 3),
        "player_yaw": (None, expected_t),
        "human_kp_2d": (None, expected_n, expected_t, 17, 2),
        "human_kp_vis": (None, expected_n, expected_t, 17),
    }
    if result.schema_version < 2 or result.metadata.get("pipeline_contract") != DECLARED_PIPELINE_CONTRACT:
        problems.append(f"only {DECLARED_PIPELINE_CONTRACT} scene v2 through v5 results are published, got "
                        f"schema v{result.schema_version} / {result.metadata.get('pipeline_contract')!r}")
    # A v2 scene always carries ball arrays; disabled features are all-invalid masks.
    required_shapes.update({"ball_uv": (expected_n, expected_t, 2), "ball_vis": (expected_n, expected_t), "ball_3d": (expected_t, 3)})
    for name, expected_shape in required_shapes.items():
        value = getattr(result, name)
        if value is None:
            problems.append(f"required pseudo-label array {name!r} is missing")
            continue
        actual_shape = tuple(int(size) for size in value.shape)
        if len(actual_shape) != len(expected_shape) or any(
            expected is not None and actual != expected
            for actual, expected in zip(actual_shape, expected_shape, strict=False)
        ):
            problems.append(f"{name} shape {actual_shape} != {expected_shape}")
        if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
            problems.append(f"{name} contains non-finite values")

    if result.player_position.shape[0] != result.player_yaw.shape[0]:
        problems.append("player_position and player_yaw player counts differ")
    if result.human_kp_2d is not None and (
        result.human_kp_2d.shape[0] != result.player_position.shape[0]
    ):
        problems.append("human_kp_2d and player_position player counts differ")
    if problems:
        raise ValueError(
            f"pseudo annotation for {record.clip_id!r} violates the dataset "
            f"contract: {'; '.join(problems)}"
        )


def _required_publication_components(inputs: DatasetClipInputs, identity: Mapping[str, object],
                                     *, index: dict[str, Any] | None = None) -> dict[str, Any]:
    # Custom SceneRunner identities retain their own declared output contract.
    if identity.get('schema') != 'declared_component_pipeline_v1':
        return {}
    from src.tennis_scene.pipeline.orchestration.body_artifacts import (
        require_current_body_artifacts,
    )

    root = inputs.scene_dir
    document = json.loads((root / 'scene.json').read_text()) if index is None else index
    reference = document['artifacts']['scene_assembly']
    recipe = _publication_recipe(identity)
    fasthmr_settings = None
    if recipe == FASTHMR_RECIPE:
        models, overrides = identity.get('models'), identity.get('component_overrides')
        if not isinstance(models, Mapping) or recipe not in models or not isinstance(overrides, Mapping):
            raise ValueError('FastHMR publication requires declared model settings')
        fasthmr_settings = overrides.get(recipe, {'recipe': recipe, 'models': models[recipe]})
    required: dict[str, Any] = require_current_body_artifacts(
        root, reference, recipe=recipe, fasthmr_settings=fasthmr_settings, index=document,
    )
    required["scene_assembly"] = reference
    event_settings = identity.get(EVENT_DETECTION)
    if isinstance(event_settings, Mapping):
        event_ref = document["exports"]["scene"]["inputs"].get(EVENT_DETECTION)
        if not isinstance(event_ref, dict) or (event_ref["schema"], event_ref["version"]) not in {("scene_result", 3), ("scene_result", 4)}:
            raise ValueError("Publication requires an event_detection SceneResult v3 or v4 export")
        event = read_component_descriptor(root, event_ref, node=EVENT_DETECTION, source_sha256=document["source_sha256"])
        if event["identity"].get("implementation") != identity["code_sha256"]:
            raise ValueError("Published event_detection implementation differs from its declared source identity")
        actual = event["identity"]["settings"]
        expected = {key: value for key, value in event_settings.items()
                    if key != "match_directory"}
        if (event["dependencies"].get("scene") != reference
                or {key: value for key, value in actual.items() if key != "models"} != expected):
            raise ValueError("Published scene differs from its declared event_detection inputs or settings")
        required[EVENT_DETECTION] = event_ref
    if recipe == ECPOSE_RECIPE:
        from src.tennis_scene.pipeline.orchestration.ecpose_artifacts import (
            require_current_ecpose_artifacts,
        )

        required.update(require_current_ecpose_artifacts(root.resolve(), document, inputs.camera_ids, identity))
    if "people_models" in identity:
        from src.tennis_scene.pipeline.orchestration.people_artifacts import (
            require_current_people_artifacts,
        )

        settings = identity.get("settings")
        observations = settings.get("person_observations") if isinstance(settings, Mapping) else None
        if not isinstance(observations, Mapping) or type(observations.get("enabled")) is not bool:
            raise ValueError("Publication requires the people observation setting")
        if observations["enabled"]:
            required.update(require_current_people_artifacts(root.resolve(), document, inputs.camera_ids, identity))
    if APPEARANCE_MEDIA in identity:
        node = "player_association"
        reference = document["artifacts"][node]
        descriptor = read_component_descriptor(root, reference, node=node, source_sha256=document["source_sha256"])
        require_appearance_media(descriptor, identity[APPEARANCE_MEDIA])
        required[node] = reference
    return required


def _required_scene_components(inputs: DatasetClipInputs, identity: Mapping[str, object],
                               *, index: dict[str, Any] | None = None) -> dict[str, Any]:
    """Admit shared sides first, then verify the other required scene components."""
    if "video_court_side_digest" not in identity:
        return _required_publication_components(inputs, identity, index=index)
    from src.tennis_scene.pipeline.video_court_side.component import (
        SharedCourtSideModule,
    )
    from src.tennis_scene.pipeline.video_court_side.inputs import PinnedSideInputs

    clip = inputs.record.clip_id
    clips = identity.get("video_court_side_clips")
    if not isinstance(clips, Mapping) or clip not in clips:
        raise ValueError(f"Clip missing from shared court side publication: {clip}")
    expected = {"artifact_digest": identity["video_court_side_digest"], "unobservable_policy": identity["video_court_side_unobservable_policy"],
                "court_unobservable_policy": identity["video_court_unobservable_policy"], **clips[clip]}
    if expected["status"] == "failed":
        raise ReconstructionUnavailable(expected["reason"], f"{clip}: {expected.get('detail', expected['reason'])}", diagnostics=expected)
    root = inputs.scene_dir
    index = json.loads((root / "scene.json").read_text()) if index is None else index
    videos = index["source"]["videos"]
    if index["source"]["clip_id"] != clip or {v["camera_id"]: v["sha256"] for v in videos} != inputs.media_sha256:
        raise ValueError(f"Published shared court side belongs to a different clip or media: {clip}")
    ref = index["artifacts"]["court_side"]
    descriptor = read_component_descriptor(root, ref, node="court_side", source_sha256=index["source_sha256"])
    if descriptor["provenance"].get("origin") != "component":
        raise ValueError("Published shared court side requires component origin")
    component = descriptor["identity"]
    if (component.get("settings") != expected or component.get("implementation") != identity["code_sha256"]
            or component.get("component_class") != f"{SharedCourtSideModule.__module__}.{SharedCourtSideModule.__qualname__}"
            or ref["execution_key"] != document_digest(component)):
        raise ValueError(f"Published court side disagrees with the shared decision or policy: {clip}")
    evidence = expected.get("evidence", "ball")
    if evidence not in ("ball", "player"):
        raise ValueError(f"Invalid shared court side evidence for publication ({clip})")
    PinnedSideInputs.from_store(root, evidence=evidence, index=index).verify_arrays()
    return {**_required_publication_components(inputs, identity, index=index), "court_side": ref}


def _clip_publication_identity(inputs: DatasetClipInputs, identity: Mapping[str, object]) -> Mapping[str, object]:
    event = identity.get(EVENT_DETECTION)
    if isinstance(event, Mapping) and "match_directory" in event:
        annotation = annotation_path(Path(event["match_directory"]), inputs.record.clip_id)
        identity = {**identity, EVENT_DETECTION: {**event, "annotation_sha256": file_identity(annotation)["sha256"]}}
    if identity.get("bind_appearance_media") is True:
        return {**identity, APPEARANCE_MEDIA: appearance_media_identity(inputs.camera_ids, inputs.video_paths)}
    return identity


def has_linked_annotation(root: Path) -> bool:
    """Check whether the current completion marker belongs to a linked video."""
    with stable_scene_pointers(root):
        try:
            marker = json.loads((root / "annotation.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return False
    return "player_identity_links_sha256" in marker


def completed_annotation(inputs: DatasetClipInputs, publication_identity: Mapping[str, object], *,
                         overwrite: bool = False, replace_linked_video: bool = False) -> Path | None:
    """Return a reusable marker, rejecting stale inputs/settings as before."""
    destination = inputs.scene_dir / "annotation.json"
    with stable_scene_pointers(destination.parent):
        if not destination.exists() or overwrite:
            return None
    from src.tennis_scene.archive import load_scene_result

    with clip_store_lock(destination.parent):
        require_stable_scene_pointers(destination.parent)
        if not destination.exists():
            return None
        publication_identity = _clip_publication_identity(inputs, publication_identity)
        marker = json.loads(destination.read_text())
        unlinking = "player_identity_linking" not in publication_identity and "player_identity_links_sha256" in marker
        if unlinking and not replace_linked_video:
            raise ValueError("Use run_video_batch for all video clips to replace a linked publication")
        digest_key = "base_publication_identity_sha256" if unlinking else "publication_identity_sha256"
        if (marker.get(digest_key) != document_digest(publication_identity)
                or marker.get("clip_manifest_sha256") != inputs.manifest_sha256
                or marker.get("media_sha256") != inputs.media_sha256):
            raise ValueError("Stale annotation inputs/model/settings; use overwrite=true")
        if unlinking:
            return None
        required = _required_scene_components(inputs, publication_identity)
        scene = load_scene_result(annotation_scene_path(destination.parent, marker, required_components=required))
        validate_dataset_result(scene, inputs.record)
        if marker.get("arrays") != scene_array_manifest(scene):
            raise ValueError("Annotation arrays disagree with the published scene")
        inputs.snapshot.assert_unchanged()
    return destination


def _pipeline_config_snapshot(pipeline_config_yaml: str, match_directory: Path) -> bytes:
    configuration = yaml.safe_load(pipeline_config_yaml)
    if not isinstance(configuration, dict):
        raise ValueError("The expanded pipeline configuration must be a mapping")
    root_settings = configuration.pop("paths", {})
    if not isinstance(root_settings, dict):
        raise ValueError("Pipeline path roots must be a mapping")
    roots = [("match", match_directory)]
    for name, value in root_settings.items():
        path = Path(value)
        if not path.is_absolute():
            raise ValueError(f"Expanded pipeline path root must be absolute: {name}")
        roots.append((name, path))
    roots.sort(key=lambda root: len(root[1].parts), reverse=True)

    def relocate(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: relocate(item) for key, item in value.items()}
        if isinstance(value, list):
            return [relocate(item) for item in value]
        if isinstance(value, str) and (path := Path(value)).is_absolute():
            for root_name, root in roots:
                if path.is_relative_to(root):
                    return {"root": root_name, "path": path.relative_to(root).as_posix()}
            raise ValueError("Expanded pipeline configuration contains an undeclared absolute path")
        return value

    document = {
        "schema": "tennis_scene.pipeline_config",
        "schema_version": 1,
        "path_roots": sorted(name for name, _ in roots),
        "settings": relocate(configuration),
    }
    return (json.dumps(document, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()


def annotation_document(inputs: DatasetClipInputs, result: SceneResult, *, pipeline_config_yaml: str,
                        publication_identity: Mapping[str, object], expected_scene: Path | None = None,
                        index: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate an export snapshot and prepare its marker under the clip-store lock."""
    from src.tennis_scene.pipeline.storage.scene_index import resolve_indexed_scene

    destination = inputs.scene_dir
    publication_identity = _clip_publication_identity(inputs, publication_identity)
    validate_dataset_result(result, inputs.record)
    inputs.snapshot.assert_unchanged()
    required = _required_scene_components(inputs, publication_identity, index=index)
    scene_path = (
        indexed_scene_path(destination / "scene.json", required_components=required)
        if index is None else resolve_indexed_scene(index, destination.resolve(), required_components=required)
    )
    if expected_scene is not None and scene_path != expected_scene.resolve():
        raise ValueError("Cannot publish a superseded scene export")
    validate_scene_export(result, scene_path)
    config_bytes = _pipeline_config_snapshot(pipeline_config_yaml, inputs.clip_dir.parent.parent)
    config_path = destination / "configs" / f"{hashlib.sha256(config_bytes).hexdigest()}.yaml"
    if not config_path.exists():
        config_path.parent.mkdir(exist_ok=True)
        temporary = config_path.with_suffix(".yaml.tmp")
        temporary.write_bytes(config_bytes)
        temporary.replace(config_path)
    elif config_path.read_bytes() != config_bytes:
        raise ValueError(f"Content-addressed pipeline config was modified: {config_path}")
    marker = {
        "version": ANNOTATION_SCHEMA_VERSION, "clip_id": inputs.record.clip_id, "generator": "src.tennis_scene",
        "generated_at": utc_now_iso(), "scene_result": str(scene_path.relative_to(destination.resolve())),
        "scene_index": "scene.json", "pipeline_config": str(config_path.relative_to(destination)),
        "clip_manifest_sha256": inputs.manifest_sha256, "arrays": scene_array_manifest(result),
        "scene_schema_version": result.schema_version, "result_status": result.metadata["status"],
        "validity_statistics": result.metadata["validity_statistics"],
        "publication_identity_sha256": document_digest(publication_identity),
        "media_sha256": dict(inputs.media_sha256),
    }
    if "player_identity_linking" in publication_identity:
        marker["base_publication_identity_sha256"] = document_digest(
            {key: value for key, value in publication_identity.items() if key != "player_identity_linking"}
        )
    return marker


def publish_annotation(inputs: DatasetClipInputs, result: SceneResult, *, pipeline_config_yaml: str,
                       publication_identity: Mapping[str, object], expected_scene: Path | None = None) -> Path:
    """Validate a complete clip and atomically publish its dataset marker."""
    destination = inputs.scene_dir
    with span("publication"), clip_store_lock(destination):
        require_stable_scene_pointers(destination)
        annotation = annotation_document(
            inputs, result, pipeline_config_yaml=pipeline_config_yaml,
            publication_identity=publication_identity, expected_scene=expected_scene,
        )
        inputs.snapshot.assert_unchanged()
        marker = destination / "annotation.json"
        save_json_atomic(annotation, marker)
        (destination / "failure.json").unlink(missing_ok=True)
        return marker


def record_annotation_failure(clip_dir: Path, clip_id: str, error: Exception) -> str:
    """Record failure only for the affected clip; never publish completion."""
    layout = MatchLayout(clip_dir.parent.parent)
    path = layout.clip_scene_dir(clip_dir.name) / "failure.json"
    layout.relative(path)
    message = f"{type(error).__name__}: {error}"
    save_json_atomic({"clip_id": clip_id, "failed_at": utc_now_iso(), "error": message}, path)
    return message
