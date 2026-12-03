"""Precision cache compatibility and the intentional C3 schema migration."""

from __future__ import annotations

import gzip
import json
import runpy
import tarfile
from dataclasses import replace
from itertools import product
from pathlib import Path
from typing import Any

import pytest

from src.tennis_scene.pipeline.components.ball.ball_detection import BallDetectionModule
from src.tennis_scene.pipeline.components.court.court_kp import CourtKPModule
from src.tennis_scene.pipeline.components.people.identity import PlayerAssociationModule
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionModule,
)
from src.tennis_scene.pipeline.components.people.person_tracking import (
    PersonTrackingModule,
)
from src.tennis_scene.pipeline.components.people.player_selection import (
    PlayerSelectionModule,
)
from src.tennis_scene.pipeline.components.people.pose_estimation import (
    PoseEstimationModule,
)
from src.tennis_scene.pipeline.orchestration.orchestrator import TennisSceneOrchestrator
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.recipes.assets import enabled_model_assets
from src.tennis_scene.pipeline.recipes.standard import standard_definition
from src.tennis_scene.pipeline.runtime.runner import ComponentRunner
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef, ClipStore
from src.utils.checksum import dual_sha256
from src.utils.configuration import PathRole
from src.utils.paths import PROJECT_ROOT

_BASELINE = "dcd6534594f73cca12a45c2d9afaa8ac09d48bc7"
_PHASE2_BASE = "603823383cd941941556cafdcbc98ff67a19f51f"
_PHASE2_BATCHED_TRT = "a42c9f6e75ea982af391010280161ef353cd9dd5"
# Computed through the archived main source identity contract at _PHASE2_BASE.
_PHASE2_MAIN_FP32_CODE_SHA256 = "6022ecaab6f2e390e842acf55b258521ee372cf097a6046bcbca77e56c7e7539"
_BASELINE_STORE = Path(__file__).with_name("fixtures") / "main_fp32_cache.tar.gz"
_PHASE2_SOURCE_BASELINE = Path(__file__).with_name("fixtures") / "phase2_main_source_digests.json.gz"
_FIXTURE_HELPERS = "tests/unit/tennis_scene/pipeline/test_auto_pipeline.py"
_PLAYER_IDENTITY_MANIFEST = "player_identity_linking_cache_compatibility.json"
_CAMERAS = ("cam0", "cam1", "cam2")
_CAMERA_STAGES = (CourtKPModule, BallDetectionModule, PersonDetectionModule,
                  PersonTrackingModule, PlayerSelectionModule, PoseEstimationModule)


def _assert_cache_compatibility(root: Path, patch: pytest.MonkeyPatch) -> None:
    from src.tennis_scene.pipeline.components.people.person_features import (
        PersonAppearanceFeaturesModule,
        PersonPoseFeaturesModule,
    )
    from src.tennis_scene.pipeline.orchestration.clip_inputs import (
        resolve_dataset_clip,
        select_dataset_clips,
    )
    from src.tennis_scene.pipeline.orchestration.dataset_publication import (
        ANNOTATION_RELATIVE_DIR,
        completed_annotation,
        publish_annotation,
    )
    from tests.support.tennis_scene.video_dataset import add_clip

    fixture = runpy.run_path(str(PROJECT_ROOT / _FIXTURE_HELPERS))
    fixture["patch_video_probe"](root, patch)
    dataset = root / "dataset"
    add_clip(dataset, "video_000/clip_000")
    record, = select_dataset_clips(dataset)
    bound = resolve_dataset_clip(dataset, record)
    cfg = fixture["runtime"](root, overrides=("device=cuda",))
    fixture["materialize_assets"](enabled_model_assets(cfg).values(), root, court=cfg.court_kp)
    results = fixture["camera_stages"](*fixture["inputs"]())
    association = fixture["TrackIdentities"](_CAMERAS)

    def process(component: Any, request: Any, models: Any) -> Any:
        value = results[f"{component.io.name}/{request.video.camera_id}"].result
        if isinstance(component, PersonPoseFeaturesModule):
            return replace(value, model_identity=models.identity('pose'),
                           preprocessing_identity=document_digest(component.cache_identity()))
        if isinstance(component, PersonAppearanceFeaturesModule):
            return replace(value, encoder_identity=models.identity('encoder'),
                           preprocessing_identity=document_digest(component.preprocessing_settings()))
        return value

    camera_stages = (*_CAMERA_STAGES, PersonPoseFeaturesModule, PersonAppearanceFeaturesModule)
    for stage in camera_stages:
        if stage is PersonTrackingModule:
            patch.setattr(stage, "process", lambda component, request: results[f"{component.io.name}/{request.video.camera_id}"].result)
        else:
            patch.setattr(stage, "process_with_models", process)
    patch.setattr(PlayerAssociationModule, "process_with_models", lambda _, request, models: association.process(request))
    store_root = bound.clip_dir / ANNOTATION_RELATIVE_DIR
    pipeline = TennisSceneOrchestrator(cfg)
    pipeline.code_identity = _PHASE2_MAIN_FP32_CODE_SHA256
    publication = pipeline.publication_identity()
    scene = pipeline.run(bound.video_paths, video_role=PathRole.DATA, camera_ids=bound.camera_ids,
                         store_root=store_root, clip_id=record.clip_id)
    assert pipeline.last_runner is not None
    assert set(pipeline.last_runner.statuses.values()) == {"executed"}
    marker = publish_annotation(bound, scene, pipeline_config_yaml="device: cuda\n",
                                publication_identity=publication, expected_scene=pipeline.completed_scene_export())
    store = pipeline.last_store
    assert store is not None
    legacy_refs = store.references()

    def no_prediction(*args: Any, **kwargs: Any) -> None:
        pytest.fail("FP32 is expected to adopt the main artifact from disk")

    for loaded_stage in (*camera_stages, PlayerAssociationModule):
        patch.setattr(loaded_stage, "process" if loaded_stage is PersonTrackingModule else "process_with_models", no_prediction)

    for explicit in ((), _precision("fp32")):
        cfg = fixture["runtime"](root, overrides=("device=cuda", *explicit))
        pipeline = TennisSceneOrchestrator(cfg)
        observed_publication = pipeline.publication_identity()
        assert observed_publication["code_sha256"] == _PHASE2_MAIN_FP32_CODE_SHA256
        assert observed_publication == publication
        assert completed_annotation(bound, observed_publication, overwrite=False) == marker
        for source, status in (("execute", "cached"), ("load", "loaded")):
            pipeline.config = replace(cfg, cache_source=source)
            pipeline.run(bound.video_paths, video_role=PathRole.DATA, camera_ids=bound.camera_ids,
                         store_root=store_root, clip_id=record.clip_id)
            assert pipeline.last_runner is not None
            assert set(pipeline.last_runner.statuses.values()) == {status}
            assert pipeline.last_runner.references == legacy_refs

    assert pipeline.last_runner is not None
    clip = pipeline.last_runner.nodes["person_detection/cam0"].context.source
    affected = ("person_detection/cam0", "person_pose_features/cam0")
    keys = {name: {legacy_refs[name].execution_key} for name in affected}
    for precision in ("bf16", "fp16"):
        cfg = fixture["runtime"](root, overrides=("device=cuda", *_precision(precision)))
        mixed = TennisSceneOrchestrator(cfg)
        assert mixed.publication_identity() != publication
        plan = ComponentRunner(standard_definition(cfg, clip, code_identity=mixed.code_identity), store).plan
        plan.references.update({(clip.clip_id, name): ref for name, ref in legacy_refs.items()})
        for name in affected:
            decision = plan.decide((clip.clip_id, name))
            assert decision.action == "execute"
            keys[name].add(document_digest(decision.identity))
    assert all(len(values) == 3 for values in keys.values())


def _precision(precision: str) -> tuple[str, ...]:
    return tuple(f"people_models.runtime.{model}.precision={precision}" for model in ("dino_detector", "vitpose"))


@pytest.fixture(scope="module")
def phase2_sources() -> dict[str, str]:
    with gzip.open(_PHASE2_SOURCE_BASELINE, "rt", encoding="utf-8") as stream:
        baseline = json.load(stream)
    assert baseline["commit"] == _PHASE2_BASE
    assert baseline["patch_commit"] == _PHASE2_BATCHED_TRT
    assert set(baseline["revised_paths"]) == set(baseline["patch_sources"])
    # The live ECPose and FastHMR source digests are covered by the recipe tests.
    return {**baseline["sources"], **baseline["patch_sources"]}


def test_current_fp32_cache_is_adopted_in_execute_and_load_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase2_sources: dict[str, str],
) -> None:
    monkeypatch.setattr("src.tennis_scene.pipeline.orchestration.orchestrator.source_digests", lambda _: phase2_sources)
    _assert_cache_compatibility(tmp_path, monkeypatch)


def test_batched_tensorrt_fp32_compatibility_requires_the_exact_sources(phase2_sources: dict[str, str]) -> None:
    from src.tennis_scene.pipeline.provenance import source_identity

    compatible = source_identity.compatible_source_digests(phase2_sources, standard_recipe=True)
    assert document_digest(compatible) == _PHASE2_MAIN_FP32_CODE_SHA256
    assert source_identity.compatible_source_digests(phase2_sources, tensorrt=True) == phase2_sources
    standard_trt = source_identity.compatible_source_digests(phase2_sources, tensorrt=True, standard_recipe=True)
    for path in ("utils/video/prefetch.py", "utils/configuration/inventory.py"):
        edit = {path: "0" * 64}
        assert source_identity.compatible_source_digests(
            {**phase2_sources, **edit}, standard_recipe=True,
        ) == {**standard_trt, **edit}
    unrelated = {"tennis_scene/schema.py": "a" * 64}
    assert source_identity.compatible_source_digests(
        {**phase2_sources, **unrelated}, standard_recipe=True,
    ) == {**compatible, **unrelated}


def test_exact_precision_patch_compatibility_does_not_hide_later_changes(tmp_path: Path) -> None:
    from src.tennis_scene.pipeline.provenance import source_identity

    with tarfile.open(_BASELINE_STORE) as bundle:
        bundle.extractall(tmp_path, filter="data")
    saved = json.loads((tmp_path / "baseline.json").read_text(encoding="utf-8"))
    assert saved["commit"] == _BASELINE
    baseline = saved["source_digests"]
    assert document_digest(baseline) == saved["publication"]["code_sha256"]
    manifest = Path(source_identity.__file__).with_name("fp32_cache_compatibility.json")
    compatible = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    snapshot = {**baseline, **{path: versions["after"] for path, versions in compatible.items()}}
    assert source_identity.compatible_source_digests(snapshot) == baseline
    edited_patch = {**snapshot, "tennis_scene/pipeline/source_identity.py": "0" * 64}
    assert source_identity.compatible_source_digests(edited_patch) == edited_patch
    unrelated_edit = {"tennis_scene/schema.py": "0" * 64}
    assert source_identity.compatible_source_digests({**snapshot, **unrelated_edit}) == {**baseline, **unrelated_edit}


@pytest.fixture(scope="module")
def live_sources() -> dict[str, str]:
    from src.tennis_scene.pipeline.provenance import source_identity

    digests: dict[str, str] = source_identity.source_digests(PROJECT_ROOT / "src")
    return digests


@pytest.fixture(scope="module")
def player_identity_linking_sources(live_sources: dict[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    from src.tennis_scene.pipeline.provenance import source_identity

    manifest = Path(source_identity.__file__).with_name(_PLAYER_IDENTITY_MANIFEST)
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    outside_patch = {path: digest for path, digest in live_sources.items() if path not in files}
    reviewed = outside_patch | {path: pair["after"] for path, pair in files.items()}
    baseline = outside_patch | {path: pair["before"] for path, pair in files.items() if pair["before"] is not None}
    return reviewed, baseline


@pytest.fixture(scope="module")
def sources_before_player_identity_linking(
    player_identity_linking_sources: tuple[dict[str, str], dict[str, str]],
) -> dict[str, str]:
    # Older compatibility tests start before the complete player identity patch.
    _, baseline = player_identity_linking_sources
    return baseline


def test_exact_player_identity_linking_patch_preserves_upstream_source_identity(
    player_identity_linking_sources: tuple[dict[str, str], dict[str, str]],
) -> None:
    from src.tennis_scene.pipeline.provenance import source_identity

    reviewed, baseline = player_identity_linking_sources
    pointers = "tennis_scene/pipeline/storage/scene_pointers.py"
    features = "tennis_scene/pipeline/components/people/player_identity_features.py"
    edited = {**reviewed, pointers: "0" * 64}
    for trt in (False, True):
        flags = dict(standard_recipe=True, standard_people=True, tensorrt=trt)
        expected = source_identity.compatible_source_digests(baseline, **flags)
        assert source_identity.compatible_source_digests(reviewed, **flags) == expected
        distinct = source_identity.compatible_source_digests(edited, **flags)
        assert distinct[pointers] == edited[pointers]
        assert distinct[features] == reviewed[features]


@pytest.fixture(scope="module")
def pose_comparison_sources(sources_before_player_identity_linking: dict[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    from src.tennis_scene.pipeline.provenance import source_identity

    manifest = Path(source_identity.__file__).with_name("pose_comparison_cache_compatibility.json")
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    event_manifest = manifest.with_name("event_detection_cache_compatibility.json")
    events = json.loads(event_manifest.read_text(encoding="utf-8"))["files"]
    tracking_manifest = manifest.with_name("multiview_tracking_cache_compatibility.json")
    tracking = json.loads(tracking_manifest.read_text(encoding="utf-8"))["files"]
    live = sources_before_player_identity_linking
    # Reproduce the reviewed chain, including tracking files the newer patches left alone.
    reviewed = live | {path: pair["after"] for path, pair in tracking.items()}
    reviewed.update({path: pair["after"] for path, pair in files.items()})
    reviewed.update({path: pair["after"] for path, pair in events.items()})
    current = source_identity._compatible_patch(reviewed, event_manifest.name)
    assert {path: current.get(path) for path in files} == {path: pair["after"] for path, pair in files.items()}
    assert source_identity.compatible_source_digests(reviewed, tensorrt=True) == source_identity.compatible_source_digests(
        current, tensorrt=True,
    )
    publisher = "tennis_scene/pipeline/dataset_publication.py"
    moved_publisher = "tennis_scene/pipeline/orchestration/dataset_publication.py"
    edited = reviewed | {publisher: live[moved_publisher]}
    assert source_identity.compatible_source_digests(edited, tensorrt=True) == edited
    before_pose_comparison = {path: digest for path, digest in current.items() if path not in files}
    before_pose_comparison.update({path: pair["before"] for path, pair in files.items() if pair["before"] is not None})
    return current, before_pose_comparison


def test_exact_pose_comparison_patch_preserves_the_standard_recipe_identity(
    pose_comparison_sources: tuple[dict[str, str], dict[str, str]],
) -> None:
    from src.tennis_scene.pipeline.provenance import source_identity

    current, tracking = pose_comparison_sources
    baseline = source_identity.compatible_source_digests(tracking, tensorrt=True)
    assert source_identity.compatible_source_digests(current, tensorrt=True) == baseline
    for path in (
        "tennis_scene/visualization/pose_comparison/rendering.py",
        "tennis_scene/pipeline/source_identity.py",
        "utils/configuration/inventory.py",
    ):
        changed = {**current, path: "0" * 64}
        assert source_identity.compatible_source_digests(changed, tensorrt=True) == changed
    inventory = "utils/configuration/inventory.py"
    edited = current | {inventory: dual_sha256(PROJECT_ROOT / "src" / inventory)}
    assert source_identity.compatible_source_digests(edited, tensorrt=True) == edited


def test_exact_multiview_pose_patch_preserves_the_standard_recipe_identity(
    sources_before_player_identity_linking: dict[str, str],
) -> None:
    from src.tennis_scene.pipeline.provenance import source_identity

    manifest = Path(source_identity.__file__).with_name("multiview_pose_cache_compatibility.json")
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    current = source_identity._compatible_patch(
        sources_before_player_identity_linking, "multiview_tracking_cache_compatibility.json", files_key="reassignment_files",
    )
    outside_patch = {path: digest for path, digest in current.items() if path not in files}
    # Test the reviewed snapshot even when this checkout changes a patch file.
    reviewed = outside_patch | {path: pair["after"] for path, pair in files.items()}
    baseline = outside_patch | {path: pair["before"] for path, pair in files.items() if pair["before"] is not None}
    assert source_identity.compatible_source_digests(reviewed, tensorrt=True) == baseline
    for path in (
        "utils/configuration/inventory.py",
        "tennis_scene/pipeline/video_court_side/artifact.py",
        "tennis_scene/multiview_pose/inputs.py",
    ):
        changed = {**reviewed, path: "0" * 64}
        assert source_identity.compatible_source_digests(changed, tensorrt=True) == changed


def test_event_detection_compatibility_preserves_only_the_exact_patch() -> None:
    from src.tennis_scene.pipeline.provenance import source_identity

    manifest = Path(source_identity.__file__).with_name("event_detection_cache_compatibility.json")
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    schema = {"tennis_scene/ball_event_schema.py": "a" * 64}
    baseline = schema | {path: versions["before"] for path, versions in files.items()}
    reviewed = schema | {path: versions["after"] for path, versions in files.items()}
    assert source_identity.compatible_source_digests(reviewed, standard_recipe=True) == baseline
    for path in files:
        edited = reviewed | {path: "0" * 64}
        assert source_identity.compatible_source_digests(edited, standard_recipe=True) == edited
    relocated = dict(reviewed)
    relocated["tennis_scene/pipeline/provenance/source_identity.py"] = relocated.pop("tennis_scene/pipeline/source_identity.py")
    assert source_identity.compatible_source_digests(relocated, standard_recipe=True) == relocated
    changed_schema = {"tennis_scene/ball_event_schema.py": "b" * 64}
    assert source_identity.compatible_source_digests(
        reviewed | changed_schema, standard_recipe=True,
    ) == baseline | changed_schema


def test_exact_multiview_tracking_patch_preserves_the_standard_recipe_identity(
    pose_comparison_sources: tuple[dict[str, str], dict[str, str]],
) -> None:
    from src.tennis_scene.pipeline.provenance import source_identity

    manifest = Path(source_identity.__file__).with_name("multiview_tracking_cache_compatibility.json")
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    _, current = pose_comparison_sources
    # The tracking baseline includes the newer SceneResult v3 sources.
    baseline = {path: digest for path, digest in current.items() if path not in files}
    baseline.update({path: pair["before"] for path, pair in files.items() if pair["before"] is not None})
    assert source_identity.compatible_source_digests(current, tensorrt=True) == baseline
    for path in (
        "tennis_scene/multiview_tracking/association.py",
        "tennis_scene/pipeline/source_identity.py",
        "utils/configuration/inventory.py",
    ):
        changed = {**current, path: "0" * 64}
        assert source_identity.compatible_source_digests(changed, tensorrt=True) == changed

    pose_edit = {"tennis_scene/multiview_pose/inputs.py": "0" * 64}
    assert source_identity.compatible_source_digests(current | pose_edit, tensorrt=True) == baseline | pose_edit


@pytest.mark.parametrize("tensorrt", [False, True], ids=["torch", "tensorrt"])
def test_live_tracking_reassignment_preserves_standard_recipe_code_sha256(
    tensorrt: bool, sources_before_player_identity_linking: dict[str, str],
) -> None:
    from src.tennis_scene.pipeline.provenance import source_identity

    live = sources_before_player_identity_linking
    manifest = Path(source_identity.__file__).with_name("multiview_tracking_cache_compatibility.json")
    guarded = json.loads(manifest.read_text(encoding="utf-8"))["reassignment_files"]
    assert live.keys() >= guarded.keys()
    baseline = {path: digest for path, digest in live.items() if path not in guarded}
    baseline.update({
        path: pair["before"] for path, pair in guarded.items() if pair["before"] is not None
    })

    flags = dict(standard_recipe=True, standard_people=True, tensorrt=tensorrt)
    expected = source_identity.compatible_source_digests(baseline, **flags)
    assert document_digest(live) != document_digest(expected)
    assert document_digest(source_identity.compatible_source_digests(live, **flags)) == document_digest(expected)
    tracking = "tennis_scene/multiview_tracking/reassignment.py"
    edited = {**live, tracking: "0" * 64}
    assert source_identity.compatible_source_digests(edited, **flags)[tracking] == edited[tracking]


def test_multiview_integration_preserves_main_source_identity(sources_before_player_identity_linking: dict[str, str]) -> None:
    from src.tennis_scene.pipeline.provenance import source_identity

    manifest = Path(source_identity.__file__).with_name("multiview_scene_cache_compatibility.json")
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    live = sources_before_player_identity_linking
    # Test the reviewed snapshot even when this checkout changes a patch file.
    outside_patch = {path: digest for path, digest in live.items() if path not in files}
    current = outside_patch | {path: versions["after"] for path, versions in files.items()}
    baseline = outside_patch | {path: versions["before"] for path, versions in files.items() if versions["before"] is not None}
    guarded = (
        "utils/configuration/inventory.py",
        "tennis_scene/multiview_scene/publication.py",
    )
    outside = "tennis_scene/pipeline/storage/scene_pointers.py"
    edits = {path: {**current, path: "0" * 64} for path in (*guarded, outside)}

    for recipe, people, trt, ball in product((False, True), repeat=4):
        flags = dict(standard_recipe=recipe, standard_people=people, tensorrt=trt, ball_court_side=ball)
        expected = source_identity.compatible_source_digests(baseline, **flags)
        assert source_identity.compatible_source_digests(current, **flags) == expected
        for path in guarded:
            edited = edits[path]
            assert source_identity._compatible_patch(edited, manifest.name) == edited
            resolved = source_identity.compatible_source_digests(edited, **flags)
            assert resolved[path] == edited[path] and resolved != expected
        assert source_identity.compatible_source_digests(edits[outside], **flags) == expected | {outside: "0" * 64}


def test_exact_people_model_patch_preserves_legacy_source_identity(sources_before_player_identity_linking: dict[str, str]) -> None:
    from src.tennis_scene.pipeline.provenance import source_identity

    manifest = Path(source_identity.__file__).with_name("people_models_cache_compatibility.json")
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    live = sources_before_player_identity_linking
    # Test the reviewed snapshot even when this checkout changes a patch file.
    outside_patch = {path: digest for path, digest in live.items() if path not in files}
    reviewed = outside_patch | {path: pair["after"] for path, pair in files.items()}
    baseline = outside_patch | {path: pair["before"] for path, pair in files.items() if pair["before"] is not None}
    feature_source = next(path for path in files if Path(path).name == "person_features.py")
    for trt in (False, True):
        flags = dict(standard_recipe=True, standard_people=True, tensorrt=trt)
        legacy = source_identity.compatible_source_digests(baseline, **flags)
        assert source_identity.compatible_source_digests(reviewed, **flags) == legacy
        assert source_identity.compatible_source_digests(reviewed, alternative_people=True, **flags) != legacy
        drift = {**reviewed, feature_source: "0" * 64}
        assert source_identity.compatible_source_digests(drift, **flags) != legacy
        if live != reviewed:
            assert source_identity.compatible_source_digests(live, **flags) != legacy

def test_exact_tensorrt_patch_preserves_the_previous_fp32_source_identity() -> None:
    from src.tennis_scene.pipeline.provenance import source_identity

    manifest = Path(source_identity.__file__).with_name("tensorrt_fp32_cache_compatibility.json")
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    unrelated = {"tennis_scene/schema.py": "a" * 64}
    baseline = {**unrelated, **{path: record["before"] for path, record in files.items() if record["before"] is not None}}
    patch = {**unrelated, **{path: record["after"] for path, record in files.items()}}
    assert source_identity.compatible_source_digests(patch) == baseline
    assert source_identity.compatible_source_digests(patch, tensorrt=True) == patch
    changed = {**patch, "utils/models/tensorrt_runtime.py": "b" * 64}
    assert source_identity.compatible_source_digests(changed) == changed


def _before_source_patch(live: dict[str, str], name: str) -> dict[str, str]:
    from src.tennis_scene.pipeline.provenance import source_identity

    manifest = Path(source_identity.__file__).with_name(name)
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    return {path: digest for path, digest in live.items() if path not in files} | {
        path: pair["before"] for path, pair in files.items() if pair["before"] is not None
    }


_TRIANGULATION_MANIFEST = "player_triangulation_cache_compatibility.json"


def _before_cpu_workers(live: dict[str, str]) -> dict[str, str]:
    before_triangulation = _before_source_patch(live, _TRIANGULATION_MANIFEST)
    return _before_source_patch(before_triangulation, "cpu_worker_cache_compatibility.json")


def test_triangulation_split_keeps_the_complete_pre_split_source_identity(live_sources: dict[str, str]) -> None:
    from src.tennis_scene.pipeline.provenance import source_identity

    before = _before_source_patch(live_sources, _TRIANGULATION_MANIFEST)
    assert before != live_sources
    changed = "tennis_scene/pipeline/components/people/triangulation_worker.py"
    outside = "utils/geometry/triangulation.py"
    for trt in (False, True):
        flags = dict(standard_recipe=True, standard_people=True, tensorrt=trt)
        expected = source_identity.compatible_source_digests(before, **flags)
        assert source_identity.compatible_source_digests(live_sources, **flags) == expected
        edited = live_sources | {changed: "0" * 64}
        assert source_identity.compatible_source_digests(edited, **flags)[changed] == "0" * 64
        assert source_identity.compatible_source_digests(edited, **flags) != expected
        assert source_identity.compatible_source_digests(live_sources | {outside: "0" * 64}, **flags) == (
            expected | {outside: "0" * 64}
        )


def test_people_inference_overlap_preserves_source_identity_for_pytorch_and_trt() -> None:
    from src.tennis_scene.pipeline.provenance import source_identity

    manifest = Path(source_identity.__file__).with_name("people_inference_overlap_cache_compatibility.json")
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    live = source_identity.source_digests(PROJECT_ROOT / "src")
    before_workers = _before_cpu_workers(live)
    assert all(before_workers[path] == versions["after"] for path, versions in files.items())
    before = before_workers | {path: versions["before"] for path, versions in files.items()}
    changed_path = "submodules/models/vitpose/pose2d.py"
    changed_worker = "tennis_scene/pipeline/runtime/cpu_workers.py"
    for trt in (False, True):
        flags = dict(standard_recipe=True, standard_people=True, tensorrt=trt)
        expected = source_identity.compatible_source_digests(before, **flags)
        assert source_identity.compatible_source_digests(live, **flags) == expected
        for path in (changed_path, changed_worker):
            edited = live | {path: "0" * 64}
            resolved = source_identity.compatible_source_digests(edited, **flags)
            assert resolved[path] == edited[path] and resolved != expected


def test_video_batch_reuses_pre_worker_completion_marker_and_components(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.tennis_scene.pipeline.orchestration import orchestrator
    from src.tennis_scene.pipeline.orchestration.video_batch import run_video_batch
    from src.tennis_scene.pipeline.provenance.source_identity import source_digests
    from tests.support.tennis_scene.video_dataset import add_clip
    from tests.unit.tennis_scene.pipeline.test_auto_pipeline import (
        materialize_assets,
        setup_pipeline,
    )

    paths = PROJECT_ROOT / "src"
    baseline = _before_cpu_workers(source_digests(paths))
    with monkeypatch.context() as patch:
        patch.setattr(orchestrator, "source_digests", lambda _: baseline)
        old, _, stages = setup_pipeline(tmp_path, monkeypatch)
    materialize_assets(enabled_model_assets(old.config).values(), tmp_path, court=old.config.court_kp)
    dataset = tmp_path / "dataset"
    clip = add_clip(dataset, "video_000/clip_000")
    generated = run_video_batch(dataset, "video_000", old, pipeline_config_yaml="fixture: true\n", overwrite=False)
    assert [outcome.status for outcome in generated.outcomes] == ["generated"]
    root = clip / "annotations/tennis_scene"
    marker = root / "annotation.json"
    before = marker.read_bytes()
    references = json.loads((root / "scene.json").read_bytes())["artifacts"]

    current = TennisSceneOrchestrator(old.config, components=stages)
    reused = run_video_batch(dataset, "video_000", current, pipeline_config_yaml="fixture: true\n", overwrite=False)
    assert [outcome.status for outcome in reused.outcomes] == ["skipped"]
    assert marker.read_bytes() == before and not reused.plan.nodes

    marker.rename(tmp_path / "old-annotation.json")
    resumed = run_video_batch(dataset, "video_000", current, pipeline_config_yaml="fixture: true\n", overwrite=False)
    assert [outcome.status for outcome in resumed.outcomes] == ["generated"]
    assert set(resumed.plan.statuses.values()) == {"cached"}
    assert json.loads((root / "scene.json").read_bytes())["artifacts"] == references


def test_ball_side_preserves_the_exact_pre_player_source_identity() -> None:
    from src.tennis_scene.pipeline.provenance import source_identity

    manifest = Path(source_identity.__file__).with_name("ball_court_side_cache_compatibility.json")
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    unrelated = {"tennis_scene/schema.py": "a" * 64}
    baseline = {**unrelated, **{path: record["before"] for path, record in files.items() if record["before"] is not None}}
    patch = {**unrelated, **{path: record["after"] for path, record in files.items()}}
    assert document_digest(source_identity.compatible_source_digests(patch, ball_court_side=True)) == document_digest(baseline)
    assert source_identity.compatible_source_digests(patch) == patch  # Player uses its actual implementation.
    changed = {**patch, "tasks/court_side/hypothesis.py": "b" * 64}
    assert source_identity.compatible_source_digests(changed, ball_court_side=True) == changed


@pytest.mark.parametrize("name,old_version,new_version", [
    ("person_tracking/cam0", 5, 7), ("player_selection/cam0", 2, 3),
])
def test_pre_runtime_cache_requires_schema_regeneration(
    tmp_path: Path, name: str, old_version: int, new_version: int,
) -> None:
    from src.tennis_scene.pipeline.contracts import ClipSource
    from src.tennis_scene.pipeline.storage.codec import restore_type

    with tarfile.open(_BASELINE_STORE) as bundle:
        bundle.extractall(tmp_path, filter="data")
    index = json.loads((tmp_path / "store/scene.json").read_text(encoding="utf-8"))
    store = ClipStore(tmp_path / "store", index["source"])
    source = restore_type(index["source"], ClipSource)
    cfg = runpy.run_path(str(PROJECT_ROOT / _FIXTURE_HELPERS))["runtime"](tmp_path)
    from tests.unit.tennis_scene.pipeline.test_auto_pipeline import materialize_assets
    materialize_assets(enabled_model_assets(cfg).values(), tmp_path, court=cfg.court_kp)
    nodes = standard_definition(cfg, source, code_identity="current-runtime")
    node = next(n for n in nodes if n.name == name)
    assert node.io.version == new_version
    assert store.references()[name].version == old_version
    plan = ComponentRunner(nodes, store).plan
    plan.references.update({(source.clip_id, key): ref for key, ref in store.references().items()})
    # Hold new feature dependencies fixed to isolate refusal of the legacy
    # tracking output. These references are never loaded or published.
    for dependency in plan.dependencies[(source.clip_id, name)].values():
        producer = plan.nodes[dependency]
        plan.references.setdefault(dependency, ArtifactRef('d' * 64, 'not-loaded.json', 'e' * 64,
            producer.io.output_schema, producer.io.version, 'f' * 64))
    assert plan.decide((source.clip_id, name)).action == "execute"
    load_nodes = [replace(n, source="load") for n in nodes]
    load = ComponentRunner(load_nodes, store).plan
    load.references.update(plan.references)
    with pytest.raises(ValueError, match="contract mismatch"):
        load.decide((source.clip_id, name))
