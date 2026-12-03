"""Cover the v6 benchmark's pinning, body lineage and annotation contracts."""

from __future__ import annotations

from collections.abc import Mapping
from io import BufferedReader
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from src.tennis_scene.archive import save_scene_result
from src.tennis_scene.ball_events.meiji_benchmark import CLIP_IDS, BenchmarkInputs
from src.tennis_scene.evaluation.ball3d.loco_reference import load_meiji_benchmark
from src.tennis_scene.meiji_v6 import __main__ as cli
from src.tennis_scene.meiji_v6 import reconstruction, release
from src.tennis_scene.meiji_v6.identity import (
    TRACKING_ANNOTATION_PATH,
    GroundTruth,
    ReleaseAnnotations,
    publish_auto_sidecars,
)
from src.tennis_scene.meiji_v6.inputs import (
    V5_MANIFEST_SHA256,
    FileChecks,
    FixedClip,
    FixedInputs,
    PinnedArtifact,
    _legacy_observations,
    sha256_file,
)
from src.tennis_scene.meiji_v6.reconstruction import (
    HMR2,
    INPUT_NODE,
    PRECOMPUTE_NODES,
    VIEWS,
    configure_body,
    placement_overrides,
    verify_body_lineage,
)
from src.tennis_scene.meiji_v6.release import ParityError, verify_ball_events
from src.tennis_scene.multiview_scene import recipe
from src.tennis_scene.multiview_scene.inputs import RECIPE
from src.tennis_scene.multiview_scene.publication import PUBLICATION
from src.tennis_scene.multiview_tracking.schema import NODE as TRACK_NODE
from src.tennis_scene.multiview_tracking.schema import SCHEMA as TRACK_SCHEMA
from src.tennis_scene.multiview_tracking.schema import VERSION as TRACK_VERSION
from src.tennis_scene.pipeline.components.body.gvhmr import GVHMRModule
from src.tennis_scene.pipeline.components.body.hmr2_features import (
    HMR2FeaturesInput,
    HMR2FeaturesModule,
    HMR2FeaturesOutput,
)
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.tennis_scene.pipeline.runtime.execution_plan import ExecutionPlan
from src.tennis_scene.pipeline.runtime.inference_runtime import ModelBorrower, ModelSpec
from src.tennis_scene.pipeline.storage import codec, scene_index
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef, ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.player_identity.descriptors import ClipAppearance
from src.tennis_scene.player_identity.export import write_identity_outputs
from src.tennis_scene.player_identity.linking import ClipDescriptors, link_players
from src.tennis_scene.player_identity.linking_config import (
    CLIP_CACHED,
    PlayerIdentityLinkingConfig,
)
from src.tennis_scene.player_identity.meiji_benchmark import (
    GROUND_TRUTH_SHA256,
    IDENTITY_SCOPE,
    REGISTRY_IDS,
)
from src.tennis_scene.player_identity.meiji_tracking_inputs import AUTO_LINK_INPUTS_FILE
from src.tennis_scene.player_identity_schema import PLAYER_IDENTITY_STATUSES
from src.tennis_scene.schema import SceneResult
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.io import json_value, write_json_atomic

CLIP = "video_000/clip_062"
TRACKING_ARTIFACT_SHA = "b" * 64
TRACKING_DESCRIPTOR_SHA = "a" * 64
REVIEW_SHA = "c" * 64
BUNDLE_SHA = "d" * 64
TRACKING_INVENTORY_SHA = "e" * 64


def _publish(
    store: ClipStore,
    node: str,
    identity: Mapping[str, Any],
    payload: dict[str, Any],
    *,
    dependencies: dict[str, ArtifactRef] | None = None,
    origin: str = "component",
) -> ArtifactRef:
    return store.publish(
        node,
        payload,
        ArtifactCodec(dict),
        schema=node,
        version=1,
        identity=identity,
        dependencies=dependencies or {},
        provenance={"origin": origin},
    )


@pytest.mark.parametrize("fault", ("descriptor", "array", "missing"))
def test_v6_refuses_changes_to_a_pinned_artifact(tmp_path: Path, fault: str) -> None:
    store = ClipStore(tmp_path, {"clip_id": CLIP})
    ref = _publish(
        store,
        "court_calibration",
        {"fixture": 1},
        {"positions": np.ones((2, 3), np.float32)},
    )
    artifact = PinnedArtifact.read(
        tmp_path,
        json_value(ref),
        store.source_key,
        nodes=("court_calibration",),
        checks=FileChecks(),
    )
    descriptor = tmp_path / ref.path
    array = artifact.directory / next(iter(artifact.descriptor["arrays"]))
    if fault == "descriptor":
        descriptor.write_bytes(descriptor.read_bytes() + b"\n")
    elif fault == "array":
        array.write_bytes(array.read_bytes() + b"extra")
    else:
        array.unlink()
    with pytest.raises(ValueError, match=r"checksum mismatch|SHA-256 mismatch|Missing"):
        PinnedArtifact.read(
            tmp_path,
            json_value(ref),
            store.source_key,
            nodes=("court_calibration",),
            checks=FileChecks(),
        )


def test_v6_rechecks_video_bytes_even_after_a_successful_read(tmp_path: Path) -> None:
    path = tmp_path / "camera.mp4"
    path.write_bytes(b"frozen video")
    ref = {"path": path.name, "sha256": sha256_file(path)}
    inputs = FixedInputs(
        BenchmarkInputs(tmp_path, {}, {Path(path.name): ref["sha256"]}),
        {},
        tmp_path,
        tmp_path,
        tmp_path,
        tmp_path,
        {},
        FileChecks(),
    )
    assert inputs.release_file(ref) == path
    path.write_bytes(b"forged video")
    with pytest.raises(ValueError, match="SHA-256 mismatch.*camera.mp4"):
        inputs.release_file(ref)


@pytest.mark.parametrize("changed", ("scene", "clip_json"))
def test_v6_clip_documents_parse_checked_bytes_after_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    root = tmp_path / "videos/video_000/clips/clip_062"
    scene, metadata = root / "scene/scene.json", root / "clip.json"
    video = SourceVideo("cam0", root / "media/cam0.mp4", "a" * 64, 1, 30, 640, 360)
    write_json_atomic(
        scene,
        {
            "source": ClipSource(CLIP, (video,)),
            "source_sha256": "b" * 64,
            "exports": {"scene": {"files": {}}},
        },
    )
    write_json_atomic(
        metadata,
        {
            "clip_id": CLIP,
            "fps": 30,
            "num_frames": 1,
            "width": 640,
            "height": 360,
            "camera_ids": ["cam0"],
        },
    )
    files = {
        path.relative_to(tmp_path): sha256_file(path) for path in (scene, metadata)
    }
    files[video.path.relative_to(tmp_path)] = video.sha256
    row: dict[str, Any] = {
        "clip_id": CLIP,
        "fps": 30,
        "frames": 1,
        "cameras": [
            {
                "camera_id": "cam0",
                "path": video.path.relative_to(tmp_path).as_posix(),
                "sha256": video.sha256,
            }
        ],
        **{
            key: {
                "path": path.relative_to(tmp_path).as_posix(),
                "sha256": files[path.relative_to(tmp_path)],
            }
            for key, path in (("scene", scene), ("clip_json", metadata))
        },
    }
    row["scene"]["source_sha256"] = "b" * 64
    inputs = FixedInputs(
        BenchmarkInputs(tmp_path, {}, files),
        {},
        tmp_path,
        tmp_path,
        tmp_path,
        tmp_path,
        {},
        FileChecks(),
    )
    target = {"scene": scene, "clip_json": metadata}[changed]
    original_read = Path.read_bytes

    def replace_after_read(path: Path) -> bytes:
        content = original_read(path)
        if path == target:
            path.with_name("different.json").write_bytes(b'{"different": true}')
            path.with_name("different.json").replace(path)
        return content

    monkeypatch.setattr(Path, "read_bytes", replace_after_read)
    _, _, index, clip = inputs._clip_documents(row)
    assert index["source"]["clip_id"] == clip["clip_id"] == CLIP
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        inputs._clip_documents(row)


def test_component_descriptor_and_array_consume_verified_open_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ClipStore(tmp_path, {"clip_id": CLIP})
    expected = np.asfortranarray(np.arange(6).reshape(2, 3))
    ref = _publish(store, "fixed", {"fixture": True}, {"rows": expected})
    path = tmp_path / ref.path
    descriptor_hash = scene_index.sha256
    array_hash = codec.file_digest

    def replace_descriptor(content: bytes) -> Any:
        replacement = path.with_name("changed.json")
        replacement.write_bytes(b'{"changed": true}')
        replacement.replace(path)
        return descriptor_hash(content)

    def replace_array(stream: BufferedReader, algorithm: str) -> Any:
        digest = array_hash(stream, algorithm)
        mapped = Path(stream.name)
        replacement = mapped.with_name("changed.npy")
        np.save(replacement, np.full_like(expected, -1))
        replacement.replace(mapped)
        return digest

    monkeypatch.setattr(scene_index, "sha256", replace_descriptor)
    monkeypatch.setattr(codec, "file_digest", replace_array)
    actual = store.load(ref, ArtifactCodec(Any))["rows"]
    assert isinstance(actual, np.memmap)
    assert actual.flags.f_contiguous
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("changed", ("before", "during"))
def test_v6_hmr2_rejects_replaced_video_before_artifact_is_returned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    path = tmp_path / "cam0.mp4"
    path.write_bytes(b"pinned")
    source = ClipSource(
        CLIP, (SourceVideo("cam0", path, sha256_file(path), 1, 30, 640, 360),)
    )
    called = []

    def replace() -> None:
        replacement = path.with_name("changed.mp4")
        replacement.write_bytes(b"forged")
        replacement.replace(path)

    def compute(*_args: Any) -> HMR2FeaturesOutput:
        called.append(True)
        replace()
        return HMR2FeaturesOutput(CLIP, ())

    monkeypatch.setattr(HMR2FeaturesModule, "process_with_models", compute)
    if changed == "before":
        replace()
    module = reconstruction.PinnedHMR2(cast(Any, None))
    with pytest.raises(ValueError, match="SHA-256 mismatch:.*cam0.mp4"):
        module.process_with_models(
            cast(HMR2FeaturesInput, SimpleNamespace(source=source)),
            cast(ModelBorrower, None),
        )
    assert bool(called) == (changed == "during")


def test_v6_event_snapshot_copies_the_pinned_schema_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    schema = tmp_path / release.ANNOTATION_SCHEMA_FILENAME_V2
    schema.write_bytes(b'{"schema": 2}')
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes(b"original manifest")
    schema_digest = sha256_file(schema)
    monkeypatch.setattr(release, "ANNOTATION_SCHEMA_V2_SHA256", schema_digest)
    monkeypatch.setattr(release, "MEIJI_V3_MANIFEST_SHA256", sha256_file(manifest))
    inputs = cast(
        FixedInputs,
        SimpleNamespace(annotation_dir=tmp_path, annotation_manifest=manifest),
    )
    original_read = release.read_pinned_bytes

    def replace_after_check(path: Path, digest: str) -> bytes:
        verified: bytes = original_read(path, digest)
        if path == schema:
            path.write_bytes(b'{"schema": 1}')
        return verified

    monkeypatch.setattr(release, "read_pinned_bytes", replace_after_check)
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    release._snapshot_annotations(inputs, [], snapshot)
    assert sha256_file(snapshot / schema.name) == schema_digest
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        release._snapshot_annotations(inputs, [], snapshot)


def test_v6_release_rejects_matching_event_outputs_from_a_different_schema() -> None:
    commit = "0" * 40
    pin = {"annotation_sha256": "1" * 64, "source_v1_annotation_sha256": "2" * 64}
    clip = cast(FixedClip, SimpleNamespace(key=CLIP, row={"ball_events": pin}))
    settings = {
        "method": "annotation",
        "annotation_sha256": pin["annotation_sha256"],
        "annotation_schema_sha256": release.ANNOTATION_SCHEMA_V2_SHA256,
        "annotation_benchmark_sha256": release.MEIJI_V3_MANIFEST_SHA256,
    }
    provenance = {**settings, **pin, "code_commit": commit}
    descriptor = {
        "identity": {"settings": settings},
        "payload": {"metadata": {"ball_events": {"provenance": provenance}}},
    }
    release._verify_annotation_pins(clip, descriptor, commit)
    settings["annotation_schema_sha256"] = provenance["annotation_schema_sha256"] = (
        "3" * 64
    )
    with pytest.raises(
        ValueError, match="generated events do not use the fixed v4 annotation"
    ):
        release._verify_annotation_pins(clip, descriptor, commit)


def test_v6_checks_legacy_index_digest_before_decoding_journal_snapshot(
    tmp_path: Path,
) -> None:
    ref = {"artifact_id": "frozen"}
    revision = "a" * 64
    active = tmp_path / "scene.json"
    write_json_atomic(active, {PUBLICATION: revision, "artifacts": {INPUT_NODE: ref}})
    write_json_atomic(
        tmp_path / "updates" / "multiview_scene" / f"{revision}.json",
        {
            "revision": revision,
            "after": {"scene.json": active.read_text()},
            "before": {"scene.json": "broken index JSON"},
        },
    )
    with pytest.raises(ValueError, match="legacy index SHA-256 disagrees with v5"):
        _legacy_observations(tmp_path, ref, "0" * 64)


def test_v6_checks_cached_reference_before_decoding_descriptor(tmp_path: Path) -> None:
    source = ClipSource(
        CLIP, (SourceVideo("cam0", tmp_path / "cam0.mp4", "a" * 64, 1, 30, 640, 360),)
    )
    store = ClipStore(tmp_path, json_value(source))
    ref = _publish(store, INPUT_NODE, {"fixture": True}, {})
    (tmp_path / ref.path).write_bytes(b"damaged and unpinned")
    with pytest.raises(
        ValueError, match="reference differs from the recorded body cache"
    ):
        verify_body_lineage(
            StoreReader(store.index_path),
            {},
            {INPUT_NODE: "i" * 64},
            (INPUT_NODE,),
            checks=FileChecks(),
            expected={INPUT_NODE: {**json_value(ref), "sha256": "0" * 64}},
        )


@pytest.mark.parametrize("foreign_node", (INPUT_NODE, HMR2, "gvhmr"))
def test_v6_rejects_old_tracking_lineage_even_with_intact_array_hashes(
    tmp_path: Path,
    foreign_node: str,
) -> None:
    source = ClipSource(
        CLIP, (SourceVideo("cam0", tmp_path / "cam0.mp4", "a" * 64, 1, 30, 640, 360),)
    )
    store = ClipStore(tmp_path, json_value(source))
    expected = {"tracking": {"artifact_id": "new-t2"}}
    old = {"tracking": {"artifact_id": "old-v5"}}
    implementation = "i" * 64

    def publish_inputs(pins: dict[str, Any]) -> ArtifactRef:
        return _publish(
            store,
            INPUT_NODE,
            {"pins": pins, "adapter_settings": {"implementation": implementation}},
            {"pins": pins},
            origin="import",
        )

    def publish_component(
        node: str, dependencies: dict[str, ArtifactRef]
    ) -> ArtifactRef:
        return _publish(
            store,
            node,
            {
                "dependencies": json_value(dependencies),
                "implementation": implementation,
            },
            {"body": np.array([3.0], np.float32)},
            dependencies=dependencies,
        )

    old_inputs = publish_inputs(old)
    old_views = publish_component(VIEWS, {"tracked": old_inputs})
    old_hmr2 = publish_component(HMR2, {"selection": old_views})
    adopted = old_inputs if foreign_node == INPUT_NODE else publish_inputs(expected)
    views = publish_component(VIEWS, {"tracked": adopted})
    hmr2 = publish_component(
        HMR2, {"selection": old_views if foreign_node == HMR2 else views}
    )
    publish_component(
        "gvhmr",
        {"selection": views, "features": old_hmr2 if foreign_node == "gvhmr" else hmr2},
    )
    with pytest.raises(
        ValueError, match="expected T2 tracking|dependencies do not follow"
    ):
        verify_body_lineage(
            StoreReader(store.index_path),
            expected,
            dict.fromkeys(PRECOMPUTE_NODES, implementation),
            PRECOMPUTE_NODES,
            checks=FileChecks(),
        )


def test_v6_place_and_release_rebuild_gpu_keys_without_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = Path(
        "tests/integration/tennis_scene/fixtures/multiview_saved_batch.yaml"
    )
    config = configure_body(
        config_path.read_text().replace("TEST_PROJECT_ROOT", str(tmp_path)),
        placement_overrides("s1-b0", publish=True),
    )
    source = ClipSource(
        CLIP, (SourceVideo("cam0", tmp_path / "cam0.mp4", "a" * 64, 1, 30, 640, 360),)
    )
    store = ClipStore(tmp_path, json_value(source))
    implementation = "1" * 64
    pins = {"players_per_side": 2, "ball": {}, "alignment": {}}
    imported = _publish(
        store,
        INPUT_NODE,
        {
            "recipe": RECIPE,
            "pins": pins,
            "adapter_settings": recipe.adapter_settings(config, implementation),
        },
        {"pins": pins},
        origin="import",
    )
    prepared = recipe.PreparedClip(
        source, store, imported, pins, (0, 1), store.index_path
    )

    def compiled_model(
        component: object, *, require_environment: bool = True
    ) -> dict[str, ModelSpec[object]]:
        return {
            "test": ModelSpec(
                "body",
                {},
                type(component).__name__,
                "cuda:0",
                "float16",
                {"backend": "tensorrt"},
                object,
            ),
        }

    def file_identity(path: Path) -> dict[str, str]:
        return {"path": str(path), "sha256": "a" * 64}

    monkeypatch.setattr(HMR2FeaturesModule, "model_specs", compiled_model)
    monkeypatch.setattr(GVHMRModule, "model_specs", compiled_model)
    monkeypatch.setattr(recipe, "file_identity", file_identity)
    monkeypatch.setattr(reconstruction, "file_identity", file_identity)

    # Publish reference identities using the CPU prepare and GPU plans.
    implementations = dict.fromkeys(reconstruction.SCENE_NODES, implementation)
    prepare = reconstruction._execution(prepared, config, implementations, "prepare")
    prepare_plan = ExecutionPlan([prepare])
    prepare_plan.references[(CLIP, INPUT_NODE)] = imported
    gpu = reconstruction._execution(prepared, config, implementations, "run")
    gpu_plan = ExecutionPlan([gpu])
    gpu_plan.references[(CLIP, INPUT_NODE)] = imported
    for node in gpu.nodes[1:4]:
        key = (CLIP, node.name)
        decision = (prepare_plan if node.name == VIEWS else gpu_plan).decide(key)
        ref = store.publish(
            node.name,
            {},
            ArtifactCodec(dict),
            schema=node.io.output_schema,
            version=node.io.version,
            identity=decision.identity,
            dependencies=decision.dependencies,
            provenance={"origin": "component"},
        )
        gpu_plan.references[key] = ref

    def reject_gpu_setup(
        component: object, *, require_environment: bool = True
    ) -> dict[str, ModelSpec[object]]:
        assert not require_environment, "CPU verification must not bind CUDA"
        return compiled_model(component)

    monkeypatch.setattr(HMR2FeaturesModule, "model_specs", reject_gpu_setup)
    monkeypatch.setattr(GVHMRModule, "model_specs", reject_gpu_setup)
    models = reconstruction.offline_gpu_settings(config)
    placement = reconstruction._execution(
        prepared, config, implementations, "place", models
    )
    plan = ExecutionPlan([placement])
    for node in placement.nodes[:4]:
        key = (CLIP, node.name)
        decision = plan.decide(key)
        assert decision.action == "load"
        assert decision.reference == gpu_plan.references[key]
        assert decision.reference is not None
        plan.references[key] = decision.reference
    assert placement.nodes[-2].settings == gpu.nodes[-2].settings
    assert placement.nodes[-2].settings["models"]["body"]["device"] == "cpu"
    assert placement.scene_node == gpu.scene_node == "scene_assembly"

    # A self-consistent cache from different code or model settings is stale.
    for stale_code, stale_models in (
        ({**implementations, HMR2: "2" * 64}, models),
        (implementations, {**models, HMR2: {**models[HMR2], "models": {}}}),
    ):
        release_plan = ExecutionPlan(
            [
                reconstruction._execution(
                    prepared, config, stale_code, "verify", stale_models
                )
            ]
        )
        for stage in (INPUT_NODE, VIEWS):
            key = (CLIP, stage)
            reference = release_plan.decide(key).reference
            assert reference is not None
            release_plan.references[key] = reference
        with pytest.raises(
            ValueError, match="Loaded component identity changed: hmr2_features"
        ):
            release_plan.decide((CLIP, HMR2))


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        ([], "explicit --placement-profile"),
        (["--placement-profile", "unknown"], "Unknown placement profile"),
        (
            [
                "--placement-profile",
                "unconfirmed",
                "--publish",
                "--identity-gt",
                "gt.json",
                "--identity-gt-sha256",
                "a" * 64,
                "--identity-visual-review-sha256",
                REVIEW_SHA,
            ],
            "confirmed placement profile",
        ),
        (
            ["--placement-profile", "s1-b0", "--identity-gt", "gt.json"],
            "Give --identity-gt, --identity-gt-sha256 and --identity-visual-review-sha256 together",
        ),
    ],
)
def test_v6_cli_rejects_invalid_or_unconfirmed_placement_before_opening_inputs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    flags: list[str],
    message: str,
) -> None:
    monkeypatch.setitem(
        reconstruction.CANDIDATE_PROFILES, "unconfirmed", {"max_nfev": 200}
    )
    work = tmp_path / "work"
    with pytest.raises(SystemExit):
        cli.main(
            [
                "release",
                "--work",
                str(work),
                "--dataset",
                "missing-dataset",
                "--progress",
                "missing-batch",
                "--candidates",
                "missing-candidates",
                *flags,
            ]
        )
    assert message in capsys.readouterr().err
    assert not work.exists()


def test_v6_validates_placement_override_with_the_runtime_schema(
    tmp_path: Path,
) -> None:
    config_path = Path(
        "tests/integration/tennis_scene/fixtures/multiview_saved_batch.yaml"
    )
    payload = config_path.read_text().replace("TEST_PROJECT_ROOT", str(tmp_path))
    config = configure_body(payload, placement_overrides("s1-b0", publish=True))
    assert config.player_placement.max_nfev == 800
    assert config.player_placement.orientation_mode == "correction_yaw"
    assert config.player_placement.solver_method == "whole"
    with pytest.raises(ValueError, match="max_nfev"):
        configure_body(payload, {"max_nfev": -1})
    with pytest.raises(ValueError, match="unrecognized_option"):
        configure_body(payload, {"unrecognized_option": 800})


def test_v6_placement_source_does_not_change_gpu_stage_keys(tmp_path: Path) -> None:
    placement = tmp_path / "tennis_scene/pipeline/components/body/body_placement.py"
    placement.parent.mkdir(parents=True)
    placement.write_text("DEFAULT_SOLVER = 200\n")
    original = reconstruction.body_implementations(tmp_path)
    unrelated = tmp_path / "tasks/event_vlm/vlm_inputs/processors.py"
    unrelated.parent.mkdir(parents=True)
    unrelated.write_text("MEDIA_TOKEN = '<image>'\n")
    assert reconstruction.body_implementations(tmp_path) == original
    placement.write_text("DEFAULT_SOLVER = 800\n")
    updated = reconstruction.body_implementations(tmp_path)
    assert updated[reconstruction.PLACEMENT] != original[reconstruction.PLACEMENT]
    assert all(updated[stage] == original[stage] for stage in PRECOMPUTE_NODES)


def _identity_document() -> dict[str, Any]:
    return {
        "schema_version": 2,
        "benchmark_version": "multiview-v6",
        "base_manifest_sha256": V5_MANIFEST_SHA256,
        "source": "annotation",
        "identity_scope": IDENTITY_SCOPE,
        "reid_model_independence": True,
        "annotation_sha256": GROUND_TRUTH_SHA256,
        "visual_review_sha256": REVIEW_SHA,
        "review_bundle_sha256": BUNDLE_SHA,
        "tracking_sha256": TRACKING_INVENTORY_SHA,
        "method": "independent_4view_visual_gt",
        "margin_kind": "none",
        "statuses": list(PLAYER_IDENTITY_STATUSES),
        "registry_version": 1,
        "registry_ids": list(REGISTRY_IDS),
        "clips": {
            "clip_062": {
                "clip_id": CLIP,
                "num_frames": 3,
                "tracking_artifact_id": TRACKING_ARTIFACT_SHA,
                "tracking_sha256": TRACKING_DESCRIPTOR_SHA,
                "per_player": [
                    {
                        "local_player_index": 0,
                        "player_track_id": 21,
                        "status": "mixed_track",
                        "global_player_id": None,
                        "purity": "mixed",
                        "reason": "two identities",
                        "frame_intervals": [
                            {
                                "start_frame": 0,
                                "end_frame": 1,
                                "global_player_id": "player_04",
                            },
                            {
                                "start_frame": 1,
                                "end_frame": 2,
                                "global_player_id": "player_02",
                            },
                        ],
                    },
                    {
                        "local_player_index": 1,
                        "player_track_id": 7,
                        "status": "accepted",
                        "global_player_id": "player_02",
                        "purity": "pure",
                        "reason": "observed",
                        "frame_intervals": [],
                    },
                    {
                        "local_player_index": 2,
                        "player_track_id": 15,
                        "status": "unresolved",
                        "global_player_id": None,
                        "purity": "unknown",
                        "reason": "unseen",
                        "frame_intervals": [],
                    },
                    {
                        "local_player_index": 3,
                        "player_track_id": 43,
                        "status": "accepted",
                        "global_player_id": "player_01",
                        "purity": "pure",
                        "reason": "observed",
                        "frame_intervals": [],
                    },
                ],
            }
        },
    }


@pytest.fixture
def reviewed_truth(tmp_path: Path) -> GroundTruth:
    path = tmp_path / "gt_cross_clip.json"
    write_json_atomic(path, _identity_document())
    return GroundTruth.read(path, sha256_file(path), visual_review_sha256=REVIEW_SHA)


def test_v6_writes_standard_gt_for_the_bound_t2_reference_and_player_axis(
    tmp_path: Path,
    four_player_v4: SceneResult,
    reviewed_truth: GroundTruth,
) -> None:
    gt = reviewed_truth
    with pytest.raises(ValueError, match=f"tracking references differ from T2: {CLIP}"):
        gt.verify_tracking({CLIP: ("0" * 64, TRACKING_DESCRIPTOR_SHA)})
    with pytest.raises(ValueError, match="fixed visual review"):
        GroundTruth.read(gt.path, gt.sha256, visual_review_sha256="0" * 64)
    old = tmp_path / "player_identity_links.json"
    write_json_atomic(old, {"links": []})
    with pytest.raises(ValueError, match="previous player_identity_links"):
        GroundTruth.read(old, sha256_file(old), visual_review_sha256=REVIEW_SHA)
    gt.verify_tracking({CLIP: (TRACKING_ARTIFACT_SHA, TRACKING_DESCRIPTOR_SHA)})
    release = tmp_path / "release"
    fields = ReleaseAnnotations.write(release, gt).fields
    bound = ReleaseAnnotations.read(release, gt, fields)
    four_player_v4.metadata["dataset_clip_id"] = CLIP
    scene = bound.promote(four_player_v4)
    assert scene.schema_version == 5
    assert scene.metadata["player_identities"]["source"] == "annotation"
    assert (
        scene.metadata["player_identities"]["links_manifest_sha256"]
        == fields["player_identity_links"]["sha256"]
    )
    assert scene.metadata["player_identities"]["links_manifest_sha256"] != gt.sha256
    assert (
        sha256_file(release / fields["player_identity_links"]["path"])
        == (scene.metadata["player_identities"]["links_manifest_sha256"])
    )
    np.testing.assert_array_equal(
        scene.player_frame_global_id_index,
        [[3, 1, -1], [1, 1, 1], [-1, -1, -1], [0, 0, 0]],
    )
    assert four_player_v4.player_track_ids is not None
    four_player_v4.player_track_ids[0] = 99
    with pytest.raises(ValueError, match="reconstructed P axis"):
        bound.promote(four_player_v4)


@pytest.mark.parametrize(
    "damage",
    [
        None,
        "artifact_id",
        "sha256",
        "tracking_array",
        "scene_metadata",
        "gt",
        "match_default_settings",
        "tracking_inventory",
    ],
)
def test_automatic_sidecar_publication_uses_the_release_tracking_references(
    tmp_path: Path,
    four_player_v4: SceneResult,
    damage: str | None,
) -> None:
    release = tmp_path / "multiview-v6"
    store = ClipStore(release, {"clip_id": CLIP})
    track = store.publish(
        TRACK_NODE,
        {"rows": np.arange(4, dtype=np.int32)},
        ArtifactCodec(dict),
        schema=TRACK_SCHEMA,
        version=TRACK_VERSION,
        identity={"fixture": "T2"},
        dependencies={},
        provenance={"origin": "component"},
    )
    gt_document = _identity_document()
    gt_document["clips"]["clip_062"].update(
        tracking_artifact_id=track.artifact_id, tracking_sha256=track.sha256
    )
    gt_path = tmp_path / "reviewed.json"
    write_json_atomic(gt_path, gt_document)
    reviewed_truth = GroundTruth.read(
        gt_path, sha256_file(gt_path), visual_review_sha256=REVIEW_SHA
    )
    annotations = ReleaseAnnotations.write(release, reviewed_truth)
    four_player_v4.metadata["dataset_clip_id"] = CLIP
    archive = release / "scene.npz"
    save_scene_result(annotations.promote(four_player_v4), archive)
    metadata = archive.with_suffix(".metadata.json")
    assert four_player_v4.player_track_ids is not None
    track_ids = four_player_v4.player_track_ids
    tracking = json_value(track)
    if damage in ("artifact_id", "sha256"):
        tracking[damage] = "0" * 64
    manifest = release / "manifest.json"
    write_json_atomic(
        manifest,
        {
            "benchmark_id": "meiji_4cam/multiview-v6",
            "pilot": False,
            "scene_schema_version": 5,
            "player_identities": annotations.fields,
            "clips": [
                {
                    "clip_id": CLIP,
                    "scene": {"path": "scene.json", "source_sha256": store.source_key},
                    "tracking": tracking,
                    "exports": {
                        "scene/scene": {
                            "path": archive.name,
                            "sha256": sha256_file(archive),
                        },
                        "scene/metadata": {
                            "path": metadata.name,
                            "sha256": sha256_file(metadata),
                        },
                    },
                }
            ],
        },
    )
    digest = sha256_file(manifest)
    supplied = tmp_path / "auto"
    receipt = supplied / AUTO_LINK_INPUTS_FILE
    tracking_inventory = (
        "0" * 64 if damage == "tracking_inventory" else TRACKING_INVENTORY_SHA
    )
    write_json_atomic(
        receipt,
        {
            "schema_version": 2,
            "source": "auto_link",
            "preset": "match_default",
            "tracking_sha256": tracking_inventory,
            "annotation_file_sha256": reviewed_truth.sha256,
            "visual_review_sha256": REVIEW_SHA,
            "review_bundle_sha256": BUNDLE_SHA,
            "clips": {
                CLIP: {
                    "tracking_artifact_id": track.artifact_id,
                    "tracking_sha256": track.sha256,
                }
            },
        },
    )
    config = PlayerIdentityLinkingConfig.preset("match_default")
    if damage == "match_default_settings":
        config = PlayerIdentityLinkingConfig.preset(
            "match_default", margin_mode="row_margin"
        )
    vectors = np.eye(len(track_ids), dtype=np.float64)[:, None, None, :]
    features = ClipAppearance(
        track_ids,
        ("cam0",),
        CLIP_CACHED,
        "f" * 64,
        vectors,
        np.ones(vectors.shape[:-1], np.bool_),
        np.ones(len(track_ids), np.float64),
    )
    links = link_players(
        [ClipDescriptors(CLIP, 0.0, features)], config, identity_scope=IDENTITY_SCOPE
    )
    sidecars = write_identity_outputs(
        supplied,
        links,
        config,
        base_manifest_sha256=digest,
        tracking_sha256=tracking_inventory,
        identity_inputs_sha256=sha256_file(receipt),
    ).open(supplied)
    assert [
        row["player_track_id"] for row in sidecars.per_clip[CLIP]
    ] == track_ids.tolist()
    destination = tmp_path / "multiview-v6-identity" / digest / "match_default"
    if damage in ("artifact_id", "sha256"):
        with pytest.raises(
            ValueError, match=f"Release tracking references differ.*{CLIP}"
        ):
            publish_auto_sidecars(release, supplied, manifest_sha256=digest)
        assert not destination.parent.exists()
    elif damage in ("match_default_settings", "tracking_inventory"):
        message = {
            "match_default_settings": "complete match_default settings",
            "tracking_inventory": "different reviewed GT tracking inventory",
        }[damage]
        with pytest.raises(ValueError, match=message):
            publish_auto_sidecars(release, supplied, manifest_sha256=digest)
        assert not destination.parent.exists()
    elif damage is not None:
        damaged = {
            "tracking_array": (release / track.path).with_name("array_0000.npy"),
            "scene_metadata": metadata,
            "gt": release / TRACKING_ANNOTATION_PATH,
        }[damage]
        damaged.write_bytes(b"tampered")
        with pytest.raises(ValueError, match=f"SHA-256 mismatch.*{damaged.name}"):
            publish_auto_sidecars(release, supplied, manifest_sha256=digest)
        assert not destination.parent.exists()
    else:
        assert (
            publish_auto_sidecars(release, supplied, manifest_sha256=digest)["status"]
            == "built"
        )
        assert (destination / receipt.name).read_bytes() == receipt.read_bytes()
        assert (
            publish_auto_sidecars(release, supplied, manifest_sha256=digest)["status"]
            == "verified"
        )
    assert sha256_file(manifest) == digest


def test_meiji_reader_accepts_released_v6_with_scene_schema_v5(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    doc = {
        "schema": "tennis_multiview_benchmark_v1",
        "benchmark_id": "meiji_4cam/multiview-v6",
        "scene_schema_version": 5,
        "pilot": False,
        "clips": [{"clip_id": clip} for clip in CLIP_IDS],
        "splits": {
            "train": {"clip_ids": CLIP_IDS[:47]},
            "val": {"clip_ids": CLIP_IDS[47:58]},
            "test": {"clip_ids": CLIP_IDS[58:]},
        },
    }
    write_json_atomic(path, doc)
    reference = load_meiji_benchmark(path, expected_sha256=sha256_file(path))
    assert reference.scene_version == 5
    assert reference.splits[CLIP] == "test"
    write_json_atomic(path, {**doc, "pilot": True})
    with pytest.raises(ValueError, match="published v6"):
        load_meiji_benchmark(path, expected_sha256=sha256_file(path))


def test_v6_parity_counts_signed_zero_change_and_changed_source_event_id(
    tmp_path: Path,
    v4_scene: SceneResult,
) -> None:
    base, export = tmp_path / "v5.npz", tmp_path / "v6.npz"
    assert v4_scene.ball_3d is not None
    v4_scene.ball_3d[0, 0] = -0.0
    save_scene_result(v4_scene, base)
    before = {
        "events": [
            {"source_event_id": "e1", "frame": 1, "kind": "bounce", "subtype": "bounce"}
        ]
    }
    save_scene_result(v4_scene, export)
    assert (
        verify_ball_events(CLIP, base, export, before, before)["event_mismatches"] == 0
    )
    v4_scene.ball_3d[0, 0] = 0.0
    save_scene_result(v4_scene, export)
    after = {"events": [{**before["events"][0], "source_event_id": "e2"}]}
    with pytest.raises(ParityError) as exc:
        verify_ball_events(CLIP, base, export, before, after)
    assert exc.value.differences == {
        "ball_3d": 1,
        "missing_event_frame_label_or_source_id": 1,
        "additional_event_frame_label_or_source_id": 1,
    }
