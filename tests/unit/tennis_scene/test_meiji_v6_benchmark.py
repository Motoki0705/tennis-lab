"""Cover the v6 benchmark's pinning, body lineage and annotation contracts."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.tennis_scene.archive import save_scene_result
from src.tennis_scene.ball_events.meiji_benchmark import CLIP_IDS, BenchmarkInputs
from src.tennis_scene.evaluation.ball3d.loco_reference import load_meiji_benchmark
from src.tennis_scene.meiji_v6 import __main__ as cli
from src.tennis_scene.meiji_v6 import reconstruction
from src.tennis_scene.meiji_v6.identity import (
    GroundTruth,
    ReleaseAnnotations,
    publish_auto_sidecars,
)
from src.tennis_scene.meiji_v6.inputs import (
    V5_MANIFEST_SHA256,
    FileChecks,
    FixedInputs,
    PinnedArtifact,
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
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef, ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.player_identity.meiji_benchmark import LINKS_PATH, REGISTRY_PATH
from src.tennis_scene.player_identity.sidecars import (
    IDENTITY_REGISTRY_SCHEMA,
    PLAYER_IDENTITY_LINKS_SCHEMA,
)
from src.tennis_scene.player_identity_schema import PLAYER_IDENTITY_STATUSES
from src.tennis_scene.schema import SceneResult
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.io import json_value, write_json_atomic

CLIP = "video_000/clip_062"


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
            implementation,
            PRECOMPUTE_NODES,
            checks=FileChecks(),
        )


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
            ],
            "confirmed placement profile",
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


def test_v6_body_source_key_ignores_separate_event_vlm_sources(tmp_path: Path) -> None:
    placement = tmp_path / "tennis_scene/pipeline/components/body/body_placement.py"
    placement.parent.mkdir(parents=True)
    placement.write_text("DEFAULT_SOLVER = 200\n")
    original = reconstruction.body_source_files(tmp_path)
    unrelated = tmp_path / "tasks/event_vlm/vlm_inputs/processors.py"
    unrelated.parent.mkdir(parents=True)
    unrelated.write_text("MEDIA_TOKEN = '<image>'\n")
    assert reconstruction.body_source_files(tmp_path) == original
    placement.write_text("DEFAULT_SOLVER = 800\n")
    assert reconstruction.body_source_files(tmp_path) != original


def _identity_document() -> dict[str, Any]:
    return {
        "schema_version": 2,
        "benchmark_version": "multiview-v6",
        "base_manifest_sha256": V5_MANIFEST_SHA256,
        "source": "annotation",
        "identity_scope": "meiji_4cam/video_000",
        "reid_model_independence": True,
        "method": "independent_4view_visual_gt",
        "registry_version": 1,
        "registry_ids": ["p1", "p2", "p3", "p4"],
        "clips": {
            "clip_062": {
                "clip_id": CLIP,
                "tracking_sha256": "a" * 64,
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
                                "global_player_id": "p4",
                            },
                            {
                                "start_frame": 1,
                                "end_frame": 2,
                                "global_player_id": "p2",
                            },
                        ],
                    },
                    {
                        "local_player_index": 1,
                        "player_track_id": 7,
                        "status": "accepted",
                        "global_player_id": "p2",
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
                        "global_player_id": "p1",
                        "purity": "pure",
                        "reason": "observed",
                        "frame_intervals": [],
                    },
                ],
            }
        },
    }


def _standard_links(
    root: Path,
    document: dict[str, Any],
    *,
    source: str,
    base_sha256: str,
    **extra: Any,
) -> dict[str, Any]:
    common = {
        name: document[name]
        for name in ("identity_scope", "registry_version", "registry_ids")
    }
    write_json_atomic(
        root / REGISTRY_PATH,
        {"schema": IDENTITY_REGISTRY_SCHEMA, "schema_version": 1, **common},
    )
    registry_sha256 = sha256_file(root / REGISTRY_PATH)
    write_json_atomic(
        root / LINKS_PATH,
        {
            "schema": PLAYER_IDENTITY_LINKS_SCHEMA,
            "schema_version": 1,
            **common,
            "source": source,
            "method": document["method"],
            "margin_kind": "none",
            "statuses": list(PLAYER_IDENTITY_STATUSES),
            "identity_registry_sha256": registry_sha256,
            "base_manifest_sha256": base_sha256,
            **extra,
            "links": [
                {"clip_id": CLIP, **row}
                for row in document["clips"]["clip_062"]["per_player"]
            ],
        },
    )
    return {
        "source": source,
        **extra,
        "identity_registry": {
            "path": REGISTRY_PATH.as_posix(),
            "sha256": registry_sha256,
        },
        "player_identity_links": {
            "path": LINKS_PATH.as_posix(),
            "sha256": sha256_file(root / LINKS_PATH),
        },
    }


def test_v6_uses_gt_only_for_the_bound_t2_digest_and_player_axis(
    tmp_path: Path,
    four_player_v4: SceneResult,
) -> None:
    path = tmp_path / "gt.json"
    write_json_atomic(path, _identity_document())
    with pytest.raises(ValueError, match="tracking digest does not match T2"):
        GroundTruth.read(path, {CLIP: "b" * 64})
    old = tmp_path / "player_identity_links.json"
    write_json_atomic(old, {"links": []})
    with pytest.raises(ValueError, match="previous player_identity_links"):
        GroundTruth.read(old, {CLIP: "a" * 64})
    gt = GroundTruth.read(path, {CLIP: "a" * 64})
    release = tmp_path / "release"
    fields = _standard_links(
        release,
        gt.document,
        source="annotation",
        base_sha256=V5_MANIFEST_SHA256,
        annotation_sha256=gt.sha256,
    )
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
    np.testing.assert_array_equal(
        scene.player_frame_global_id_index,
        [[3, 1, -1], [1, 1, 1], [-1, -1, -1], [0, 0, 0]],
    )
    assert four_player_v4.player_track_ids is not None
    four_player_v4.player_track_ids[0] = 99
    with pytest.raises(ValueError, match="reconstructed P axis"):
        bound.promote(four_player_v4)


def test_automatic_sidecar_publication_calls_the_pinned_receipt_validator(
    tmp_path: Path,
) -> None:
    release = tmp_path / "multiview-v6"
    manifest = release / "manifest.json"
    write_json_atomic(
        manifest,
        {
            "benchmark_id": "meiji_4cam/multiview-v6",
            "pilot": False,
            "clips": [{"clip_id": CLIP, "tracking": {"sha256": "a" * 64}}],
        },
    )
    digest = sha256_file(manifest)
    supplied = tmp_path / "input" / REGISTRY_PATH.parent
    receipt = supplied / "auto_link_inputs.json"
    write_json_atomic(receipt, {"clips": {CLIP: {"tracking_sha256": "b" * 64}}})
    write_json_atomic(supplied / "identity_gallery.json", {})
    fields = _standard_links(
        tmp_path / "input",
        _identity_document(),
        source="auto_link",
        base_sha256=digest,
        identity_inputs_sha256=sha256_file(receipt),
    )

    def refuse_different_tracking(
        sidecars: Any, inputs_path: Path, manifest_path: Path, *, manifest_sha256: str
    ) -> None:
        assert (inputs_path, manifest_path, manifest_sha256) == (
            receipt,
            manifest,
            digest,
        )
        assert sidecars.links_sha256 == fields["player_identity_links"]["sha256"]
        raise ValueError("Tracking input receipt differs from release")

    with pytest.raises(ValueError, match="Tracking input receipt differs from release"):
        publish_auto_sidecars(
            release,
            supplied,
            manifest_sha256=digest,
            validate_inputs=refuse_different_tracking,
        )
    assert not (tmp_path / "multiview-v6-identity").exists()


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
