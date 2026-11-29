"""Exercise the v5 release path with one small, independently pinned clip."""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

import src.tasks.ball_refiner_3d.post_training.dataset as dataset
import src.tennis_scene.player_identity.meiji_benchmark as identity_benchmark
from src.tennis_scene.analytics.hitter import HitterScene, estimate_hitter
from src.tennis_scene.archive import load_scene_result
from src.tennis_scene.ball_events import meiji_benchmark as event_benchmark
from src.tennis_scene.pipeline.components.events.event_detection import EVENT_DETECTION
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_export import (
    export_scene,
    verify_scene_archive_extension,
)
from src.tennis_scene.player_identity.sidecars import load_player_identity_sidecars
from src.tennis_scene.player_identity_schema import PLAYER_IDENTITY_FIELDS
from src.tennis_scene.schema import SceneResult
from src.tennis_scene.scripts import build_meiji_event_benchmark as cli
from src.utils.configuration import PathContractError
from src.utils.io import json_value, write_json_atomic
from src.utils.schema.player import COCO_KP_IDX

CLIP_ID = "video_000/clip_062"


@dataclass(frozen=True)
class Release:
    base: Path
    gt: Path
    output: Path
    index_path: Path
    archive: Path
    media: Path

    def build(self) -> None:
        identity_benchmark.build_meiji_v5_benchmark(self.base, self.gt, self.output)


def _sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, four_player_v4: SceneResult,
) -> Release:
    base = tmp_path / "multiview-v4"
    clip = base / "videos" / CLIP_ID.partition("/")[0] / "clips" / CLIP_ID.partition("/")[2]
    cameras = ["near", "far"]
    sources = []
    media_dir = clip / "media"
    media_dir.mkdir(parents=True)
    for camera in cameras:
        path = media_dir / f"{camera}.mp4"
        path.write_bytes(camera.encode())
        sources.append(SourceVideo(camera, path, _sha(path), 3, 30.0, 640, 360))
    clip_json = clip / "clip.json"
    write_json_atomic(clip_json, {
        "clip_id": CLIP_ID, "video_id": "video_000", "camera_ids": cameras,
        "num_frames": 3, "fps": 30.0, "width": 640, "height": 360,
        "global_start_sec": 20.0, "global_end_sec": 20.1,
    })
    four_player_v4.metadata["dataset_clip_id"] = CLIP_ID
    assert four_player_v4.ball_3d is not None
    assert four_player_v4.player_kp_3d is not None
    four_player_v4.ball_3d[0] = [3.8, -2.0, 1.4]
    four_player_v4.player_kp_3d[1, 0, COCO_KP_IDX["left_wrist"]] = [3.7, -2.0, 1.4]
    store = ClipStore(clip / "scene", json_value(ClipSource(CLIP_ID, tuple(sources))))
    component = store.publish(
        EVENT_DETECTION, four_player_v4, ArtifactCodec(SceneResult),
        schema="scene_result", version=4, identity={"fixture": "events"},
        dependencies={}, provenance={"origin": "component"},
    )
    archive = export_scene(store, four_player_v4, component, node=EVENT_DETECTION)
    index = json.loads(store.index_path.read_bytes())

    def asset(path: Path) -> dict[str, str]:
        return {"path": path.relative_to(base).as_posix(), "sha256": _sha(path)}

    splits = {
        "seed": 42, "pinned_test_clips": [],
        "train": {"clip_ids": [CLIP_ID]}, "val": {"clip_ids": []}, "test": {"clip_ids": []},
    }
    manifest = base / "manifest.json"
    write_json_atomic(manifest, {
        "schema": "tennis_multiview_benchmark_v1",
        "benchmark_id": "meiji_4cam/multiview-v4", "scene_schema_version": 4,
        "base": {"v2_manifest_sha256": "f" * 64},
        "splits": splits, "ball_events": {}, "totals": {"clips": 1},
        "clips": [{
            "clip_id": CLIP_ID, "frames": 3, "fps": 30.0, "clip_json": asset(clip_json),
            "cameras": [{"camera_id": camera, **asset(media_dir / f"{camera}.mp4")} for camera in cameras],
            "scene": {**asset(store.index_path), "source_sha256": store.source_key, "revision": index["revision"]},
            "exports": {"scene/scene": asset(archive), "scene/metadata": asset(archive.with_suffix(".metadata.json"))},
            "ball_events": {"annotation_sha256": "b" * 64},
        }],
    })
    (base / "README.md").write_text("base readme\n")
    sums = base / "SHA256SUMS"
    sums.write_text("".join(
        f"{_sha(path)}  {path.relative_to(base).as_posix()}\n"
        for path in sorted(base.rglob("*")) if path.is_file()
    ))
    gt = tmp_path / "gt.json"
    mixed = {"player_04": [0, 1], "player_02": [1, 3]}
    write_json_atomic(gt, {
        "schema_version": 1, "identity_scope": "meiji_4cam/video_000",
        "benchmark_version": "multiview-v4", "benchmark_manifest_sha256": _sha(manifest),
        "reid_model_independence": True, "player_definitions": {
            "player_01": {}, "player_02": {}, "player_03": {}, "player_04": {},
        },
        "clips": {"clip_062": {"clip_id": CLIP_ID, "players": [
            {"local_player_id": 0, "scene_track_id": 21, "gt_global_player_id": None,
             "purity": "mixed", "status": "uncertain", "mixed_interval": mixed},
            {"local_player_id": 1, "scene_track_id": 7, "gt_global_player_id": "player_02",
             "purity": "pure", "status": "confirmed", "mixed_interval": None},
            {"local_player_id": 2, "scene_track_id": 15, "gt_global_player_id": "player_03",
             "purity": "pure", "status": "confirmed", "mixed_interval": None},
            {"local_player_id": 3, "scene_track_id": 43, "gt_global_player_id": "player_01",
             "purity": "pure", "status": "confirmed", "mixed_interval": None},
        ]}},
    })
    monkeypatch.setattr(event_benchmark, "CLIP_IDS", (CLIP_ID,))
    for module in (event_benchmark, identity_benchmark):
        monkeypatch.setattr(module, "V4_MANIFEST_SHA256", _sha(manifest))
        monkeypatch.setattr(module, "V4_SUMS_SHA256", _sha(sums))
    sizes = {"train": 1, "val": 0, "test": 0}
    monkeypatch.setattr(identity_benchmark, "SPLIT_SIZES", sizes)
    monkeypatch.setattr(identity_benchmark, "GROUND_TRUTH_SHA256", _sha(gt))
    monkeypatch.setattr(identity_benchmark, "MIXED_INTERVALS", mixed)
    monkeypatch.setattr(dataset, "INDEPENDENT_TEST", frozenset())
    monkeypatch.setattr(dataset, "SPLIT_COUNTS", sizes)
    return Release(base, gt, tmp_path / "multiview-v5", store.index_path, archive, media_dir / "near.mp4")


def test_v5_cli_rejects_annotation_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "multiview-v5"

    def unexpected_build(*_args: Path) -> None:
        pytest.fail("Invalid input reached the benchmark builder")

    monkeypatch.setattr(cli, "build_meiji_v5_benchmark", unexpected_build)
    with pytest.raises(PathContractError, match=r"identity_gt must be an existing file"):
        cli.main([
            "--version", "v5", "--base", str(tmp_path), "--annotations", str(tmp_path),
            "--output", str(output),
        ])
    assert not output.exists()


def test_v5_cli_preserves_original_members_and_verifies_idempotently(
    release: Release, capsys: pytest.CaptureFixture[str],
) -> None:
    args = [
        "--version", "v5", "--base", str(release.base), "--annotations", str(release.gt),
        "--output", str(release.output),
    ]
    before = release.index_path.read_bytes()
    cli.main(args)
    assert json.loads(capsys.readouterr().out)["status"] == "created"
    assert release.index_path.read_bytes() == before
    manifest_path = release.output / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    assert manifest["splits"] == json.loads((release.base / "manifest.json").read_bytes())["splits"]
    row = manifest["clips"][0]
    assert row["scene"]["revision"] == json.loads(before)["revision"] + 1
    for old in (release.archive, release.media):
        assert (release.output / old.relative_to(release.base)).samefile(old)
    assert not (release.output / row["scene"]["path"]).samefile(release.index_path)
    output_archive = release.output / row["exports"]["scene/scene"]["path"]
    with ZipFile(release.archive) as old_members, ZipFile(output_archive) as new_members:
        for member in old_members.namelist():
            assert old_members.read(member) == new_members.read(member)

    scene = load_scene_result(release.output / row["scene"]["path"])
    np.testing.assert_array_equal(scene.player_track_ids, [21, 7, 15, 43])
    np.testing.assert_array_equal(scene.player_global_id_index, [-1, 1, 2, 0])
    np.testing.assert_array_equal(scene.player_frame_global_id_index, [[3, 1, 1], [1, 1, 1], [2, 2, 2], [0, 0, 0]])
    assert scene.metadata["player_identities"]["links_manifest_sha256"] == _sha(
        release.output / "videos/video_000/player_identity_links.json",
    )
    benchmark = dataset.MeijiBenchmark.load(release.output, _sha(manifest_path))
    assert benchmark.scene(CLIP_ID).metadata == scene.metadata
    assert manifest["player_identities"]["by_status"] == {
        "accepted": 3, "unresolved": 0, "new_identity": 0, "mixed_track": 1,
    }

    sums = release.output / "SHA256SUMS"
    original = sums.read_bytes()
    paths = [line.partition("  ")[2] for line in original.decode().splitlines()]
    assert len(paths) == len(set(paths)) == manifest["totals"]["files"] - 1
    cli.main(args)
    assert json.loads(capsys.readouterr().out)["status"] == "verified"
    assert sums.read_bytes() == original


@pytest.mark.integration
def test_v5_sidecars_join_hitter_track_to_the_scene_player_index(release: Release) -> None:
    release.build()
    manifest = json.loads((release.output / "manifest.json").read_bytes())
    refs = manifest["player_identities"]
    registry_ref, links_ref = refs["identity_registry"], refs["player_identity_links"]
    sidecars = load_player_identity_sidecars(
        release.output / registry_ref["path"], release.output / links_ref["path"],
        registry_sha256=registry_ref["sha256"], links_sha256=links_ref["sha256"],
    )
    assert sidecars.registry["schema"] == "tennis_scene.identity_registry.v1"
    assert sidecars.links["schema"] == "tennis_scene.player_identity_links.v1"
    row = manifest["clips"][0]
    scene = load_scene_result(release.output / row["scene"]["path"])
    sidecars.validate_scene(CLIP_ID, scene)
    with np.load(release.output / row["exports"]["scene/scene"]["path"], allow_pickle=False) as archive:
        hitter = HitterScene.from_archive(archive)
    assert scene.ball_event_frame is not None
    frame = int(scene.ball_event_frame[0])
    estimate = estimate_hitter(hitter, frame=frame, frame_uncertainty=0, court_side=-1)
    assert estimate.resolution_status == "resolved"
    assert estimate.local_player_index == 1 and estimate.local_player_id == 7
    p = estimate.local_player_index
    link = sidecars.per_clip[CLIP_ID][p]
    identity = scene.metadata["player_identities"]
    assert link == identity["per_player"][p]
    assert link["local_player_index"] == p
    assert link["player_track_id"] == estimate.local_player_id
    assert scene.player_frame_global_id_index is not None
    registry_index = scene.player_frame_global_id_index[p, frame]
    assert sidecars.registry["registry_ids"][registry_index] == link["global_player_id"] == "player_02"

    identity["links_manifest_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="links_manifest_sha256"):
        sidecars.validate_scene(CLIP_ID, scene)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("schema", "player_identity_links.v1", "tennis_scene.player_identity_links.v1"),
        ("schema_version", True, "schema_version 1"),
        ("identity_registry_sha256", "f" * 64, "disagree with their pinned registry"),
        ("registry_ids", ["player_04", "player_03", "player_02", "player_01"], "disagree with their pinned registry"),
        ("annotation_sha256", None, "annotation_sha256 must be a SHA-256 digest"),
    ],
)
def test_v5_sidecar_reader_rejects_invalid_links_documents(
    release: Release, field: str, value: object, message: str,
) -> None:
    release.build()
    links_path = release.output / identity_benchmark.LINKS_PATH
    registry_path = release.output / identity_benchmark.REGISTRY_PATH
    links = json.loads(links_path.read_bytes())
    links[field] = value
    write_json_atomic(links_path, links)
    with pytest.raises(ValueError, match=message):
        load_player_identity_sidecars(
            registry_path, links_path, registry_sha256=_sha(registry_path), links_sha256=_sha(links_path),
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("local_player_index", 7, "match the P axis"),
        ("local_player_id", 1, "uses local_player_index and player_track_id"),
        ("player_track_id", 21, "duplicate player_track_id"),
    ],
)
def test_v5_sidecar_reader_rejects_ambiguous_local_keys(
    release: Release, field: str, value: int, message: str,
) -> None:
    release.build()
    links_path = release.output / identity_benchmark.LINKS_PATH
    registry_path = release.output / identity_benchmark.REGISTRY_PATH
    links = json.loads(links_path.read_bytes())
    links["links"][1][field] = value
    write_json_atomic(links_path, links)
    with pytest.raises(ValueError, match=message):
        load_player_identity_sidecars(
            registry_path, links_path, registry_sha256=_sha(registry_path), links_sha256=_sha(links_path),
        )


@pytest.mark.parametrize("filename", ["manifest.json", "SHA256SUMS", "gt.json", "near.mp4"])
def test_v5_rejects_mismatched_pins_without_publishing(release: Release, filename: str) -> None:
    path = {
        "manifest.json": release.base / "manifest.json", "SHA256SUMS": release.base / "SHA256SUMS",
        "gt.json": release.gt, "near.mp4": release.media,
    }[filename]
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        release.build()
    assert not release.output.exists()


@pytest.mark.parametrize("fault", ["duplicate", "missing", "corrupted", "copied_shared"])
def test_v5_refuses_invalid_existing_release(release: Release, fault: str) -> None:
    release.build()
    path = release.output / "README.md"
    sums = release.output / "SHA256SUMS"
    if fault == "duplicate":
        sums.write_bytes(sums.read_bytes() + sums.read_bytes().splitlines(keepends=True)[0])
        message = "duplicate checksum path"
    elif fault == "missing":
        path.unlink()
        message = "describe every benchmark file"
    elif fault == "corrupted":
        path.write_bytes(path.read_bytes() + b"\n")
        message = "SHA-256 mismatch"
    else:
        copied = release.output / release.media.relative_to(release.base)
        copied.unlink()
        copied.write_bytes(release.media.read_bytes())
        message = "changed a shared v4 file"
    with pytest.raises(ValueError, match=message):
        release.build()


def test_v5_bit_comparison_detects_signed_zero_change(release: Release) -> None:
    release.build()
    manifest = json.loads((release.output / "manifest.json").read_bytes())
    archive = release.output / manifest["clips"][0]["exports"]["scene/scene"]["path"]
    with np.load(archive, allow_pickle=False) as archive_file:
        arrays = dict(archive_file)
    assert np.signbit(arrays["player_position"][0, 0, 0])
    arrays["player_position"][0, 0, 0] = 0.0
    np.savez_compressed(archive, **arrays)
    with pytest.raises(ValueError, match="changed original array player_position"):
        verify_scene_archive_extension(release.archive, archive, added_fields=PLAYER_IDENTITY_FIELDS)
