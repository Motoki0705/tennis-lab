"""Verify the match inventory against published files and component ancestry."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import pytest

from src.tennis_scene.archive import load_scene_result
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_manifest import (
    generate_match_manifest,
    read_match_inventory,
    refresh_point_review_checksums,
    verify_match_manifest,
)
from src.tennis_scene.match_manifest.__main__ import main
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_export import export_scene
from src.tennis_scene.pipeline.storage.scene_source import read_scene_source
from src.tennis_scene.schema import SceneResult
from src.utils.io import json_value, write_json_atomic
from tests.support.tennis_scene.video_dataset import add_clip


@pytest.fixture
def reconstructed_match(tmp_path: Path, v2_scene: SceneResult) -> MatchLayout:
    layout = MatchLayout(tmp_path / "match_007")
    name = "clip_012"
    clip_id = layout.clip_id(name)
    clip = add_clip(
        layout.root, clip_id, frames=3, cameras=2, width=640, height=360
    )
    root = layout.clip_scene_dir(name)
    videos = []
    for camera in ("cam0", "cam1"):
        path = clip / "media" / f"{camera}.mp4"
        videos.append({
            "camera_id": camera,
            "path": str(path.resolve()),
            "sha256": sha256(path.read_bytes()).hexdigest(),
            "num_frames": 3,
            "fps": 30.0,
            "width": 640,
            "height": 360,
        })
    store = ClipStore(root, {"clip_id": clip_id, "videos": videos})
    source = store.publish(
        "court", v2_scene.court_kp, ArtifactCodec(type(v2_scene.court_kp)),
        schema="court", version=1, identity={"task": "court"}, dependencies={}, provenance={},
    )
    scene = store.publish(
        "scene_assembly", v2_scene, ArtifactCodec(SceneResult),
        schema="scene_result", version=2, identity={"task": "assembly"},
        dependencies={"court": source}, provenance={},
    )
    archive = export_scene(store, v2_scene, scene, node="scene_assembly")
    config = root / "configs" / "pipeline.yaml"
    config.parent.mkdir()
    config.write_text("device: cpu\n")
    write_json_atomic(root / "annotation.json", {
        "clip_id": clip_id,
        "clip_manifest_sha256": sha256(layout.clip_json(name).read_bytes()).hexdigest(),
        "media_sha256": {video["camera_id"]: video["sha256"] for video in videos},
        "scene_index": "scene.json",
        "scene_result": archive.relative_to(root).as_posix(),
        "pipeline_config": config.relative_to(root).as_posix(),
    })
    return layout


def test_manifest_hashes_the_selected_match_and_is_reproducible(
    reconstructed_match: MatchLayout,
) -> None:
    layout = reconstructed_match
    summary = generate_match_manifest(layout.root)
    checksums = layout.checksums.read_text()
    assert verify_match_manifest(layout.root) == summary
    assert generate_match_manifest(layout.root) == summary
    assert layout.checksums.read_text() == checksums
    for line in checksums.splitlines():
        digest, name = line.split("  ", maxsplit=1)
        assert not Path(name).is_absolute()
        assert sha256((layout.root / name).read_bytes()).hexdigest() == digest
    assert summary["clips"] == 1
    doc = json.loads(layout.manifest_json.read_bytes())
    assert doc["schema"] == "tennis_scene.match_manifest"
    assert doc["clips"][0]["scene"]["path"] == "clips/clip_012/scene/scene.json"
    root, index = read_match_inventory(layout.root).scene_index("match_007/clip_012")
    assert index["source"]["videos"][0]["path"] == "clips/clip_012/media/cam0.mp4"
    assert read_scene_source(root, index["source"]).paths[0] == layout.clip_video("clip_012", "cam0")
    scene = load_scene_result(layout.clip_scene_dir("clip_012"))
    assert float(scene.ball_uv[1, 2, 0]) == 0.875


def test_manifest_rejects_changed_component_bytes_even_on_generation(
    reconstructed_match: MatchLayout,
) -> None:
    root = reconstructed_match.clip_scene_dir("clip_012")
    array = next((root / "components/court").glob("*/*.npy"))
    with array.open("ab") as stream:
        stream.write(b"changed")

    with pytest.raises(ValueError, match="Component array checksum mismatch"):
        generate_match_manifest(reconstructed_match.root)
    assert not reconstructed_match.manifest_json.exists()


@pytest.mark.parametrize("missing", ["retained_descriptor", "upstream_array"])
def test_manifest_rejects_missing_retained_multiview_inputs(
    reconstructed_match: MatchLayout, v2_scene: SceneResult, missing: str,
) -> None:
    layout = reconstructed_match
    root = layout.clip_scene_dir("clip_012")
    index = json.loads((root / "scene.json").read_bytes())
    store = ClipStore(root, index["source"])
    upstream = store.publish(
        "legacy_court", v2_scene.court_kp, ArtifactCodec(type(v2_scene.court_kp)),
        schema="court", version=1, identity={"task": "legacy_court"}, dependencies={}, provenance={}, adopt=False,
    )
    retained = store.publish(
        "scene_assembly", v2_scene, ArtifactCodec(SceneResult), schema="scene_result", version=2,
        identity={"task": "legacy_assembly"}, dependencies={"court": upstream}, provenance={}, adopt=False,
    )
    pins = {"legacy_scene": json_value(retained)}
    multiview = store.publish(
        "multiview_scene_inputs", {"pins": pins}, ArtifactCodec(dict), schema="multiview_scene_inputs", version=1,
        identity={"pins": pins}, dependencies={}, provenance={},
    )
    active = store.publish(
        "scene_assembly", v2_scene, ArtifactCodec(SceneResult), schema="scene_result", version=2,
        identity={"task": "multiview_assembly"}, dependencies={"inputs": multiview}, provenance={},
    )
    archive = export_scene(store, v2_scene, active, node="scene_assembly")
    marker_path = root / "annotation.json"
    marker = json.loads(marker_path.read_bytes())
    write_json_atomic(marker_path, {**marker, "scene_result": archive.relative_to(root).as_posix()})
    assert generate_match_manifest(layout.root) == verify_match_manifest(layout.root)
    checksums = layout.checksums.read_bytes()
    if missing == "retained_descriptor":
        (root / retained.path).unlink()
    else:
        next((root / upstream.path).parent.glob("*.npy")).unlink()
    for command in (verify_match_manifest, generate_match_manifest):
        with pytest.raises(ValueError, match="Component (descriptor path/|array )checksum mismatch"):
            command(layout.root)
    assert layout.checksums.read_bytes() == checksums


def test_manifest_command_uses_the_match_directory(
    reconstructed_match: MatchLayout, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(reconstructed_match.root.parent)
    main(["generate", reconstructed_match.match_id])
    generated = json.loads(capsys.readouterr().out)
    main(["verify", reconstructed_match.match_id])
    assert json.loads(capsys.readouterr().out) == generated
    assert generated["match_id"] == reconstructed_match.match_id


def test_manifest_rejects_files_added_after_publication(
    reconstructed_match: MatchLayout,
) -> None:
    layout = reconstructed_match
    generate_match_manifest(layout.root)
    layout.point_outcome_review_json.parent.mkdir()
    write_json_atomic(layout.point_outcome_review_json, {})

    with pytest.raises(ValueError, match="SHA256SUMS disagrees"):
        verify_match_manifest(layout.root)

    published = read_match_inventory(layout.root)
    digest = sha256(layout.point_outcome_review_json.read_bytes()).hexdigest()
    refresh_point_review_checksums(published, review_sha256=digest)
    updated = read_match_inventory(layout.root)
    assert updated.manifest_sha256 == published.manifest_sha256
    assert updated.checksums == {
        **published.checksums, "human_annotation/point_outcome_review.json": digest,
    }
    assert verify_match_manifest(layout.root)["files"] == len(updated.checksums)


def test_review_registration_rejects_a_second_edit_before_writing_checksums(
    reconstructed_match: MatchLayout,
) -> None:
    layout = reconstructed_match
    generate_match_manifest(layout.root)
    inventory = read_match_inventory(layout.root)
    checksums = layout.checksums.read_bytes()
    write_json_atomic(layout.point_outcome_review_json, {})
    config = layout.clip_scene_dir("clip_012") / "configs" / "pipeline.yaml"
    config.write_text("device: cuda\n")
    with pytest.raises(ValueError, match="other than the point outcome review"):
        refresh_point_review_checksums(
            inventory, review_sha256=sha256(layout.point_outcome_review_json.read_bytes()).hexdigest(),
        )
    assert layout.checksums.read_bytes() == checksums


def test_manifest_requires_the_match_scene_directory(
    reconstructed_match: MatchLayout,
) -> None:
    layout = reconstructed_match
    legacy = layout.clip_dir("clip_012") / "annotations" / "tennis_scene"
    legacy.parent.mkdir()
    layout.clip_scene_dir("clip_012").rename(legacy)

    with pytest.raises(ValueError, match="clips/clip_012/scene/scene.json"):
        generate_match_manifest(layout.root)
