from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import pytest

from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_export import export_scene
from src.tennis_scene.schema import SceneResult
from src.utils.io import write_json_atomic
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
