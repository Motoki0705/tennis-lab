from pathlib import Path

import pytest

from src.tennis_scene.generate_dataset.manifest import load_match_clips
from src.tennis_scene.human_annotation import export
from src.tennis_scene.human_annotation.export import plan_clip_export
from tests.support.tennis_scene.human_annotation.export_inputs import make_settings
from tests.support.tennis_scene.video_dataset import add_clip
from tests.unit.tennis_scene.human_annotation.conftest import (
    match_layout as match_layout,
)
from tests.unit.tennis_scene.human_annotation.conftest import (
    path_resolver as path_resolver,
)
from tests.unit.tennis_scene.human_annotation.conftest import (
    two_camera_infos as two_camera_infos,
)
from tests.unit.tennis_scene.human_annotation.conftest import (
    two_camera_project as two_camera_project,
)


@pytest.mark.parametrize("exchanged", [False, True], ids=["before", "after"])
def test_interrupted_overwrite_keeps_the_clip_in_the_inventory(
    tmp_path, two_camera_project, two_camera_infos, monkeypatch, exchanged
):
    settings = make_settings(tmp_path, overwrite=True)
    plan = plan_clip_export(two_camera_project, two_camera_infos, two_camera_project.clips[0], settings)
    root = plan.layout.root
    destination = add_clip(root, f"{plan.layout.match_id}/{plan.clip_name}", cameras=2)
    other_clip_id = f"{plan.layout.match_id}/clip_002"
    add_clip(root, other_clip_id, cameras=2)
    staging = root / ".private-export" / plan.clip_name
    (staging / "media").mkdir(parents=True)
    (staging / "clip.json").write_bytes((destination / "clip.json").read_bytes())
    camera = Path("media/cam0.mp4")
    previous_media = (destination / camera).read_bytes()
    (staging / camera).write_bytes(b"replacement clip")
    rename = export.renameat2

    def interrupt(source, target, *, flags):
        assert (destination / camera).read_bytes() == previous_media
        if exchanged:
            rename(source, target, flags=flags)
        raise KeyboardInterrupt

    monkeypatch.setattr(export, "renameat2", interrupt)
    with pytest.raises(KeyboardInterrupt):
        export.publish_export(staging, plan, overwrite=True)

    assert set(load_match_clips(root)) == {f"{plan.layout.match_id}/{plan.clip_name}", other_clip_id}
    assert (destination / camera).read_bytes() == (b"replacement clip" if exchanged else previous_media)
