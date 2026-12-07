"""Clip export planning and atomic publication."""

from pathlib import Path

import pytest

from src.tennis_scene.generate_dataset.manifest import load_match_clips
from src.tennis_scene.human_annotation import export
from src.tennis_scene.human_annotation.export import ExportSettings, plan_clip_export
from src.tennis_scene.human_annotation.project import Clip, HumanAnnotationProject
from src.utils.video import VideoInfo
from tests.support.tennis_scene.video_dataset import add_clip


def make_settings(
    tmp_path: Path,
    *,
    fps: float | None = None,
    width: int | None = None,
    height: int | None = None,
    crf: int = 17,
    overwrite: bool = False,
) -> ExportSettings:
    return ExportSettings(
        output_dir=tmp_path / "match_001",
        fps=fps,
        width=width,
        height=height,
        crf=crf,
        overwrite=overwrite,
    )


def test_export_settings_rejects_the_removed_implicit_defaults(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="required positional arguments"):
        ExportSettings(output_dir=tmp_path / "match_001")  # type: ignore[call-arg]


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


class TestPlanClipExport:
    def test_frame_mapping_with_offsets(
        self,
        two_camera_project: HumanAnnotationProject,
        two_camera_infos: list[VideoInfo],
        tmp_path: Path,
    ) -> None:
        clip = Clip(name="clip_001", start_sec=2.0, end_sec=3.0)
        plan = plan_clip_export(
            two_camera_project, two_camera_infos, clip, make_settings(tmp_path)
        )
        assert plan.fps == 30.0
        assert (plan.width, plan.height) == (64, 36)
        assert plan.num_frames == 30
        # cam0: local = global -> indices 60..89
        assert plan.cameras[0].frame_indices == tuple(range(60, 90))
        # cam1: offset -1 -> local = global - 1 -> indices 30..59
        assert plan.cameras[1].frame_indices == tuple(range(30, 60))

    def test_explicit_fps_resamples(
        self,
        two_camera_project: HumanAnnotationProject,
        two_camera_infos: list[VideoInfo],
        tmp_path: Path,
    ) -> None:
        clip = Clip(name="clip_001", start_sec=2.0, end_sec=3.0)
        plan = plan_clip_export(
            two_camera_project,
            two_camera_infos,
            clip,
            make_settings(tmp_path, fps=15.0),
        )
        assert plan.num_frames == 15
        # 30fps source sampled at 15fps -> every second frame
        assert plan.cameras[0].frame_indices == tuple(range(60, 90, 2))

    def test_mixed_fps_requires_explicit_target(
        self, two_camera_project: HumanAnnotationProject, tmp_path: Path
    ) -> None:
        infos = [
            VideoInfo(fps=30.0, width=64, height=36, frame_count=300),
            VideoInfo(fps=25.0, width=64, height=36, frame_count=200),
        ]
        clip = Clip(name="clip_001", start_sec=2.0, end_sec=3.0)
        with pytest.raises(ValueError, match="mixed fps"):
            plan_clip_export(two_camera_project, infos, clip, make_settings(tmp_path))

    def test_mixed_resolution_requires_explicit_target(
        self, two_camera_project: HumanAnnotationProject, tmp_path: Path
    ) -> None:
        infos = [
            VideoInfo(fps=30.0, width=64, height=36, frame_count=300),
            VideoInfo(fps=30.0, width=96, height=64, frame_count=240),
        ]
        clip = Clip(name="clip_001", start_sec=2.0, end_sec=3.0)
        with pytest.raises(ValueError, match="mixed resolutions"):
            plan_clip_export(two_camera_project, infos, clip, make_settings(tmp_path))
        plan = plan_clip_export(
            two_camera_project,
            infos,
            clip,
            make_settings(tmp_path, width=96, height=64),
        )
        assert (plan.width, plan.height) == (96, 64)

    def test_width_without_height_raises(
        self,
        two_camera_project: HumanAnnotationProject,
        two_camera_infos: list[VideoInfo],
        tmp_path: Path,
    ) -> None:
        clip = Clip(name="clip_001", start_sec=2.0, end_sec=3.0)
        with pytest.raises(ValueError, match="set together"):
            plan_clip_export(
                two_camera_project,
                two_camera_infos,
                clip,
                make_settings(tmp_path, width=96),
            )

    def test_odd_target_size_raises(
        self,
        two_camera_project: HumanAnnotationProject,
        two_camera_infos: list[VideoInfo],
        tmp_path: Path,
    ) -> None:
        clip = Clip(name="clip_001", start_sec=2.0, end_sec=3.0)
        with pytest.raises(ValueError, match="even"):
            plan_clip_export(
                two_camera_project,
                two_camera_infos,
                clip,
                make_settings(tmp_path, width=95, height=64),
            )

    def test_out_of_coverage_names_camera(
        self,
        two_camera_project: HumanAnnotationProject,
        two_camera_infos: list[VideoInfo],
        tmp_path: Path,
    ) -> None:
        # cam1 covers global [1, 9]; clip starts before that
        clip = Clip(name="clip_001", start_sec=0.0, end_sec=2.0)
        with pytest.raises(ValueError, match="camera 'cam1' does not cover"):
            plan_clip_export(
                two_camera_project, two_camera_infos, clip, make_settings(tmp_path)
            )

    def test_sub_frame_clip_raises(
        self,
        two_camera_project: HumanAnnotationProject,
        two_camera_infos: list[VideoInfo],
        tmp_path: Path,
    ) -> None:
        clip = Clip(name="clip_001", start_sec=2.0, end_sec=2.01)
        with pytest.raises(ValueError, match="shorter"):
            plan_clip_export(
                two_camera_project, two_camera_infos, clip, make_settings(tmp_path)
            )

    def test_infos_length_mismatch_raises(
        self, two_camera_project: HumanAnnotationProject, tmp_path: Path
    ) -> None:
        clip = Clip(name="clip_001", start_sec=2.0, end_sec=3.0)
        with pytest.raises(ValueError, match="must match sources"):
            plan_clip_export(
                two_camera_project,
                [VideoInfo(fps=30.0, width=64, height=36, frame_count=300)],
                clip,
                make_settings(tmp_path),
            )
