"""End-to-end clip export: synthetic multi-camera videos -> synchronized clips.

Verifies the full encode/decode round trip of the human annotation exporter:
frame mapping under sync offsets, letterboxing to a common resolution, the
pipeline contract (equal fps / frame count / resolution), and the clip.json
manifest.
"""

import signal
import sys
import threading
import traceback
from concurrent.futures import Future
from contextlib import nullcontext
from multiprocessing import Pipe
from pathlib import Path
from time import monotonic, sleep
from typing import Literal

import av
import numpy as np
import pytest

from src.tennis_scene.camera_calibration import (
    CalibratedCamera,
    CameraCalibration,
    FrameClock,
    save_camera_calibration,
)
from src.tennis_scene.generate_dataset.manifest import load_match_clips
from src.tennis_scene.human_annotation import export
from src.tennis_scene.human_annotation.export import (
    ClipExportPlan,
    ExportSettings,
    encode_clip,
    export_clips,
    plan_clip_export,
    verify_existing_export,
)
from src.tennis_scene.human_annotation.project import (
    Clip,
    ClipScore,
    ClipSource,
    HumanAnnotationProject,
    MatchSettings,
)
from src.tennis_scene.human_annotation.storage import save_annotation
from src.tennis_scene.human_annotation.web.exporting import _encode_worker
from src.tennis_scene.match_layout import MatchLayout
from src.utils.geometry.lens import LensCamera, LensFreeView
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import load_json
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import ScoreCount
from src.utils.video import VideoReadError, probe_video_info, read_video_rgb
from src.utils.video.gpu import GpuVideoUnavailable
from src.utils.video.transcode import X264, Nvenc, copy_frames
from src.utils.video.writer import save_video_rgb
from tests.support.gpu_video import let_ffmpeg_use_the_gpu

FPS = 30.0


def export_settings(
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


def encode_local_index(index: int) -> tuple[int, int]:
    """Map a local frame index to (R, G) intensities robust to H.264 loss."""
    return ((index % 16) * 16 + 8, (index // 16) * 16 + 8)


def decode_local_index(region_rgb: np.ndarray) -> int:
    r = int(round((float(region_rgb[..., 0].mean()) - 8) / 16))
    g = int(round((float(region_rgb[..., 1].mean()) - 8) / 16))
    return g * 16 + r


def make_camera_video(path: Path, num_frames: int, width: int, height: int) -> None:
    """Each frame encodes its own local index in solid R/G intensities."""
    frames: np.ndarray = np.zeros((num_frames, height, width, 3), dtype=np.uint8)
    for i in range(num_frames):
        r, g = encode_local_index(i)
        frames[i, :, :, 0] = r
        frames[i, :, :, 1] = g
    save_video_rgb(frames, path, fps=FPS, crf=10)


@pytest.fixture
def synced_project(tmp_path: Path) -> HumanAnnotationProject:
    """cam0: 120f 64x48 offset 0; cam1: 150f 96x64 offset +0.5s.

    cam1's offset means global t maps to local t + 0.5s, i.e. cam1 covers
    global [-0.5, 4.5]s while cam0 covers [0, 4]s.
    """
    layout = MatchLayout(tmp_path / "match_001")
    layout.raw_dir.mkdir(parents=True)
    cam0 = layout.raw_video("cam0")
    cam1 = layout.raw_video("cam1")
    make_camera_video(cam0, num_frames=120, width=64, height=48)
    make_camera_video(cam1, num_frames=150, width=96, height=64)
    return HumanAnnotationProject(
        match_id=layout.match_id,
        sources=[
            ClipSource(path=cam0, camera_id="cam0", offset_sec=0.0),
            ClipSource(path=cam1, camera_id="cam1", offset_sec=0.5),
        ],
        clips=[Clip(name="clip_000", start_sec=1.0, end_sec=3.0)],
    )


class TestClipExportRoundTrip:
    def test_exported_clip_satisfies_pipeline_contract(
        self, synced_project: HumanAnnotationProject, tmp_path: Path
    ) -> None:
        settings = export_settings(tmp_path, width=96, height=64, crf=10)
        results = export_clips(synced_project, settings)
        assert len(results) == 1
        clip_dir = results[0].clip_dir

        infos = [
            probe_video_info(clip_dir / "media" / "cam0.mp4"),
            probe_video_info(clip_dir / "media" / "cam1.mp4"),
        ]
        # The exact contract enforced by TennisSceneOrchestrator.
        assert infos[0].frame_count == infos[1].frame_count == 60
        assert infos[0].fps == pytest.approx(infos[1].fps) == pytest.approx(FPS)
        assert (infos[0].width, infos[0].height) == (96, 64)
        assert (infos[1].width, infos[1].height) == (96, 64)

    def test_frame_content_maps_to_synced_source_frames(
        self, synced_project: HumanAnnotationProject, tmp_path: Path
    ) -> None:
        settings = export_settings(tmp_path, width=96, height=64, crf=10)
        clip_dir = export_clips(synced_project, settings)[0].clip_dir

        cam0 = read_video_rgb(clip_dir / "media" / "cam0.mp4")
        cam1 = read_video_rgb(clip_dir / "media" / "cam1.mp4")
        for k in [0, 17, 59]:
            # cam0: local = global -> index 30 + k (center crop avoids padding)
            assert decode_local_index(cam0[k, 24:40, 36:60]) == 30 + k
            # cam1: local = global + 0.5 -> index 45 + k
            assert decode_local_index(cam1[k, 24:40, 36:60]) == 45 + k

    def test_manifest_plugs_into_pipeline(
        self, synced_project: HumanAnnotationProject, tmp_path: Path
    ) -> None:
        synced_project.match = MatchSettings("青", "赤", ScoringRules.soft_tennis(7), "A")
        synced_project.clips[0].score = ClipScore(
            "confirmed", ScoreCount(points=(1, 2)), "anchor", "A", "auto", "B", ""
        )
        settings = export_settings(tmp_path, width=96, height=64, crf=10)
        result = export_clips(synced_project, settings)[0]
        manifest = load_json(result.manifest_path)

        assert manifest["camera_ids"] == ["cam0", "cam1"]
        assert manifest["created_by"] == "human"
        assert manifest["clip_id"] == "match_001/clip_000"
        assert "score" not in manifest and "match" not in manifest
        assert manifest["video_paths"] == ["clips/clip_000/media/cam0.mp4", "clips/clip_000/media/cam1.mp4"]
        assert manifest["num_frames"] == 60
        assert manifest["fps"] == pytest.approx(FPS)
        assert (manifest["width"], manifest["height"]) == (96, 64)
        assert manifest["cameras"][0]["source_frame_start"] == 30
        assert manifest["cameras"][1]["source_frame_start"] == 45
        # cam0 (64x48) was letterboxed into 96x64; cam1 was native.
        assert manifest["cameras"][0]["letterbox"] is not None
        assert manifest["cameras"][1]["letterbox"] is None
        for name in manifest["video_paths"]:
            assert (settings.output_dir / name).exists()

        save_annotation(MatchLayout(settings.output_dir), synced_project)
        inventory = load_match_clips(settings.output_dir)
        assert tuple(inventory) == ("match_001/clip_000",)
        assert not (settings.output_dir / "dataset.json").exists()

    def test_mixed_resolution_without_target_raises(
        self, synced_project: HumanAnnotationProject, tmp_path: Path
    ) -> None:
        settings = export_settings(tmp_path)
        with pytest.raises(ValueError, match="mixed resolutions"):
            export_clips(synced_project, settings)

    def test_clip_outside_coverage_raises(
        self, synced_project: HumanAnnotationProject, tmp_path: Path
    ) -> None:
        synced_project.clips = [Clip(name="early", start_sec=-0.4, end_sec=0.5, key="clip_000")]
        settings = export_settings(tmp_path, width=96, height=64)
        with pytest.raises(ValueError, match="cam0.*does not cover"):
            export_clips(synced_project, settings)

    def test_overwrite_protection(
        self, synced_project: HumanAnnotationProject, tmp_path: Path
    ) -> None:
        settings = export_settings(tmp_path, width=96, height=64, crf=10)
        export_clips(synced_project, settings)
        with pytest.raises(ValueError, match="not empty"):
            export_clips(synced_project, settings)
        overwrite_settings = export_settings(
            tmp_path, width=96, height=64, crf=10, overwrite=True
        )
        assert len(export_clips(synced_project, overwrite_settings)) == 1

    def test_clip_name_selection(
        self, synced_project: HumanAnnotationProject, tmp_path: Path
    ) -> None:
        synced_project.clips.append(Clip(name="clip_001", start_sec=3.0, end_sec=3.5))
        settings = export_settings(tmp_path, width=96, height=64, crf=10)
        results = export_clips(synced_project, settings, clip_names=["clip_001"])
        assert len(results) == 1
        assert results[0].clip_dir.name == "clip_001"
        assert results[0].clip_dir.parent.name == "clips"
        assert results[0].clip_dir.parent.parent.name == "match_001"
        with pytest.raises(KeyError, match="not found"):
            export_clips(synced_project, settings, clip_names=["nope"])


class TestLensRemoval:
    """A calibrated match shows every point where the pinhole camera of clip.json does."""

    SIZE = (320, 240)
    # Drawn well away from the centre, where this lens moves a point by many pixels.
    DOT = (270, 60)

    def lens_free(self, name: str) -> LensFreeView:
        turned = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        K = np.array([[200.0, 0, 160], [0, 200.0, 120], [0, 0, 1]])
        flat = np.array([[150.0, 0, 160], [0, 150.0, 120], [0, 0, 1]])
        lens = LensCamera(
            PinholeCamera(name, K, turned, np.zeros(3)), "fisheye", (0.05, 0.0)
        )
        return LensFreeView(lens, PinholeCamera(name, flat, turned, np.zeros(3)))

    @pytest.fixture
    def project(self, tmp_path: Path) -> HumanAnnotationProject:
        layout = MatchLayout(tmp_path / "match_001")
        layout.raw_dir.mkdir(parents=True)
        # cam1 has half the size, so its pictures are fitted into the clip first.
        for name, scale in (("cam0", 1), ("cam1", 2)):
            width, height = (n // scale for n in self.SIZE)
            x, y = (n // scale for n in self.DOT)
            frames: np.ndarray = np.zeros((12, height, width, 3), np.uint8)
            r = 6 // scale
            frames[:, y - r : y + r, x - r : x + r] = 255
            save_video_rgb(frames, layout.raw_video(name), fps=FPS, crf=10)
        clock = FrameClock(0.0, 0.0, 0.0)
        cameras = tuple(
            CalibratedCamera(name, self.lens_free(name), clock) for name in ("cam0", "cam1")
        )
        save_camera_calibration(
            layout,
            CameraCalibration("match_001", self.SIZE, cameras, {"name": "test"}),
        )
        return HumanAnnotationProject(
            match_id=layout.match_id,
            sources=[
                ClipSource(path=layout.raw_video(n), camera_id=n, offset_sec=0.0)
                for n in ("cam0", "cam1")
            ],
            clips=[Clip(name="clip_000", start_sec=0.0, end_sec=0.2)],
        )

    def test_a_point_moves_to_its_pinhole_position(
        self, project: HumanAnnotationProject, tmp_path: Path
    ) -> None:
        settings = export_settings(tmp_path, width=320, height=240, crf=10)
        result = export_clips(project, settings)[0]
        manifest = load_json(result.manifest_path)
        for name, block in zip(("cam0", "cam1"), manifest["cameras"], strict=True):
            bent = self.lens_free(name)
            drawn = np.array([self.DOT], float) - 0.5  # centre of the even square
            expected = bent.points(drawn)[0]
            assert np.linalg.norm(expected - drawn) > 15
            shown = read_video_rgb(result.clip_dir / "media" / f"{name}.mp4")[3, ..., 1]
            rows, columns = np.nonzero(shown > 128)
            assert (columns.mean(), rows.mean()) == pytest.approx(expected, abs=0.7)
            assert block["lens_free"]["K"] == bent.view.intrinsic.tolist()
            assert block["lens_free"]["R"] == bent.view.rotation.tolist()

    def test_a_camera_without_a_lens_keeps_its_pictures(
        self, project: HumanAnnotationProject, tmp_path: Path
    ) -> None:
        layout = MatchLayout(tmp_path / "match_001")
        layout.camera_calibration_json.unlink()
        cameras = (
            CalibratedCamera("cam0", None, None),
            CalibratedCamera("cam1", self.lens_free("cam1"), None),
        )
        save_camera_calibration(
            layout,
            CameraCalibration("match_001", self.SIZE, cameras, {"name": "test"}),
        )
        settings = export_settings(tmp_path, width=320, height=240, crf=10)
        result = export_clips(project, settings)[0]
        blocks = load_json(result.manifest_path)["cameras"]
        assert ["lens_free" in block for block in blocks] == [False, True]
        shown = []
        for name in ("cam0", "cam1"):
            picture = read_video_rgb(result.clip_dir / "media" / f"{name}.mp4")[3, ..., 1]
            rows, columns = np.nonzero(picture > 128)
            shown.append((columns.mean(), rows.mean()))
        drawn = np.array(self.DOT) - 0.5
        assert shown[0] == pytest.approx(drawn, abs=0.7)
        assert np.linalg.norm(shown[1] - drawn) > 15

    @pytest.mark.parametrize("encoder", ["cpu", pytest.param("gpu", marks=pytest.mark.cuda)])
    def test_no_picture_leaves_the_chosen_encoder(
        self,
        project: HumanAnnotationProject,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        encoder: Literal["cpu", "gpu"],
    ) -> None:
        """The lens and another size are no reason to take a detour over the CPU."""
        if encoder == "gpu":
            monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
            let_ffmpeg_use_the_gpu()
        monkeypatch.setattr(export, "_write_converted_video", pytest.fail)
        settings = export_settings(tmp_path, width=320, height=240, crf=10)
        infos = [probe_video_info(source.path) for source in project.sources]
        plan = plan_clip_export(project, infos, project.clips[0], settings)
        encode_clip(plan, tmp_path / "staged", crf=10, encoder=encoder, on_cpu=pytest.fail)
        for name in ("cam0", "cam1"):
            shown = read_video_rgb(tmp_path / f"staged/media/{name}.mp4")[3, ..., 1]
            rows, columns = np.nonzero(shown > 128)
            expected = self.lens_free(name).points(np.array([self.DOT], float) - 0.5)[0]
            assert (columns.mean(), rows.mean()) == pytest.approx(expected, abs=0.7)

    def test_the_gpu_is_asked_for_the_memory_to_redraw(
        self, project: HumanAnnotationProject, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asked: list[bool] = []

        def reserve(videos: int, *, pixels: int, redrawn: bool) -> None:
            asked.append(redrawn)
            raise GpuVideoUnavailable("asked")

        monkeypatch.setattr(export, "reserve_gpu_video", reserve)
        settings = export_settings(tmp_path, width=320, height=240)
        infos = [probe_video_info(source.path) for source in project.sources]
        for lens in (True, False):
            if not lens:
                MatchLayout(settings.output_dir).camera_calibration_json.unlink()
                infos[1] = infos[0]
            plan = plan_clip_export(project, infos, project.clips[0], settings)
            with pytest.raises(GpuVideoUnavailable, match="asked"):
                encode_clip(plan, tmp_path / "staged", crf=17, encoder="gpu")
        assert asked == [True, False]

    def test_clips_of_another_calibration_are_not_accepted(
        self, project: HumanAnnotationProject, tmp_path: Path
    ) -> None:
        settings = export_settings(tmp_path, width=320, height=240)
        export_clips(project, settings)
        layout = MatchLayout(settings.output_dir)
        infos = [probe_video_info(source.path) for source in project.sources]

        def current() -> bool:
            plan = plan_clip_export(project, infos, project.clips[0], settings)
            return verify_existing_export(plan, settings)

        assert current()
        layout.camera_calibration_json.unlink()
        with pytest.raises(ValueError, match="differs from current edit/settings"):
            current()


class TestPictureSizes:
    """Every point of a recording keeps the place that clip.json gives with its borders."""

    @pytest.fixture
    def export_dot(self, tmp_path: Path):
        """Record a white square of 8 pixels at (30, 20) and export it into 192x96."""

        def export_size(width: int, height: int) -> tuple[np.ndarray, dict]:
            layout = MatchLayout(tmp_path / "match_001")
            layout.raw_dir.mkdir(parents=True)
            frames: np.ndarray = np.full((6, height, width, 3), 90, np.uint8)
            frames[:, 16:24, 26:34] = 255
            save_video_rgb(frames, layout.raw_video("cam0"), fps=FPS, crf=5)
            project = HumanAnnotationProject(
                match_id=layout.match_id,
                sources=[ClipSource(layout.raw_video("cam0"), "cam0", 0.0)],
                clips=[Clip(name="clip_000", start_sec=0.0, end_sec=0.1)],
            )
            settings = export_settings(tmp_path, width=192, height=96, crf=5)
            result = export_clips(project, settings)[0]
            picture = read_video_rgb(result.clip_dir / "media/cam0.mp4")[1, ..., 1]
            return picture, load_json(result.manifest_path)["cameras"][0]["letterbox"]

        return export_size

    @pytest.mark.parametrize(
        ("size", "converted"),
        # Enlarged this much, the edges and the first centres are 0.8 pixels apart.
        [((48, 36), False), ((128, 96), False), ((256, 192), True)],
        ids=["enlarged", "only borders", "reduced"],
    )
    def test_borders_and_scale_are_those_of_the_manifest(
        self, export_dot, monkeypatch: pytest.MonkeyPatch, size: tuple[int, int], converted: bool
    ) -> None:
        calls: list[int] = []
        convert = export._write_converted_video

        def counted(*args) -> None:
            calls.append(1)
            convert(*args)

        monkeypatch.setattr(export, "_write_converted_video", counted)
        picture, fit = export_dot(*size)
        assert bool(calls) == converted
        assert fit["scale"] == pytest.approx(96 / size[1])
        rows, columns = np.nonzero(picture > 190)
        expected = np.array([30, 20]) * fit["scale"] + (fit["pad_x"], fit["pad_y"]) - 0.5
        assert (columns.mean(), rows.mean()) == pytest.approx(expected, abs=0.3)
        left, right = fit["pad_x"], fit["pad_x"] + fit["scaled_width"]
        assert picture[:, : left - 2].max() < 8 and picture[:, right + 2 :].max() < 8
        # The cubic kernel darkens the gray (90) next to the white square.
        assert picture[4:-4, left + 2 : right - 2].min() > 60


class TestEncodeClip:
    """cam1 has the size of the clip and is copied, while cam0 gets borders."""

    @pytest.fixture
    def plan(self, synced_project: HumanAnnotationProject, tmp_path: Path) -> ClipExportPlan:
        return plan_clip_export(
            synced_project,
            [probe_video_info(source.path) for source in synced_project.sources],
            synced_project.clips[0],
            export_settings(tmp_path, width=96, height=64),
        )

    def test_progress_counts_the_frames_of_all_cameras_together(
        self, plan: ClipExportPlan, tmp_path: Path
    ) -> None:
        progress: list[tuple[int, int]] = []
        reasons: list[str] = []
        encode_clip(
            plan,
            tmp_path / "staged",
            crf=17,
            on_progress=lambda *frames: progress.append(frames),
            on_cpu=reasons.append,
        )
        assert progress == [(written, 120) for written in range(1, 121)]
        (reason,) = reasons
        assert "GPU を使わない設定" in reason

    def test_a_server_of_an_older_version_can_follow_the_worker(
        self, plan: ClipExportPlan, tmp_path: Path
    ) -> None:
        """A running server starts the worker of the checkout as it is by now.

        It passes these four arguments, ends with the first "done" or "error", reads three
        values from a "progress" and skips every other name.
        """

        def messages(staging: Path) -> list[tuple]:
            received = []
            receiver, sender = Pipe(duplex=False)
            _encode_worker(plan, staging, 17, sender)
            with receiver:
                while receiver.poll():
                    try:
                        received.append(receiver.recv())
                    except EOFError:
                        break
            return received

        finished = messages(tmp_path / "staged")
        assert finished[-2:] == [("frames", 120, 120), ("done",)]
        assert {name for name, *_ in finished} == {"cpu", "frames", "done"}
        plan.cameras[1].source_path.unlink()
        name, text = messages(tmp_path / "again")[-1]
        assert name == "error" and "cam1.mp4" in text

    def test_the_cpu_starts_over_after_the_gpu_failed(
        self, plan: ClipExportPlan, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        encoders: list[X264 | Nvenc] = []

        def copy(source, indices, output, *, encoder, on_frame, **options) -> None:
            encoders.append(encoder)
            if isinstance(encoder, Nvenc):
                output.write_bytes(b"half of a video")
                on_frame()
                raise av.ExternalError(1, "no memory left")
            copy_frames(
                source, indices, output, encoder=encoder, on_frame=on_frame, **options
            )

        monkeypatch.setattr(export, "copy_frames", copy)
        monkeypatch.setattr(
            export, "reserve_gpu_video", lambda videos, **_: nullcontext(1)
        )
        progress: list[tuple[int, int]] = []
        reasons: list[str] = []
        encode_clip(
            plan,
            tmp_path / "staged",
            crf=17,
            on_progress=lambda *frames: progress.append(frames),
            on_cpu=reasons.append,
        )
        # One camera at a time on the GPU, and all of them on the CPU.
        assert encoders[0] == Nvenc(17 + export.CQ_ABOVE_CRF)
        assert [type(encoder) for encoder in encoders[-2:]] == [X264, X264]
        (reason,) = reasons
        assert "GPU での処理に失敗" in reason and "no memory left" in reason
        assert progress[-120:] == [(written, 120) for written in range(1, 121)]
        frames = read_video_rgb(tmp_path / "staged/media/cam1.mp4")
        assert [decode_local_index(frames[k]) for k in (0, 59)] == [45, 104]

    def test_a_chosen_gpu_is_not_replaced_by_the_cpu(
        self, plan: ClipExportPlan, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(GpuVideoUnavailable, match="GPU を使わない設定"):
            encode_clip(plan, tmp_path / "staged", crf=17, encoder="gpu", on_cpu=pytest.fail)

        def copy(*args, encoder, **options) -> None:
            assert isinstance(encoder, Nvenc)
            raise av.ExternalError(1, "no memory left")

        monkeypatch.setattr(export, "copy_frames", copy)
        monkeypatch.setattr(
            export, "reserve_gpu_video", lambda videos, **_: nullcontext(1)
        )
        with pytest.raises(av.FFmpegError, match="no memory left"):
            encode_clip(plan, tmp_path / "staged", crf=17, encoder="gpu", on_cpu=pytest.fail)
        assert not (tmp_path / "staged/clip.json").exists()

    def test_a_chosen_cpu_leaves_the_gpu_alone(
        self, plan: ClipExportPlan, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            export, "reserve_gpu_video", lambda *_, **__: pytest.fail("the GPU was asked")
        )
        encode_clip(plan, tmp_path / "staged", crf=17, encoder="cpu")
        assert (tmp_path / "staged/clip.json").is_file()

    @pytest.mark.parametrize("at_once", [1, 2])
    def test_an_interruption_ends_all_cameras_at_their_next_frame(
        self, plan: ClipExportPlan, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, at_once: int
    ) -> None:
        """A camera that still waits for its turn does not start any more."""
        main = threading.main_thread().ident
        assert main is not None and threading.get_ident() == main
        started: list[str] = []
        finished: list[str] = []

        def waits_for_a_camera() -> bool:
            calls = traceback.walk_stack(sys._current_frames()[main])
            return any(frame.f_code is Future.result.__code__ for frame, _ in calls)

        def write(camera, plan, video_path, crf, encoder, on_frame) -> None:
            started.append(camera.camera_id)
            deadline = monotonic() + 10
            if started.index(camera.camera_id) == at_once - 1:
                while not waits_for_a_camera() and monotonic() < deadline:
                    sleep(0.001)
                signal.pthread_kill(main, signal.SIGINT)
            while monotonic() < deadline:
                on_frame()
            finished.append(camera.camera_id)

        monkeypatch.setattr(export, "_write_camera_video", write)
        monkeypatch.setattr(
            export, "reserve_gpu_video", lambda videos, **_: nullcontext(at_once)
        )
        with pytest.raises(KeyboardInterrupt):
            encode_clip(plan, tmp_path / "staged", crf=17, encoder="gpu")
        assert (len(started), finished) == (at_once, [])
        assert not (tmp_path / "staged/clip.json").exists()

    def test_a_missing_frame_ends_the_clip_for_every_camera(
        self, plan: ClipExportPlan, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """It is an error of the recording, so another encoder would not help either."""
        both = threading.Barrier(2)

        def copy(source, *args, on_frame, **options) -> None:
            if source.stem == "cam1":
                both.wait(timeout=30)
                raise VideoReadError("Frame 45 is missing")
            on_frame()
            both.wait(timeout=30)
            deadline = monotonic() + 30
            while monotonic() < deadline:
                on_frame()
            pytest.fail("the other camera went on")

        monkeypatch.setattr(export, "copy_frames", copy)
        with pytest.raises(VideoReadError, match="Frame 45 is missing"):
            encode_clip(plan, tmp_path / "staged", crf=17)
        assert not (tmp_path / "staged/clip.json").exists()
