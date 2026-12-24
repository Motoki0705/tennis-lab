from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import av
import pytest
from omegaconf import OmegaConf
from PIL import Image
from PIL.GifImagePlugin import GifImageFile

from src.tasks.ball_detection.configuration import validate_visualization
from src.tasks.ball_detection.visualization import orchestrator
from src.tasks.ball_detection.visualization.orchestrator import (
    build_runtime_config,
)
from tests.support.tasks.ball_detection.orchestrator import _visualization_config
from tests.support.tasks.ball_detection.web import frame, write_web_clip
from tests.unit.tasks.ball_detection.visualization.conftest import (
    make_tiny_checkpoint as make_tiny_checkpoint,
)


@pytest.mark.parametrize("layout", ["grid_2x2", "overlay"])
def test_real_cpu_prediction_saves_gif(
    tmp_path: Path,
    make_tiny_checkpoint: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
    layout: str,
) -> None:
    """Exercise real inference and exports, including unchanged GIF-only grids."""
    clip_id = "chat_annotation/game1__Clip1"
    write_web_clip(
        tmp_path / "data/ball_detection/web", clip_id,
        [frame(index) for index in range(5)], size=(640, 360),
    )
    make_tiny_checkpoint(tmp_path / "ckpt/ball_detection/tiny.ckpt")
    config = _visualization_config(tmp_path, device="cpu")
    config.visualization.dataset_dir = "ball_detection/web"
    config.visualization.clip_id = clip_id
    config.data.image_size = [64, 128]
    config.data.augmentation.normalize_imagenet.enabled = False
    config.model.num_frames = 2
    config.visualization.checkpoint = {"role": "checkpoint", "path": "ball_detection/tiny.ckpt"}
    config.visualization.layout = layout
    config.visualization.overlay.output_width = 320
    config.visualization.save = "ball_detection/presentation/ball_2d/test/ball_2d.gif"
    config.visualization.max_frames = 3
    config.visualization.start_frame = 2
    if layout == "overlay":
        def unexpected_mdd(**_kwargs: object) -> None:
            pytest.fail("overlay must not build the unused MDD panel")
        monkeypatch.setattr(orchestrator, "build_mdd_frames", unexpected_mdd)
    validate_visualization(config)
    runtime = build_runtime_config(config)

    assert orchestrator.run_visualization(runtime) == 0

    with Image.open(runtime.save) as gif:
        assert isinstance(gif, GifImageFile)
        assert gif.n_frames == 3
        assert gif.size == ((320, 180) if layout == "overlay" else (268, 232))
        durations = []
        for index in range(gif.n_frames):
            gif.seek(index)
            durations.append(gif.info["duration"])
        assert durations == [80, 90, 80]  # Main's shared cumulative GIF timing.
    manifest_path = runtime.save.parent / "manifest.json"
    if layout == "overlay":
        with av.open(str(runtime.save.with_suffix(".mp4"))) as container:
            stream = container.streams.video[0]
            assert stream.codec_context.name == "h264"
            assert float(stream.average_rate) == 12
            assert len(list(container.decode(stream))) == 3
            assert (stream.width, stream.height) == (320, 180)
        manifest = json.loads(manifest_path.read_text())
        assert manifest["clip_id"] == clip_id
        assert manifest["frame_names"] == [f"{clip_id}:{index}" for index in range(2, 5)]
        assert manifest["frame_range"] == {"start": 2, "stop": 5}
        assert manifest["config"] == OmegaConf.to_container(config, resolve=True)
        assert manifest["elements"] == {"video": "measured", "predictions": "measured"}
        assert len(manifest["git_commit"]) == 40
        assert manifest["overlay_style"] == "ring"
        assert manifest["outputs"]["gif"]["path"] == str(runtime.save)
        assert manifest["outputs"]["mp4"]["path"] == str(runtime.save.with_suffix(".mp4"))
        for entry in [*manifest["inputs"], manifest["checkpoint"], *manifest["outputs"].values()]:
            assert entry["sha256"] == hashlib.sha256(Path(entry["path"]).read_bytes()).hexdigest()
    else:
        assert not list(runtime.save.parent.glob("*.mp4"))
        assert not manifest_path.exists()


def test_both_overlay_styles_share_full_inference_before_stride(
    tmp_path: Path, make_tiny_checkpoint: Callable[..., Path],
) -> None:
    clip_id = "chat_annotation/video__camera2"
    write_web_clip(
        tmp_path / "data/ball_detection/web", clip_id,
        [frame(index) for index in range(6)], size=(128, 72),
    )
    make_tiny_checkpoint(tmp_path / "ckpt/ball_detection/tiny.ckpt")
    config = _visualization_config(tmp_path, device="cpu")
    config.visualization.dataset_dir = "ball_detection/web"
    config.visualization.clip_id = clip_id
    config.data.image_size = [64, 128]
    config.data.augmentation.normalize_imagenet.enabled = False
    config.model.num_frames = 2
    config.visualization.checkpoint = {"role": "checkpoint", "path": "ball_detection/tiny.ckpt"}
    config.visualization.clip_id = clip_id
    config.visualization.layout = "overlay"
    config.visualization.overlay.output_width = 320
    config.visualization.overlay.frame_stride = 2
    config.visualization.overlay.styles = ["ring", "trail"]
    config.visualization.fps = None
    config.visualization.save = "ball_detection/presentation/ball_2d/test/ball_2d.gif"
    validate_visualization(config)
    runtime = build_runtime_config(config)
    with patch.object(orchestrator, "predict_clip", wraps=orchestrator.predict_clip) as predict:
        assert orchestrator.run_visualization(runtime) == 0
        predict.assert_called_once()
        assert predict.call_args.kwargs["clip"].model_images.shape[0] == 6
    for style in ("ring", "trail"):
        path = runtime.save.parent / style / runtime.save.name
        with Image.open(path) as gif:
            assert isinstance(gif, GifImageFile)
            assert gif.n_frames == 3
            assert gif.size == (320, 180)
            duration = 0
            for index in range(gif.n_frames):
                gif.seek(index)
                duration += gif.info["duration"]
            assert duration == 200  # 6 source frames / 30fps, not 3 / 30fps.
        manifest = json.loads((path.parent / "manifest.json").read_text())
        assert manifest["overlay_style"] == style
        assert manifest["frame_range"] == {"start": 0, "stop": 6}
        assert manifest["rendered_frame_names"] == [f"{clip_id}:{i}" for i in (0, 2, 4)]
        assert manifest["playback"] == {
            "source_fps": 30, "frame_stride": 2, "gif_fps": 15,
            "inference_frames": 6, "rendered_frames": 3,
        }
        with av.open(str(path.with_suffix(".mp4"))) as container:
            stream = container.streams.video[0]
            assert float(stream.average_rate) == manifest["playback"]["gif_fps"]
            assert stream.codec_context.name == "h264"
            video_frames = list(container.decode(stream))
            assert len(video_frames) == manifest["playback"]["rendered_frames"]
            assert len(video_frames) / float(stream.average_rate) == pytest.approx(duration / 1000)
        assert set(manifest["outputs"]) == {"gif", "mp4"}
        for entry in manifest["outputs"].values():
            assert entry["sha256"] == hashlib.sha256(Path(entry["path"]).read_bytes()).hexdigest()
