from __future__ import annotations

import json
from fractions import Fraction

import numpy as np
import pytest
from PIL import Image

from src.tasks.ball_detection.visualization.presentation.annotation_correction import (
    comparison_layout,
    run_visualization,
)
from src.tasks.ball_detection.visualization.presentation.annotation_correction_config import (
    build_runtime_config,
)
from src.tasks.ball_detection.visualization.presentation.annotation_correction_frames import (
    open_frame_input,
)
from src.tasks.base.annotation.media import probe_video
from src.utils.checksum import dual_sha256 as sha256_file
from tests.support.tasks.ball_detection.correction import (
    Inputs,
    _comparison,
    _config,
)
from tests.support.tasks.ball_detection.correction import inputs as inputs


def test_synthetic_render_exports_native_fps_panels_gif_and_manifest(
    inputs: Inputs,
) -> None:
    config = build_runtime_config(
        _config(
            inputs,
            mode="render",
            overrides=[
                "clip_id=video__testclip",
                "frames.range=0:8",
                "resolution.width=320",
                "resolution.height=180",
                "gif.width=160",
                "gif.fps=5",
                "playback.hold_on_change_frames=2",
            ],
        )
    )
    assert run_visualization(config) == 0
    output = config.run_dir / "presentation"
    timeline = probe_video(output / "annotation_correction.mp4")
    assert (timeline.width, timeline.height, timeline.rate, len(timeline.pts)) == (
        320,
        180,
        Fraction(10),
        16,
    )
    with Image.open(output / "annotation_correction.gif") as gif:
        assert gif.size == (160, 90)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["playback"]["duplicated_frames"] == 8
    assert manifest["playback"]["output_to_source_frame"] == [
        0,
        1,
        1,
        1,
        2,
        2,
        2,
        3,
        3,
        3,
        4,
        4,
        4,
        5,
        6,
        7,
    ]
    assert manifest["inputs"]["checkpoint_sha256"] == "b" * 64
    assert manifest["provenance"]["right_codex_annotations"] == "measured"
    assert manifest["provenance"]["arrows_and_borders"] == "schematic"
    assert manifest["config"]["dataset_dir"] == "web"
    assert len(manifest["git_commit"]) == 40
    assert (output / "stills/moved.png").is_file()
    with pytest.raises(FileExistsError):
        run_visualization(config)


def test_input_paths_are_required_and_rank_output_is_immutable(inputs: Inputs) -> None:
    config = _config(inputs)
    del config.dataset_dir
    with pytest.raises(ValueError):
        build_runtime_config(config)
    runtime = build_runtime_config(_config(inputs))
    assert run_visualization(runtime) == 0
    output = runtime.run_dir / "presentation"
    ranking = json.loads((output / "ranking.json").read_text())
    assert ranking["clips"][0]["clip_id"] == "video__testclip"
    with pytest.raises(FileExistsError):
        run_visualization(runtime)


def test_dataset_rgb_without_original_video_and_original_coordinate_geometry(
    inputs: Inputs,
) -> None:
    inputs.video.unlink()
    clip = _comparison(inputs)
    frames = open_frame_input(clip, source="dataset", video=None)
    assert list(frames.decode(2, 3))[0].shape == (45, 80, 3)
    assert frames.metadata["coordinate_scale"] == [0.5, 0.5]
    config = build_runtime_config(
        _config(
            inputs,
            mode="render",
            overrides=[
                "clip_id=video__testclip",
                "frames.range=0:8",
                "resolution.width=320",
                "resolution.height=180",
                "gif.width=160",
                "gif.fps=5",
            ],
        )
    )
    assert run_visualization(config) == 0
    output = config.run_dir / "presentation"
    with Image.open(output / "stills/moved.png") as image:
        pixels = np.array(image)
    layout = comparison_layout(320, 180)
    x, y, w, h = layout.right
    # Source center (90,60) maps using 160x90, not the saved 80x45.
    center = (x + round(90 * w / 160), y + round(60 * h / 90))
    np.testing.assert_array_equal(pixels[center[1], center[0]], [138, 201, 38])
    manifest = json.loads((output / "manifest.json").read_text())
    info = manifest["frame_input"]
    assert info["source"] == "dataset"
    assert info["dataset_digest"] == clip.dataset.digest
    assert info["image_payload"]["sha256"] == sha256_file(
        inputs.root / clip.metadata.shard
    )
    assert info["index"]["sha256"] == sha256_file(
        inputs.root / clip.metadata.image_index
    )
    assert info["saved_resolution"] == [80, 45]
    assert info["source_resolution"] == [160, 90]
