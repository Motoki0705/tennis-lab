from __future__ import annotations

import json
from pathlib import Path

import av
import pytest
from omegaconf import DictConfig
from PIL import Image

from src.tasks.court_detection.visualization.presentation.configuration import (
    build_request,
)
from src.tasks.court_detection.visualization.presentation.learning_stages import (
    render_learning_stages,
)
from tests.support.tasks.court_learning import BUNDLE
from tests.support.tasks.court_learning import config as config


def test_small_export_preserves_measurements_provenance_and_stills(
    config: DictConfig, tmp_path: Path
) -> None:
    config.paths.output_root = str(tmp_path)
    config.run.output_dir = "story"
    config.width, config.height, config.gif_width = 320, 180, 160
    config.fps, config.gif_fps = 10, 10
    for name in config.seconds:
        config.seconds[name] = 0.1
    request = build_request(config)
    output = render_learning_stages(request)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["frame_count"] == 5
    assert manifest["checkpoint"]["step"] == 29844
    assert manifest["provenance"]["run_id"] == BUNDLE.name
    assert "schematic" in manifest["provenance"]
    assert "val_semline" in manifest["scalars"]
    assert len(manifest["inputs"]["sha256"]) >= 7
    assert len(manifest["git_commit"]) == 40
    for name in ("intro", "train", "select", "handoff"):
        with Image.open(output / f"stills/{name}.png") as image:
            assert image.size == (320, 180)
    with av.open(str(output / "learning_stages.mp4")) as video:
        assert len(list(video.decode(video=0))) == 5
    with Image.open(output / "learning_stages.gif") as gif:
        assert gif.size == (160, 90)
    with pytest.raises(FileExistsError):
        render_learning_stages(request)
