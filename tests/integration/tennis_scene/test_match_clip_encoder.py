"""The match build hides the GPU from itself, and only its encoder process sees one."""

import os
from pathlib import Path

import numpy as np
import pytest

from src.tennis_scene.human_annotation.export import (
    ClipExportPlan,
    ExportSettings,
    plan_clip_export,
)
from src.tennis_scene.human_annotation.project import (
    Clip,
    ClipSource,
    HumanAnnotationProject,
)
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_pipeline.clip_encoder import clip_encoder
from src.utils.video import probe_video_info, save_video_rgb
from src.utils.video.gpu import GpuVideoUnavailable

FRAMES = 12


@pytest.fixture
def plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ClipExportPlan:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    layout = MatchLayout(tmp_path / "match_001")
    layout.raw_dir.mkdir(parents=True)
    sources = [ClipSource(layout.raw_video(name), name, 0.0) for name in ("cam0", "cam1")]
    for source in sources:  # the GPU encodes nothing smaller than 145x49
        save_video_rgb(np.zeros((FRAMES, 96, 160, 3), np.uint8), source.path, fps=30.0)
    clip = Clip(name="clip_000", start_sec=0.0, end_sec=FRAMES / 30)
    project = HumanAnnotationProject(match_id=layout.match_id, sources=sources, clips=[clip])
    infos = [probe_video_info(source.path) for source in sources]
    settings = ExportSettings(layout.root, None, None, None, 17, False)
    return plan_clip_export(project, infos, clip, settings)


def encoded_on_the_cpu(directory: Path) -> dict[str, bool]:
    """x264 signs its files."""
    return {path.name: b"x264 - core" in path.read_bytes() for path in directory.glob("media/*")}


@pytest.mark.parametrize(("devices", "asked"), [(None, "0"), ("1,0", "1")])
def test_the_encoder_looks_at_the_gpu_that_the_caller_gave_the_build(
    plan: ClipExportPlan,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    devices: str | None,
    asked: str,
) -> None:
    """A computer whose GPU does not answer. The build stops and encodes nothing."""
    tool, questions = tmp_path / "bin/nvidia-smi", tmp_path / "questions"
    tool.parent.mkdir()
    tool.write_text(f'#!/bin/sh\necho "$@" >> {questions}\nexit 9\n')
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tool.parent}:{os.environ['PATH']}")
    with clip_encoder("gpu", devices) as encode:
        with pytest.raises(GpuVideoUnavailable, match="--export-encoder cpu"):
            encode(plan, tmp_path / "staged", crf=17)
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    (question,) = questions.read_text().splitlines()
    assert question.endswith(f"--id={asked}")
    assert not (tmp_path / "staged").exists()


def test_the_cpu_encodes_in_a_build_that_asks_for_it(plan: ClipExportPlan, tmp_path: Path) -> None:
    with clip_encoder("cpu", "0") as encode:
        encode(plan, tmp_path / "staged", crf=17)
    assert encoded_on_the_cpu(tmp_path / "staged") == {"cam0.mp4": True, "cam1.mp4": True}


@pytest.mark.cuda
def test_the_gpu_encodes_every_clip_of_a_build(plan: ClipExportPlan, tmp_path: Path) -> None:
    with clip_encoder("gpu", None) as encode:
        for name in ("first", "second"):
            encode(plan, tmp_path / name, crf=17)
            assert encoded_on_the_cpu(tmp_path / name) == {"cam0.mp4": False, "cam1.mp4": False}
            assert (tmp_path / name / "clip.json").is_file()
