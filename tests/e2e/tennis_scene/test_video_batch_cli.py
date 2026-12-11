"""Real Hydra entry and exit status with small deterministic component outputs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.utils.paths import PROJECT_ROOT
from tests.support.tennis_scene.video_dataset import add_clip

_HARNESS = """
import os
import runpy
import sys
import types
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import pytest

package = types.ModuleType('tests')
package.__path__ = [str(Path.cwd() / 'tests')]
sys.modules['tests'] = package
from src.tennis_scene.pipeline.orchestration.orchestrator import TennisSceneOrchestrator
from tests.unit.tennis_scene.pipeline.test_auto_pipeline import setup_pipeline, runtime, project_fixture_player_boxes

monkeypatch = pytest.MonkeyPatch()
pipeline, _, _ = setup_pipeline(Path(os.environ['VIDEO_BATCH_TEST_ROOT']), monkeypatch)
include_ball = os.environ['VIDEO_BATCH_TEST_FAIL'] == '1'
enabled = 'true' if include_ball else 'false'
pipeline.config = runtime(Path(os.environ['VIDEO_BATCH_TEST_ROOT']), overrides=(
    'court_side.evidence=player', f'ball_detection.enabled={enabled}', f'ball_reconstruction.enabled={enabled}'))
if not include_ball:
    pipeline.components = {name: stage for name, stage in pipeline.components.items() if not name.startswith('ball_detection/')}
project_fixture_player_boxes(pipeline.components)
pipeline.publication_identity = lambda: {'fixture': 'cli'}
def configured_pipeline(runtime):
    assert runtime.people.selection == ('rfdetr-l', 'rtmpose-x')
    assert runtime.people.detector_runtime.precision == 'fp16'
    assert runtime.people.pose_runtime.precision == 'fp16'
    assert runtime.court_side_evidence == 'player'
    assert runtime.event_detection.method == 'rule'
    assert runtime.enabled['ball_detection'] == runtime.enabled['ball_reconstruction'] == include_ball
    pipeline.config = replace(pipeline.config, court_side=runtime.court_side)
    return pipeline
with patch.object(TennisSceneOrchestrator, 'from_runtime_config', side_effect=configured_pipeline):
    runpy.run_module('src.tennis_scene.scripts.run_video_batch', run_name='__main__')
"""


@pytest.mark.parametrize("failed", [False, True])
def test_cli_runs_one_video_and_exits_nonzero_for_unresolved_failure(tmp_path: Path, failed: bool) -> None:
    dataset = tmp_path / "match_001"
    frames = 24
    clip = add_clip(dataset, "match_001/clip_000", frames=frames)
    enabled = "true" if failed else "false"
    # The production court-side component must reject the clip in a spawned process.
    min_frames = frames + 1 if failed else 8
    result = subprocess.run([sys.executable, "-c", _HARNESS,
        f"paths.data_root={tmp_path}", f"paths.output_root={tmp_path / 'outputs'}",
        "match_directory=match_001", "progress_directory=progress",
        f'pipeline_overrides=["device=cuda","people_models.runtime.rfdetr_l.precision=fp16","people_models.runtime.rtmpose_x.precision=fp16","court_side.evidence=player","court_side.player.min_frames={min_frames}","ball_detection.enabled={enabled}","ball_reconstruction.enabled={enabled}","event_detection.method=rule"]'],
        cwd=PROJECT_ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "VIDEO_BATCH_TEST_ROOT": str(tmp_path),
                              "VIDEO_BATCH_TEST_FAIL": str(int(failed)), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                              "OPENBLAS_NUM_THREADS": "1"},
        text=True, capture_output=True, check=False, timeout=30)
    assert result.returncode == int(failed), result.stderr
    assert (clip / "scene/annotation.json").is_file() == (not failed)
    receipt = json.loads(next((tmp_path / "outputs/progress").rglob("progress.json")).read_text())
    assert receipt["status"] == ("failed" if failed else "complete")
    assert len(receipt["targets"]) == 1
    nodes = receipt["nodes"]["match_001/clip_000"]
    assert any(name.startswith("ball_") for name in nodes) == failed
    if failed:
        assert nodes["court_side"]["status"] == "failed"
        assert receipt["clips"]["match_001/clip_000"]["reason"] == "court_side_insufficient_frames"
