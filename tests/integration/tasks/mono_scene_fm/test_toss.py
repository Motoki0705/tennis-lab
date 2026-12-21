"""Two-pass batch IO and review on synthetic frames, no model or media access."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from src.tasks.mono_scene_fm.configuration.generation import TossSettings
from src.tasks.mono_scene_fm.generate_dataset.contacts import Releases
from src.tasks.mono_scene_fm.generate_dataset.tasks import TaskList
from src.tasks.mono_scene_fm.toss import pipeline
from src.tasks.mono_scene_fm.toss.images import render


def test_retry_usage_and_partial_review(tmp_path: Path) -> None:
    cfg = TossSettings()
    inputs, scene, match = MagicMock(), MagicMock(), MagicMock()
    inputs.load.return_value = {"pts": [0]}
    scene.clip.count = 80
    scene.clip.camera.return_value.project.return_value = (
        np.zeros((80, 2)),
        np.ones(80, bool),
    )
    scene.arrays = dict(
        player_track_ids=np.array([5]),
        ball_vis=np.ones((4, 80), bool),
        ball_uv=np.full((4, 80, 2), 0.5),
        ball_3d=np.zeros((80, 3)),
        human_kp_vis=np.ones((1, 4, 80, 17)),
        human_kp_2d=np.full((1, 4, 80, 17, 2), 0.5),
    )
    scene.events = [
        MagicMock(
            kind="shot",
            subtype="serve_overhead",
            in_point=True,
            source_event_id=f"e{i}",
            frame=f,
        )
        for i, f in enumerate((20, 40, 60), 1)
    ]
    frame = MagicMock()
    frame.to_ndarray.return_value = np.zeros((1080, 1920, 3), np.uint8)

    def frames(path: Path, pts: int, start: int, end: int) -> list[tuple[int, Any]]:
        return [(f, frame) for f in range(start, end + 1)]

    def response(args: list[str], **kwargs: Any) -> None:
        folder = kwargs["cwd"]
        first = folder.name == "batch_01"
        assert set(p.name for p in folder.iterdir()) == (
            {"T001.jpg"} if first else set()
        ) | {"T002.jpg", "T003.jpg", "prompt.txt"}
        assert kwargs["input"] == (folder / "prompt.txt").read_text()
        output = Path(args[args.index("--output-last-message") + 1])
        output.write_text(
            "T001,10,2\nT002,30,0,blur\nT003,out,0,hidden\n"
            if first
            else "T002,32,1\nT003,out,0,hidden\n"
        )
        json.dump(
            dict(
                type="turn.completed",
                usage=dict(input_tokens=100, cached_input_tokens=50, output_tokens=5),
            ),
            kwargs["stdout"],
        )

    folder = tmp_path / "batch_01"
    folder.mkdir()
    (tmp_path / "agents.conf").write_text("CODEX_ALLOWED_PAIRS=gpt-6.2-sol:medium")
    with (
        patch("src.tasks.mono_scene_fm.toss.images.source_frames", side_effect=frames),
        patch.object(pipeline, "read_scene", return_value=scene),
        patch("shutil.which", return_value=str(tmp_path / "lead")),
        patch("subprocess.run", side_effect=response) as calls,
    ):
        tasks = []
        for i, f in enumerate((20, 40, 60), 1):
            task: dict[str, Any] = dict(
                task_id=f"T{i:03}",
                clip="example",
                camera="cam1",
                server_track_id=5,
                wrist=9,
                run=i,
                serve_id=f"e{i}",
                serve_frame=f,
                start_frame=0,
                previous_end=f - 20,
                estimate=f - 10,
                estimate_reason="crossing",
                batch=folder.name,
            )
            task["image"] = render(
                folder / f"T{i:03}.jpg", scene, inputs, task, [f - 10], cfg
            )
            tasks.append(task)
        pipeline._run(tmp_path, tasks, cfg)
        results = pipeline._results(tmp_path, tasks)
        pipeline._retry(tmp_path, tasks, match, inputs, cfg)
        source = TaskList({"schema_version": 1}, "synthetic", None)
        summary = pipeline._finish(tmp_path, tasks, results, match, inputs, cfg, source)
        with pytest.raises(FileExistsError):
            pipeline._run(tmp_path, tasks, cfg)
        assert calls.call_count == 2
    assert summary["total_tokens"] == 210 and summary["tokens_per_ai_task"] == 70
    assert summary["retries"] == 2 and summary["unresolved"] == ["T003"]
    review = tmp_path / "review"
    assert not (review / "toss_releases.json").exists()
    doc = Releases.model_validate_json(
        (review / "toss_releases.partial.json").read_bytes()
    )
    assert [item.ai_proposal for item in doc.items] == [10, 32]
    rows = json.loads((review / "review.json").read_text())["items"]
    assert rows[1]["image"]["frames"] == list(range(26, 39))
    assert rows[2]["proposal"] == "out"
    marked = cv2.imread(str(review / "T002.jpg"))
    assert marked is not None and marked[2, 6 * 240 + 100, 2] > 200
    assert marked[2, 5 * 240 + 100, 2] < 20
