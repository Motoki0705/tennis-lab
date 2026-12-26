"""Two-pass batch IO and review on synthetic frames, no model or media access."""

import json
from hashlib import sha256
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from src.tasks.mono_scene_fm.configuration.generation import (
    Generation,
    Request,
    TossSettings,
)
from src.tasks.mono_scene_fm.generate_dataset import generator
from src.tasks.mono_scene_fm.generate_dataset.contacts import (
    OVERRIDES,
    Releases,
    read_overrides,
)
from src.tasks.mono_scene_fm.generate_dataset.tasks import TASKS, TaskList
from src.tasks.mono_scene_fm.toss import pipeline, review
from src.tasks.mono_scene_fm.toss.images import render
from src.utils.io import save_json


def test_retry_usage_and_partial_review(tmp_path: Path) -> None:
    cfg = TossSettings()
    inputs, scene, match = MagicMock(), MagicMock(), MagicMock()
    inputs.load.return_value = {"pts": [0]}
    scene.clip.count = 80
    scene.clip.name = "example"
    scene.clip.split = "train"
    scene.hashes = {}
    match.selected = {"example": "train"}
    inputs.sha256 = "synthetic"
    inputs.rows = {("example", "cam0"): {}}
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

    dataset = tmp_path / "mono_scene_fm" / "test"
    dataset.mkdir(parents=True)
    inputs.root = dataset / "inputs"
    (dataset / OVERRIDES).write_text(
        json.dumps(dict(schema_version=1, version="v1", created_by="test", items=[]))
    )
    _, identity = read_overrides(dataset, match.selected)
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
                previous_end=f - 20 if i > 1 else None,
                end_frame=f,
                estimate=f - 10,
                estimate_reason="crossing",
                batch=folder.name,
            )
            task["image"] = render(
                folder / f"T{i:03}.jpg", scene, inputs, task, [f - 10], cfg
            )
            tasks.append(task)
        fields = ("clip", "serve_id", "serve_frame", "previous_end", "end_frame", "run")
        save_json(
            dict(
                schema_version=2,
                version=dataset.name,
                inputs_sha256=inputs.sha256,
                tasks=[{k: t[k] for k in fields} for t in tasks],
                tasks_count=3,
                source_sha256={},
                **identity,
            ),
            dataset / TASKS,
        )
        source = TaskList.read(match, dataset, inputs)
        save_json(
            dict(
                schema_version=1,
                version=tmp_path.name,
                tasks_sha256=source.sha256,
                counts=dict(tasks=3),
                tasks=tasks,
            ),
            tmp_path / "manifest.json",
        )
        pipeline._run(tmp_path, tasks, cfg)
        results = pipeline._results(tmp_path, tasks)
        pipeline._retry(tmp_path, tasks, match, inputs, cfg)
        summary = pipeline._finish(tmp_path, tasks, results, match, inputs, cfg, source)
        with pytest.raises(FileExistsError):
            pipeline._run(tmp_path, tasks, cfg)
        assert calls.call_count == 2
    assert summary["total_tokens"] == 210 and summary["tokens_per_ai_task"] == 70
    assert summary["retries"] == 2 and summary["unresolved"] == ["T003"]
    folder = tmp_path / "review"
    assert not (folder / "toss_releases.json").exists()
    doc = Releases.model_validate_json(
        (folder / "toss_releases.partial.json").read_bytes()
    )
    assert doc.schema_version == 2
    assert [item.ai_proposal for item in doc.items] == [10, 32]
    rows = json.loads((folder / "review.json").read_text())["items"]
    assert rows[1]["image"]["frames"] == list(range(26, 39))
    assert rows[2]["proposal"] == "out"
    marked = cv2.imread(str(folder / "T002.jpg"))
    assert marked is not None and marked[2, 6 * 240 + 100, 2] > 200
    assert marked[2, 5 * 240 + 100, 2] < 20

    _check_review_and_teacher(tmp_path, dataset, inputs, scene, match, source, doc)


def _check_review_and_teacher(
    tmp_path: Path,
    dataset: Path,
    inputs: MagicMock,
    scene: MagicMock,
    match: MagicMock,
    source: TaskList,
    doc: Releases,
) -> None:
    decisions = [
        dict(
            task_id=f"T{i:03}",
            clip="example",
            serve_id=f"e{i}",
            serve_frame=i * 20,
            decision=kind,
            frame=frame_no,
            ai_proposal=proposal,
            ai_conf=conf,
            reviewed_at="2026-12-21T03:04:05Z",
        )
        for i, (kind, frame_no, proposal, conf) in enumerate(
            [("accept", 10, 10, 2), ("frame", 33, 32, 1), ("frame", 57, "out", 0)], 1
        )
    ]
    raw = json.dumps(
        dict(
            schema_version=1,
            version="test",
            review_run=tmp_path.name,
            reviewer="tester",
            source="synthetic",
            decisions_meaning={},
            items=decisions[::-1],
        )
    ).encode()
    (dataset / review.DECISIONS).write_bytes(raw)
    release = dataset / "toss_releases.json"
    inputs.load.return_value = dict(
        frame=np.arange(80), k=np.arange(80), half_turn=False
    )

    def run(stage: str) -> dict[str, Any]:
        generation = Generation.model_validate(
            dict(
                stage=stage,
                dataset="mono_scene_fm/test",
                run_id=tmp_path.name,
                release_file=release.name,
                allow_unreviewed_release=False,
            )
        )
        return generator.generate(
            Request(generation, tmp_path, dataset, tmp_path, tmp_path)
        )

    with (
        patch.object(generator.Match, "open", return_value=match),
        patch.object(generator, "Inputs", return_value=inputs),
        patch.object(generator, "read_scene", return_value=scene),
        patch.object(review, "read_scene", return_value=scene),
        patch(
            "src.tasks.mono_scene_fm.generate_dataset.teacher.player_arrays",
            return_value=dict(player_smpl_valid=np.ones((80, 4), bool)),
        ),
    ):
        partial = tmp_path / "review" / review.PARTIAL
        original = partial.read_bytes()
        changed = json.loads(original)
        changed["items"][0].update(ai_proposal=11, release_frame=11)
        save_json(changed, partial)
        with pytest.raises(ValueError, match="disagree with review"):
            run("toss_review")
        assert not release.exists()
        partial.write_bytes(original)
        invalid = json.loads(raw)
        invalid["items"][0].update(decision="before_clip", frame=None)
        save_json(invalid, dataset / review.DECISIONS)
        with pytest.raises(ValueError, match="before_clip"):
            run("toss_review")
        assert not release.exists()
        (dataset / review.DECISIONS).write_bytes(raw)
        assert run("toss_review")["runs"] == 3
        reviewed = Releases.model_validate_json(release.read_bytes())
        assert [r.provenance for r in reviewed.items] == [
            "human_reviewed",
            "human_corrected",
            "human_annotated",
        ]
        assert [r.confidence for r in reviewed.items] == [1, 0.5, 0]
        corrected = reviewed.items[1]
        assert (
            corrected.reviewer == "tester"
            and corrected.timestamp.isoformat() == "2026-12-21T03:04:05+00:00"
        )
        evidence = json.loads(corrected.evidence)
        assert evidence["a2_evidence"] == doc.items[1].evidence
        assert evidence["decision"] == "frame"
        assert evidence["source_sha256"][review.DECISIONS] == sha256(raw).hexdigest()
        out = json.loads(reviewed.items[2].evidence)
        assert json.loads(out["a2_evidence"])["attempts"][-1]["reason"] == "hidden"
        with pytest.raises(FileExistsError):
            run("toss_review")
        assert run("teacher")["status"] == "reviewed"
    teacher = dataset / "teacher"
    manifest = json.loads((teacher / "manifest.json").read_bytes())
    assert manifest["status"] == "reviewed" and manifest["runs"] == 3
    assert manifest["tasks_sha256"] == source.sha256
    assert (
        manifest["contact_overrides_sha256"]
        == source.document["contact_overrides_sha256"]
    )
    assert manifest["release_sha256"] == sha256(release.read_bytes()).hexdigest()
    with np.load(teacher / "example-cam0.npz", allow_pickle=False) as data:
        assert data["ball_intervals"].tolist() == [[10, 20], [33, 40], [57, 60]]
