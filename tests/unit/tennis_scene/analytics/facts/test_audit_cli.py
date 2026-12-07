from __future__ import annotations

import json
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.tennis_scene.analytics.__main__ import main
from src.tennis_scene.analytics.export import Record
from src.tennis_scene.analytics.facts import audit_cli
from src.tennis_scene.analytics.facts.contracts import Scope


def test_audit_cli_omits_test_judgments_unless_explicitly_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    benchmark_path = tmp_path / "benchmark"
    benchmark_path.mkdir()
    clips: list[Record] = [
        {
            "id": i,
            "clip_id": f"video/clip_{i:03}",
            "split": split,
            "match_context_id": 1,
            "fps": 10.0,
            "num_frames": 12,
            "global_start_sec": 2.0 * i,
            "global_end_sec": 2.0 * i + 1.2,
            "metadata_json": {},
        }
        for i, split in enumerate(("train", "test"), start=1)
    ]
    manifest = json.dumps(
        {"clips": [{"clip_id": clip["clip_id"], "cameras": []} for clip in clips]}
    ).encode()
    (benchmark_path / "manifest.json").write_bytes(manifest)
    manifest_sha = sha256(manifest).hexdigest()
    gt_sha = "a" * 64
    labels = tmp_path / "visual.csv"
    labels.write_text("clip_id,source_event_id\n", encoding="utf-8")
    archive = {
        "player_track_ids": np.arange(4),
        "player_position": np.zeros((4, 12, 3), dtype=np.float32),
        "player_valid": np.ones((4, 12), dtype=bool),
        "ball_3d": np.zeros((12, 3), dtype=np.float32),
        "ball_3d_valid": np.ones(12, dtype=bool),
    }
    benchmark = SimpleNamespace(
        manifest_sha256=manifest_sha,
        sidecars=SimpleNamespace(links_sha256="b" * 64),
        clips={
            row["clip_id"]: SimpleNamespace(
                clip_id=row["clip_id"],
                split=row["split"],
                scene=SimpleNamespace(sha256="c" * 64),
                validate_ingest=lambda _: None,
                open_archive=lambda: nullcontext(archive),
            )
            for row in clips
        },
    )
    events = [
        {
            "id": clip["id"] * 10,
            "clip_id": clip["id"],
            "source_event_id": "e1",
            "frame": 5,
            "kind": "bounce",
            "subtype": "bounce",
            "point_id": None,
            "event_source": "rule",
            "status": "probable",
            "in_point": True,
            "adopted_in_v4": None,
            "statistical_eligible": True,
        }
        for clip in clips
    ]
    target: dict[str, list[Record]] = {
        "clips": clips,
        "ingest_runs": [
            {
                "id": 1,
                "summary_json": {"input_mode": "gt"},
                "definition_version": "test",
                "v4_manifest_sha256": manifest_sha,
                "projects_json_sha256": "d" * 64,
                "derived_inputs_sha256": "e" * 64,
            }
        ],
        "points": [],
        "ball_events": events,
        "shot_hitter_estimates": [],
        "shot_geometry_features": [],
        "player_identity_maps": [],
        "team_pair_assignments": [],
        "serve_attempts": [],
        "point_outcome_gt_releases": [],
        "point_outcome_gt_labels": [],
        "point_outcome_gt_serve_attempts": [],
    }
    truth = {
        **target,
        "ball_events": [
            {
                **row,
                "status": "certain",
                "adopted_in_v4": True,
                "event_source": "annotation",
            }
            for row in events
        ],
        "point_outcome_gt_releases": [
            {
                "id": 1,
                "gt_version": 2,
                "gt_sha256": gt_sha,
                "projects_json_sha256": "d" * 64,
                "serve_observations_sha256": "f" * 64,
            }
        ],
    }
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://localhost/fixture")
    monkeypatch.setattr(
        audit_cli, "_read", lambda *_: (target, Scope(1, 1, 1), truth, Scope(1, 1, 2))
    )
    monkeypatch.setattr(audit_cli.IdentityBenchmark, "load", lambda *_: benchmark)
    monkeypatch.setattr(
        audit_cli,
        "_native_identity_reference",
        lambda *_: {
            "player_identity_maps": [],
            "team_pair_assignments": [],
        },
    )
    scene_path = tmp_path / "scenes.json"
    args = [
        "facts",
        "audit",
        "--match-context",
        "1",
        "--reference-match-context",
        "2",
        "--benchmark",
        str(benchmark_path),
        "--manifest-sha256",
        manifest_sha,
        "--data-root",
        str(tmp_path),
        "--terminal-gt-sha256",
        gt_sha,
        "--hitter-reference",
        str(labels),
        "--hitter-reference-sha256",
        sha256(labels.read_bytes()).hexdigest(),
        "--scenes-output",
        str(scene_path),
    ]
    for explicit in (False, True):
        assert main([*args, *(["--score-test"] if explicit else [])]) == 0
        report = json.loads(capsys.readouterr().out)
        expected = {"train", "val"} | ({"test"} if explicit else set())
        assert set(report["scored_splits"]) == expected
        assert report["clips_by_split"] == {"train": 1, "test": 1}
        records = json.loads(scene_path.read_text(encoding="utf-8"))["records"]
        assert len(report["groups"]) == len(records) == 4
        for group in report["groups"]:
            if group["split"] in expected:
                assert (
                    group["held_prediction_correct"]
                    == group["reference_available"]
                    == 1
                )
            else:
                assert group["count"] == 1
                assert (
                    "reference_available" not in group
                    and "held_prediction_correct" not in group
                )
        for row in records.values():
            if row["split"] in expected:
                assert row["correct"] is True
                assert row["reference"]["status"] == "independent"
            else:
                assert {"correct", "reference"}.isdisjoint(row)
