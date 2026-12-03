import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.evaluation.body_placement import __main__ as cli
from src.tennis_scene.evaluation.body_placement.heading import player_frame_keys
from src.tennis_scene.evaluation.body_placement.scoring import (
    DECISION_RULE,
    ClipPrediction,
    HeadingReference,
)
from src.tennis_scene.evaluation.body_placement.v6 import BenchmarkClip

COMMIT = "0123456789abcdef0123456789abcdef01234567"


def test_fixed_validation_reference_rejects_changed_turn_continuity() -> None:
    keys = player_frame_keys(
        {
            "player_ids": np.array([5]),
            "frame": np.array([0, 1]),
            "time_s": np.array([0.0, 0.05]),
            "body_segment_id": np.zeros((1, 2), np.int32),
        }
    )
    reference = HeadingReference(
        keys, np.array([[0.0, 1.0]]), np.ones((1, 2), bool), np.array([[True]])
    )
    hashes = cli.reference_hashes(reference)
    pinned = {
        **hashes,
        "continuous_pairs": {
            "shape": [1, 1],
            "dtype": "|b1",
            "sha256": sha256(b"\x01").hexdigest(),
        },
    }
    assert cli._reference_evidence(reference, "synthetic", pinned) == hashes
    changed = replace(reference, continuous_pairs=np.array([[False]]))
    with pytest.raises(ValueError, match="differs from the fixed arrays: synthetic"):
        cli._reference_evidence(changed, "synthetic", pinned)


@pytest.mark.parametrize("operation", ["reference", "replay", "score"])
def test_test_split_refuses_unregistered_operations_before_reading_inputs(
    operation: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def no_inputs(*args: object) -> None:
        pytest.fail("unregistered test operation read an input manifest")

    monkeypatch.setattr(cli, "read_benchmark", no_inputs)
    options = {
        "reference": [],
        "replay": ["--body-models", str(tmp_path / "smpl")],
        "score": [
            "--reference",
            "ref",
            "--baseline",
            "base",
            "--candidate",
            "candidate",
        ],
    }
    with pytest.raises(SystemExit) as raised:
        cli.main(
            [
                operation,
                "--benchmark",
                str(tmp_path / "release"),
                "--split",
                "test",
                "--output",
                str(tmp_path / "output"),
                *options[operation],
            ]
        )
    assert raised.value.code == 2
    assert "requires an explicit --preregistration" in capsys.readouterr().err


def test_evaluation_requires_a_release_directory_before_loading_manifests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    release = tmp_path / "release"
    release.touch()

    def no_inputs(*args: object) -> None:
        pytest.fail("a release file escaped the directory contract")

    monkeypatch.setattr(cli, "read_benchmark", no_inputs)
    with pytest.raises(SystemExit) as raised:
        cli.main(
            [
                "reference",
                "--benchmark",
                str(release),
                "--output",
                str(tmp_path / "reference"),
            ]
        )
    assert raised.value.code == 2
    assert "benchmark must be an existing directory" in capsys.readouterr().err


def test_preregistered_test_reference_replay_and_score_use_only_matching_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    release = tmp_path / "release"
    release.mkdir()
    body_models = tmp_path / "smpl"
    body_models.mkdir()
    prereg = tmp_path / "preregistration.json"
    ref, baseline, candidate, report = (
        tmp_path / name for name in ("ref", "baseline", "candidate", "report.json")
    )
    common = [
        "--benchmark",
        str(release),
        "--split",
        "test",
        "--preregistration",
        str(prereg),
    ]
    scoring = [
        "score",
        *common,
        "--reference",
        str(ref),
        "--baseline",
        str(baseline),
        "--candidate",
        str(candidate),
        "--output",
        str(report),
    ]
    prereg.write_text(
        json.dumps(
            {
                "experiment_id": "synthetic-e1",
                "commit": COMMIT,
                "decision_rule": DECISION_RULE,
                "evaluation_command": ["-m", cli.MODULE, *scoring],
            }
        ),
        encoding="utf-8",
    )

    frames: NDArray[np.int64] = np.arange(7, dtype=np.int64)
    keys = player_frame_keys(
        {
            "player_ids": np.array([13]),
            "frame": frames,
            "time_s": frames / 20,
            "body_segment_id": np.full((1, 7), 2, np.int32),
        }
    )
    angles = np.deg2rad([[0, 8, 18, 36, 50, 60, 68]])
    reference = HeadingReference(
        keys, angles, np.ones((1, 7), bool), np.ones((1, 6), bool)
    )
    prediction = ClipPrediction(
        keys, np.ones((1, 7), bool), angles, np.full((1, 7, 1, 1), 3.0)
    )
    row = BenchmarkClip({}, {"clip_id": "synthetic/clip_001", "fps": 20.0})

    def read_only_synthetic_inputs(
        root: Path, manifest: Path, split: str
    ) -> list[BenchmarkClip]:
        assert root == release and split == "test"
        return [row]

    monkeypatch.setattr(cli, "read_benchmark", read_only_synthetic_inputs)
    monkeypatch.setattr(cli, "open_released_clip", lambda *_: object())
    monkeypatch.setattr(cli, "geometry_asset_paths", lambda _: {})
    monkeypatch.setattr(cli, "make_reference", lambda *_: reference)
    monkeypatch.setattr(
        cli,
        "replay_clip",
        lambda *_: (prediction, {"root_reason_differences": 0}, np.zeros(7)),
    )
    monkeypatch.setattr(cli, "_source_dirty", lambda: False)
    monkeypatch.setattr(cli, "source_commit", lambda: COMMIT)
    monkeypatch.setattr(cli.torch, "set_num_threads", lambda _: None)

    cli.main(["reference", *common, "--output", str(ref)])
    for output in (baseline, candidate):
        cli.main(
            [
                "replay",
                *common,
                "--body-models",
                str(body_models),
                "--output",
                str(output),
            ]
        )
    with pytest.raises(SystemExit) as raised:
        cli.main([*scoring[:-1], str(tmp_path / "different-report.json")])
    assert raised.value.code == 2
    assert "differs from the preregistration" in capsys.readouterr().err

    cli.main(scoring)
    result = json.loads(report.read_bytes())
    assert result["preregistration"]["experiment_id"] == "synthetic-e1"
    assert result["candidate"]["commit"] == COMMIT
    assert len(result["metrics"]) == 11
    assert all(stat["delta_ci95"] == [0, 0] for stat in result["metrics"].values())
    assert result["clips"][0]["support"]["turn_paired_events"] == 1
    assert result["decision"]["eligible"] is False
