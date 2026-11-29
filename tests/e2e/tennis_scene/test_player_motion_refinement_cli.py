"""Check input validation, the frozen test protocol and comparison publication."""

import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from src.tennis_scene.player_motion_refinement import __main__ as cli
from src.tennis_scene.player_motion_refinement import v5_replay
from src.tennis_scene.player_motion_refinement.contracts import (
    GPConfig,
    HeadingWindowConfig,
    RefinementConfig,
)
from src.utils.configuration.errors import PathContractError

VAL_CLIPS = ["video_000/clip_001", "video_000/clip_002"]
TEST_CLIPS = ["video_000/clip_003", "video_000/clip_004"]


@pytest.fixture
def cli_args(tmp_path: Path) -> list[str]:
    benchmark = tmp_path / "benchmark"
    benchmark.mkdir()
    tracks = tmp_path / "tracks"
    tracks.mkdir()
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    faces = tmp_path / "faces.npz"
    faces.touch()
    return [
        "--benchmark",
        str(benchmark),
        "--manifest",
        str(manifest),
        "--tracks",
        str(tracks),
        "--faces",
        str(faces),
        "--output",
        str(tmp_path / "comparison"),
    ]


@pytest.fixture
def validation_document(
    cli_args: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    paths = dict(zip(cli_args[::2], cli_args[1::2], strict=True))
    splits = {"val": VAL_CLIPS, "test": TEST_CLIPS}
    benchmark = {
        "benchmark_id": "meiji_4cam/multiview-v5",
        "scene_schema_version": 5,
        "splits": {name: {"clip_ids": clips} for name, clips in splits.items()},
    }
    benchmark_bytes = json.dumps(benchmark).encode()
    benchmark_sha = sha256(benchmark_bytes).hexdigest()
    (Path(paths["--benchmark"]) / "manifest.json").write_bytes(benchmark_bytes)
    evaluation = {
        "schema": "meiji_player_motion_evaluation_v1",
        "benchmark_id": "meiji_4cam/multiview-v5",
        "benchmark_scene_version": 5,
        "benchmark_manifest_sha256": benchmark_sha,
        "splits": splits,
        "identity": {},
        "artificial_gap_frames": [1, 3, 6, 12, 30],
        "clips": [{"clip_id": clip} for clip in [*VAL_CLIPS, *TEST_CLIPS]],
    }
    evaluation_bytes = json.dumps(evaluation).encode()
    evaluation_sha = sha256(evaluation_bytes).hexdigest()
    Path(paths["--manifest"]).write_bytes(evaluation_bytes)
    for module in (v5_replay, cli):
        monkeypatch.setattr(module, "BENCHMARK_SHA256", benchmark_sha)
        monkeypatch.setattr(module, "EVALUATION_SHA256", evaluation_sha)
    monkeypatch.setattr(cli, "source_digests", Mock(return_value={}))
    monkeypatch.setattr(cli, "source_commit", Mock(return_value="7" * 40))
    monkeypatch.setattr(cli.torch, "set_num_threads", Mock())
    monkeypatch.setattr(
        cli,
        "load_replay",
        Mock(side_effect=AssertionError("Replay started before validation")),
    )
    return {
        "schema": "player_motion_validation_record_v1",
        "settings": {
            "benchmark_manifest_sha256": benchmark_sha,
            "evaluation_manifest_sha256": evaluation_sha,
            "faces_sha256": cli.FACES_SHA256,
            "code_sha256": sha256(b"{}").hexdigest(),
            "configurations": {"E1": asdict(RefinementConfig(heading="one_euro"))},
            "seed": 2743,
            "device": "cpu",
            "torch_threads": 2,
            "clip_ids": TEST_CLIPS,
        },
        "adoption_thresholds": {"max_reprojection_p95_increase_px": 0.25},
    }


def _record_args(tmp_path: Path, document: dict[str, Any]) -> list[str]:
    path = tmp_path / "validation-record.json"
    encoded = json.dumps(document).encode()
    path.write_bytes(encoded)
    return [
        "--validation-record",
        str(path),
        "--validation-record-sha256",
        sha256(encoded).hexdigest(),
    ]


def test_cli_rejects_missing_tracking_store_before_reading_manifest(
    tmp_path: Path,
    cli_args: list[str],
) -> None:
    (tmp_path / "tracks").rmdir()

    with pytest.raises(PathContractError, match=r"player_motion_refinement\.tracks"):
        cli.main([*cli_args, "--split", "val", "--config", "E0"])

    assert not (tmp_path / "comparison").exists()


def test_cli_requires_digest_for_test_record(
    tmp_path: Path,
    cli_args: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                *cli_args,
                "--split",
                "test",
                "--config",
                "E1",
                "--validation-record",
                str(tmp_path / "manifest.json"),
            ]
        )
    assert exc.value.code == 2
    assert "--validation-record-sha256" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("extra", "setting"),
    [
        (["--seed", "17"], "seed"),
        (["--one-euro-cutoff-hz", "2"], "configurations"),
        (["--config", "E2"], "configurations"),
        (["--cpu-threads", "1"], "torch_threads"),
        (["--clip", TEST_CLIPS[0]], "clip_ids"),
    ],
)
def test_cli_rejects_changed_test_settings_before_replay(
    tmp_path: Path,
    cli_args: list[str],
    validation_document: dict[str, Any],
    extra: list[str],
    setting: str,
) -> None:
    record = _record_args(tmp_path, validation_document)
    with pytest.raises(ValueError, match=f"Test settings differ.*{setting}"):
        cli.main([*cli_args, "--split", "test", "--config", "E1", *record, *extra])
    assert not (tmp_path / "comparison").exists()


@pytest.mark.parametrize(
    "setting",
    ["benchmark_manifest_sha256", "evaluation_manifest_sha256", "code_sha256"],
)
def test_cli_rejects_validation_record_for_different_inputs(
    tmp_path: Path,
    cli_args: list[str],
    validation_document: dict[str, Any],
    setting: str,
) -> None:
    validation_document["settings"][setting] = "0" * 64
    record = _record_args(tmp_path, validation_document)
    with pytest.raises(ValueError, match=f"Test settings differ.*{setting}"):
        cli.main([*cli_args, "--split", "test", "--config", "E1", *record])
    assert not (tmp_path / "comparison").exists()


def test_cli_rejects_changed_thresholds_under_original_pin(
    tmp_path: Path,
    cli_args: list[str],
    validation_document: dict[str, Any],
) -> None:
    original_record = _record_args(tmp_path, validation_document)
    validation_document["adoption_thresholds"]["max_reprojection_p95_increase_px"] = 0.5
    _record_args(tmp_path, validation_document)
    with pytest.raises(ValueError, match="Validation record SHA-256 does not match"):
        cli.main([*cli_args, "--split", "test", "--config", "E1", *original_record])
    assert not (tmp_path / "comparison").exists()


def test_cli_rejects_validation_without_thresholds(
    tmp_path: Path,
    cli_args: list[str],
    validation_document: dict[str, Any],
) -> None:
    validation_document["adoption_thresholds"] = {}
    record = _record_args(tmp_path, validation_document)
    with pytest.raises(ValueError, match="requires named, finite adoption thresholds"):
        cli.main([*cli_args, "--split", "test", "--config", "E1", *record])


def test_cli_publishes_matched_test_record_and_relative_receipts(
    tmp_path: Path,
    cli_args: list[str],
    validation_document: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "comparison"
    output.mkdir()
    record = _record_args(tmp_path, validation_document)
    monkeypatch.setattr(
        cli,
        "load_replay",
        Mock(
            side_effect=[
                SimpleNamespace(body_spec={}, clip_id=clip) for clip in TEST_CLIPS
            ]
        ),
    )
    monkeypatch.setattr(cli, "load_geometry", Mock(return_value=object()))
    monkeypatch.setattr(
        cli,
        "compare_clip",
        Mock(side_effect=lambda clip, *_: {"scored_clip": clip.clip_id}),
    )
    cli.main([*cli_args, "--split", "test", "--config", "E1", *record])
    report = json.loads((output / "metrics.json").read_bytes())
    assert report["validation_record"] == {
        "schema": "player_motion_validation_record_v1",
        "sha256": record[-1],
        "status": "matched",
        "adoption_thresholds": {"max_reprojection_p95_increase_px": 0.25},
    }
    assert report["clip_ids"] == TEST_CLIPS
    for receipt, clip in zip(report["clips"], TEST_CLIPS, strict=True):
        assert receipt["metrics"] == f"{clip}/metrics.json"
        assert (
            json.loads((output / receipt["metrics"]).read_bytes())["scored_clip"]
            == clip
        )


def test_cli_rejects_reuse_of_completed_comparison(
    tmp_path: Path,
    cli_args: list[str],
    validation_document: dict[str, Any],
) -> None:
    output = tmp_path / "comparison"
    published = output / "metrics.json"
    clip_data = output / VAL_CLIPS[0] / "metrics.json"
    clip_data.parent.mkdir(parents=True)
    published.write_text(
        json.dumps({"clips": [{"metrics": f"{VAL_CLIPS[0]}/metrics.json"}]})
    )
    clip_data.write_text('{"previous": true}')
    previous = published.read_bytes(), clip_data.read_bytes()

    with pytest.raises(FileExistsError, match="new or empty directory"):
        cli.main([*cli_args, "--split", "val", "--config", "E1", "--seed", "18"])

    assert (published.read_bytes(), clip_data.read_bytes()) == previous


def test_cli_combines_e2_and_e5_settings_in_e6_on_validation(
    cli_args: list[str],
    validation_document: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cli, "load_replay", Mock(return_value=SimpleNamespace(body_spec={}))
    )
    monkeypatch.setattr(cli, "load_geometry", Mock(return_value=object()))
    compare = Mock(return_value={})
    monkeypatch.setattr(cli, "compare_clip", compare)

    cli.main(
        [
            *cli_args,
            "--split",
            "val",
            "--clip",
            VAL_CLIPS[0],
            "--config",
            "E6",
            "--a2-window-s",
            "0.15",
            "--a2-strength-s4",
            "1e-6",
            "--gp-context-frames",
            "3",
            "--gp-length-s",
            "0.08",
        ]
    )

    compare.assert_called_once()
    assert compare.call_args.args[2] == {
        "E6": RefinementConfig(
            heading="window",
            gap="gaussian_process",
            window=HeadingWindowConfig(0.15, 1e-6),
            gp=GPConfig(3, 0.08),
        ),
    }


def test_cli_failed_second_clip_leaves_no_published_comparison(
    tmp_path: Path,
    cli_args: list[str],
    validation_document: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "comparison"
    output.mkdir()
    monkeypatch.setattr(
        cli,
        "load_replay",
        Mock(
            side_effect=[
                SimpleNamespace(body_spec={}),
                ValueError("Second clip lineage mismatch"),
            ]
        ),
    )
    monkeypatch.setattr(cli, "load_geometry", Mock(return_value=object()))
    compare = Mock(return_value={"first_clip_scored": True})
    monkeypatch.setattr(cli, "compare_clip", compare)

    with pytest.raises(ValueError, match="Second clip lineage mismatch"):
        cli.main([*cli_args, "--split", "val", "--config", "E1"])

    compare.assert_called_once()
    assert not list(output.iterdir())
