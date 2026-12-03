import json
import subprocess
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.evaluation.body_placement import __main__ as cli
from src.tennis_scene.evaluation.body_placement.heading import player_frame_keys
from src.tennis_scene.evaluation.body_placement.preregistration import (
    REGISTRATION_HEADING,
    STATE_PATH,
)
from src.tennis_scene.evaluation.body_placement.publication import PlacedBody
from src.tennis_scene.evaluation.body_placement.scoring import (
    DECISION_RULE,
    ClipPrediction,
    HeadingReference,
    decision,
    score_clip,
    summarize,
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
    assert (
        "requires --preregistration-commit and --preregistration-path"
        in capsys.readouterr().err
    )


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


@dataclass(frozen=True)
class SyntheticEvaluation:
    root: Path
    row: BenchmarkClip
    reference: HeadingReference
    prediction: ClipPrediction
    public: PlacedBody
    overrides_used: list[dict[str, object]]

    def command(self, action: str, split: str, *locators: str) -> list[str]:
        command = [
            action,
            "--benchmark",
            str(self.root / "release"),
            "--evaluation-manifest",
            str(self.root / "manifest.json"),
            "--split",
            split,
            *locators,
        ]
        if action == "score":
            return [
                *command,
                "--reference",
                str(self.root / "reference"),
                "--baseline",
                str(self.root / "baseline"),
                "--candidate",
                str(self.root / "candidate"),
                "--output",
                str(self.root / "report.json"),
            ]
        if action == "reference":
            return [*command, "--output", str(self.root / "reference")]
        return [*command, "--body-models", str(self.root / "smpl")]

    def write_bundles(self, split: str, *locators: str) -> None:
        cli.main(self.command("reference", split, *locators))
        for side in ("baseline", "candidate"):
            cli.main(
                [
                    *self.command("replay", split, *locators),
                    "--output",
                    str(self.root / side),
                ]
            )

    def patch_receipt(
        self, side: str, patch: dict[str, Any], *, row_only: bool = False
    ) -> None:
        file = self.root / side / cli.RECEIPT
        receipt = json.loads(file.read_text())
        target = receipt["clips"][0] if row_only else receipt
        target.update(patch)
        file.write_text(json.dumps(receipt))

    def replace_replay(self, side: str, body: PlacedBody) -> None:
        file = self.root / side / "clip_001.npz"
        np.savez_compressed(
            file,
            keys=self.prediction.keys,
            fixed_residual_px=self.prediction.fixed_residual_px,
            **vars(body),
        )
        self.patch_receipt(
            side, {"sha256": sha256(file.read_bytes()).hexdigest()}, row_only=True
        )


@pytest.fixture
def evaluation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SyntheticEvaluation:
    (tmp_path / "release").mkdir()
    (tmp_path / "smpl").mkdir()
    (tmp_path / "manifest.json").write_text("{}")
    frames: NDArray[np.int64] = np.arange(8, dtype=np.int64)
    ids = np.array([13], np.int32)
    keys = player_frame_keys(
        {
            "player_ids": ids,
            "frame": frames,
            "time_s": frames / 20,
            "body_segment_id": np.full((1, 8), 2, np.int32),
        }
    )
    angles = np.deg2rad([[0, 8, 18, 36, 50, 60, 68, 69]])
    reference = HeadingReference(
        keys,
        angles,
        np.array([[True] * 7 + [False]]),
        np.ones((1, 7), bool),
    )
    replay = ClipPrediction(
        keys, np.ones((1, 8), bool), angles, np.full((1, 8, 1, 1), 3.0)
    )
    body = PlacedBody(
        np.ones((1, 8), bool),
        np.ones((1, 8), bool),
        replay.mesh_valid,
        np.zeros((1, 8), np.uint8),
        np.zeros((1, 8, 3), np.float32),
        angles.astype(np.float32),
        replay.heading_rad,
    )
    row = BenchmarkClip(
        {
            "scene": {"sha256": "a" * 64},
            "tracking": {"sha256": "b" * 64},
            "exports": {"scene/scene": {"sha256": "c" * 64}},
        },
        {"clip_id": "synthetic/clip_001", "fps": 20.0},
    )
    overrides_used: list[dict[str, object]] = []

    def replay_synthetic(
        clip: object, assets: dict[str, Path], overrides: dict[str, object]
    ) -> tuple[ClipPrediction, PlacedBody]:
        overrides_used.append(overrides)
        return replay, body

    monkeypatch.setattr(cli, "read_benchmark", lambda *_: [row])
    monkeypatch.setattr(cli, "open_released_clip", lambda *_: object())
    monkeypatch.setattr(cli, "geometry_asset_paths", lambda _: {})
    monkeypatch.setattr(cli, "make_reference", lambda *_: reference)
    monkeypatch.setattr(cli, "replay_clip", replay_synthetic)
    monkeypatch.setattr(cli, "read_published_body", lambda *_: (ids, body))
    monkeypatch.setattr(
        cli,
        "_validation_pins",
        lambda _: {
            row.clip_id: {
                **cli.reference_hashes(reference),
                "continuous_pairs": cli.array_hash(reference.continuous_pairs, "|b1"),
            }
        },
    )
    monkeypatch.setattr(cli.torch, "set_num_threads", lambda _: None)
    return SyntheticEvaluation(tmp_path, row, reference, replay, body, overrides_used)


def _reject_before_manifests(*args: object) -> None:
    pytest.fail("test operation read its data manifests before verification")


def _git(repository: Path, *argv: str) -> str:
    return subprocess.check_output(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            *argv,
        ],
        cwd=repository,
        text=True,
    ).strip()


@dataclass(frozen=True)
class RegisteredEvaluation:
    evaluation: SyntheticEvaluation
    repository: Path
    candidate_commit: str
    registration_commit: str
    state: str

    def locators(self, commit: str | None = None) -> tuple[str, ...]:
        return (
            "--preregistration-commit",
            self.registration_commit if commit is None else commit,
            "--preregistration-path",
            STATE_PATH,
        )

    def replay_command(self, *extra: str) -> list[str]:
        return [
            *self.evaluation.command("replay", "test", *self.locators()),
            "--output",
            str(self.evaluation.root / "candidate"),
            *extra,
        ]

    def commit_state(self, state: str) -> str:
        path = self.repository / STATE_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(state, encoding="utf-8")
        _git(self.repository, "add", "--", STATE_PATH)
        _git(self.repository, "commit", "-qm", "Record evaluation")
        return _git(self.repository, "rev-parse", "HEAD")


@pytest.fixture
def registered(
    evaluation: SyntheticEvaluation, monkeypatch: pytest.MonkeyPatch
) -> RegisteredEvaluation:
    repository = evaluation.root / "repo"
    repository.mkdir()
    _git(repository, "init", "-q")
    _git(repository, "commit", "--allow-empty", "-qm", "Candidate")
    candidate = _git(repository, "rev-parse", "HEAD")
    data = {
        "experiment_id": "synthetic-e1",
        "commit": candidate,
        "decision_rule": DECISION_RULE,
        "placement_overrides": {"temporal_weight": 0.05},
        "evaluation_command": ["-m", cli.MODULE, *evaluation.command("score", "test")],
    }
    state = f"# 研究の現在地\n\n{REGISTRATION_HEADING}\n\n```json\n{json.dumps(data)}\n```\n"
    setup = RegisteredEvaluation(evaluation, repository, candidate, "", state)
    registration = setup.commit_state(state)
    _git(repository, "checkout", "--detach", "-q", candidate)
    monkeypatch.setattr(cli, "PROJECT_ROOT", repository)
    monkeypatch.setattr(
        cli, "source_commit", lambda: _git(repository, "rev-parse", "HEAD")
    )
    return replace(setup, registration_commit=registration)


def test_preregistered_test_reference_replay_and_score_use_only_matching_inputs(
    registered: RegisteredEvaluation,
    capsys: pytest.CaptureFixture[str],
) -> None:
    evaluation = registered.evaluation
    assert not (registered.repository / STATE_PATH).exists()
    evaluation.write_bundles("test", *registered.locators())
    assert evaluation.overrides_used == [{}, {"temporal_weight": 0.05}]
    scoring = evaluation.command("score", "test", *registered.locators())
    with pytest.raises(SystemExit) as raised:
        cli.main([*scoring[:-1], str(evaluation.root / "different-report.json")])
    assert raised.value.code == 2
    assert "differs from the preregistration" in capsys.readouterr().err

    cli.main(scoring)
    result = json.loads((evaluation.root / "report.json").read_bytes())
    assert result["preregistration"]["experiment_id"] == "synthetic-e1"
    assert result["preregistration"]["git_commit"] == registered.registration_commit
    assert (
        result["preregistration"]["sha256"]
        == sha256(registered.state.encode()).hexdigest()
    )
    assert result["candidate"]["commit"] == registered.candidate_commit
    assert result["candidate"]["placement_overrides"] == {"temporal_weight": 0.05}
    assert len(result["metrics"]) == 11
    assert all(stat["delta_ci95"] == [0, 0] for stat in result["metrics"].values())
    assert result["clips"][0]["support"]["turn_paired_events"] == 1
    assert result["decision"]["eligible"] is False


@pytest.mark.parametrize("weight", [0.05, 0.5])
def test_test_replay_rejects_any_external_placement_overrides(
    registered: RegisteredEvaluation,
    weight: float,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    overrides = registered.evaluation.root / "overrides.json"
    overrides.write_text(json.dumps({"temporal_weight": weight}))
    monkeypatch.setattr(cli, "read_benchmark", _reject_before_manifests)
    with pytest.raises(SystemExit) as raised:
        cli.main(registered.replay_command("--placement-overrides", str(overrides)))
    assert raised.value.code == 2
    assert (
        "takes placement overrides from the preregistration" in capsys.readouterr().err
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("head", "Candidate checkout differs"),
        ("dirty", "requires a clean working tree"),
        ("uncommitted", "must exist in the named Git commit"),
    ],
)
def test_test_replay_checks_git_before_data_inputs(
    registered: RegisteredEvaluation,
    change: str,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    if change == "head":
        _git(
            registered.repository,
            "checkout",
            "--detach",
            "-q",
            registered.registration_commit,
        )
    elif change == "dirty":
        (registered.repository / "untracked.md").write_text("changed outside src\n")
    else:
        path = registered.repository / STATE_PATH
        path.parent.mkdir(parents=True)
        path.write_text(registered.state)
        registered = replace(
            registered, registration_commit=registered.candidate_commit
        )
    monkeypatch.setattr(cli, "read_benchmark", _reject_before_manifests)
    with pytest.raises(SystemExit) as raised:
        cli.main(registered.replay_command())
    assert raised.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("blocks", [0, 2])
def test_test_replay_requires_one_json_block_in_committed_state_section(
    registered: RegisteredEvaluation,
    blocks: int,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    lead, body = registered.state.split(REGISTRATION_HEADING, 1)
    # For the zero case, keep a JSON example in another section.
    changed = (
        lead + (body if blocks == 0 else "") + REGISTRATION_HEADING + body * blocks
    )
    registered = replace(
        registered, registration_commit=registered.commit_state(changed)
    )
    _git(
        registered.repository, "checkout", "--detach", "-q", registered.candidate_commit
    )
    monkeypatch.setattr(cli, "read_benchmark", _reject_before_manifests)
    with pytest.raises(SystemExit) as raised:
        cli.main(registered.replay_command())
    assert raised.value.code == 2
    assert "Expected exactly one JSON block" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("side", "field", "message"),
    [
        ("reference", "sha256", "Bundle preregistration differs"),
        ("baseline", "sha256", "Bundle preregistration differs"),
        ("candidate", "sha256", "Bundle preregistration differs"),
        ("candidate", "git_commit", "Bundle preregistration differs"),
        ("candidate", "commit", "Candidate replay commit differs"),
        (
            "candidate",
            "placement_overrides",
            "Candidate replay placement overrides differ",
        ),
        ("candidate", "source_dirty", "Test bundle requires a clean checkout"),
    ],
)
def test_test_score_checks_all_receipts_before_data_inputs(
    registered: RegisteredEvaluation,
    side: str,
    field: str,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    evaluation = registered.evaluation
    evaluation.write_bundles("test", *registered.locators())
    receipt = json.loads((evaluation.root / side / cli.RECEIPT).read_text())
    changes: dict[str, Any]
    if field in {"sha256", "git_commit"}:
        changes = {
            "preregistration": {
                **receipt["preregistration"],
                field: "f" * (64 if field == "sha256" else 40),
            }
        }
    elif field == "placement_overrides":
        changes = {field: {"temporal_weight": 0.5}}
    elif field == "commit":
        changes = {field: "f" * 40}
    else:
        changes = {field: True}
    evaluation.patch_receipt(side, changes)
    monkeypatch.setattr(cli, "read_benchmark", _reject_before_manifests)
    with pytest.raises(SystemExit) as raised:
        cli.main(evaluation.command("score", "test", *registered.locators()))
    assert raised.value.code == 2
    assert message in capsys.readouterr().err
    assert not (evaluation.root / "report.json").exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("mesh", "mesh_valid_differences=1"),
        ("reason", "root_reason_differences=1"),
        ("position", "Baseline root position"),
        ("heading", "Baseline physical heading"),
        ("yaw", "Baseline scene yaw"),
        ("dirty", "Baseline replay requires a clean checkout"),
        ("override", "Baseline replay requires empty placement overrides"),
        ("input", "Bundle input hashes differ"),
    ],
)
def test_score_rejects_a_baseline_that_disagrees_with_the_release(
    evaluation: SyntheticEvaluation,
    change: str,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "_source_dirty", lambda: False)
    monkeypatch.setattr(cli, "source_commit", lambda: COMMIT)
    evaluation.write_bundles("val")
    body = evaluation.public
    if change == "mesh":
        mesh = np.array([[True] * 7 + [False]])
        heading = np.where(mesh, body.heading_rad, np.nan)
        body = replace(body, mesh_valid=mesh, heading_rad=heading)
        deficient = replace(evaluation.prediction, mesh_valid=mesh, heading_rad=heading)
        scores = score_clip(
            evaluation.row.clip_id,
            20,
            evaluation.reference,
            deficient,
            evaluation.prediction,
        )
        assert decision(summarize([scores]))["eligible"], (
            "One lost mesh row previously made a false improvement"
        )
    elif change == "reason":
        reasons = body.root_reason.copy()
        reasons[0, -1] = 4
        body = replace(body, root_reason=reasons)
    elif change == "position":
        positions = body.root_position_m.copy()
        positions[0, -1, 2] += 0.002
        body = replace(body, root_position_m=positions)
    elif change == "heading":
        heading = body.heading_rad.copy()
        heading[0, -1] += np.deg2rad(0.3)
        body = replace(body, heading_rad=heading)
    elif change == "yaw":
        yaw = body.yaw_rad.copy()
        yaw[0, -1] += np.deg2rad(0.3)
        body = replace(body, yaw_rad=yaw)
    elif change == "dirty":
        evaluation.patch_receipt("baseline", {"source_dirty": True})
    elif change == "override":
        evaluation.patch_receipt(
            "baseline", {"placement_overrides": {"temporal_weight": 0.5}}
        )
    else:
        evaluation.patch_receipt(
            "baseline",
            {
                "input_sha256": {
                    **evaluation.row.input_sha256,
                    "scene_result": "d" * 64,
                }
            },
            row_only=True,
        )

    evaluation.replace_replay("baseline", body)

    def cannot_score(*args: object) -> None:
        pytest.fail(
            "scoring started before the baseline passed publication equivalence"
        )

    monkeypatch.setattr(cli, "score_clip", cannot_score)
    with pytest.raises(SystemExit) as raised:
        cli.main(evaluation.command("score", "val"))
    assert raised.value.code == 2
    assert message in capsys.readouterr().err
    assert not (evaluation.root / "report.json").exists()


def test_equivalent_baseline_allows_an_experimental_candidate(
    evaluation: SyntheticEvaluation,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "_source_dirty", lambda: False)
    monkeypatch.setattr(cli, "source_commit", lambda: COMMIT)
    evaluation.write_bundles("val")
    pose = evaluation.public
    # The final heading lies on opposite sides of the angular boundary within the tolerance.
    heading = pose.heading_rad.copy()
    heading[0, -1] = np.deg2rad(179.95)
    yaw = heading.astype(np.float32)
    public = replace(pose, heading_rad=heading, yaw_rad=yaw)
    baseline_heading = heading.copy()
    baseline_heading[0, -1] = np.deg2rad(-179.95)
    evaluation.replace_replay(
        "baseline",
        replace(
            public,
            heading_rad=baseline_heading,
            yaw_rad=baseline_heading.astype(np.float32),
        ),
    )
    monkeypatch.setattr(
        cli, "read_published_body", lambda *_: (np.array([13], np.int32), public)
    )
    mesh = np.array([[True] * 7 + [False]])
    evaluation.replace_replay(
        "candidate",
        replace(
            pose, mesh_valid=mesh, heading_rad=np.where(mesh, pose.heading_rad, np.nan)
        ),
    )
    evaluation.patch_receipt(
        "candidate",
        {"placement_overrides": {"temporal_weight": 0.5}, "source_dirty": True},
    )
    cli.main(evaluation.command("score", "val"))
    result = json.loads((evaluation.root / "report.json").read_text())
    assert result["baseline_vs_published"]["heading_max_deg"] == pytest.approx(0.1)
    assert result["metrics"]["mesh_coverage_pct"]["delta"] == -12.5
