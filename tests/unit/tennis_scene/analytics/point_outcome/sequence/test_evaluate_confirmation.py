from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import pytest

from src.tennis_scene.analytics.point_outcome.sequence.confirmation import (
    __main__ as cli,
)
from src.tennis_scene.analytics.point_outcome.sequence.confirmation_metrics import (
    ADOPTION_RULE,
)
from src.tennis_scene.analytics.point_outcome.sequence.evaluate_confirmation import (
    _terminal_reference_summary,
)
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import (
    ReferencePoint,
    References,
)

HEAD = "feed" * 10
REFERENCE_PIN = "a" * 64


def _test_args(players: Path, terminal: Path) -> list[str]:
    return [
        "evaluate",
        "--split",
        "test",
        "--candidate",
        "candidate-1",
        "--players",
        str(players),
        "--terminal-reference",
        str(terminal),
        "--terminal-reference-sha256",
        REFERENCE_PIN,
    ]


ARGS = _test_args(Path("unopened/players.json"), Path("unopened/gt.json"))


def test_terminal_reference_reports_whole_match_eligibility_and_only_selected_exclusions() -> None:
    references = References(
        (
            ReferencePoint("train-known", "train", terminal_cause="net_error"),
            ReferencePoint("train-conflict", "train"),
            ReferencePoint("test-unknown", "test"),
        ),
        {
            "terminal_gt_sha256": REFERENCE_PIN,
            "known_terminal_causes": 1,
            "terminal_cause_exclusions": {
                "train-conflict": "reviewed_winner_disagrees_with_ledger",
                "test-unknown": "line_unclear",
            },
        },
    )
    assert _terminal_reference_summary(references, frozenset({"train", "val"})) == {
        "sha256": REFERENCE_PIN,
        "whole_match_eligible": 1,
        "whole_match_points": 3,
        "excluded": [{
            "clip_id": "train-conflict", "split": "train",
            "reason": "reviewed_winner_disagrees_with_ledger",
        }],
    }


def test_missing_terminal_mode_is_rejected_at_the_cli(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit, match="2"):
        cli.main(ARGS)
    assert "--terminal-mode" in capsys.readouterr().err


def test_team_statistics_reject_other_scoring_splits(
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = [
        *ARGS, "--terminal-mode", "unconstrained", "--split", "train",
        "--team-statistics", "--rejection-slack", "2",
    ]
    with pytest.raises(SystemExit, match="2"):
        cli.main(args)
    assert "Team statistics require exactly --split train" in capsys.readouterr().err


def test_rejection_slack_requires_team_statistics(capsys: pytest.CaptureFixture[str]) -> None:
    args = [*ARGS, "--terminal-mode", "unconstrained", "--rejection-slack", "2"]
    with pytest.raises(SystemExit, match="2"):
        cli.main(args)
    assert "Rejection slack requires --team-statistics" in capsys.readouterr().err


@pytest.mark.parametrize("registration", [None, {"commit": "dead" * 10}])
def test_test_scoring_requires_matching_preregistration(
    registration: dict[str, str] | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def unexpected(**_args: object) -> None:
        pytest.fail("Unregistered test reached the evaluator")

    monkeypatch.setattr(cli, "source_commit", lambda: HEAD)
    monkeypatch.setattr(cli, "run_evaluation", unexpected)
    args = [*ARGS, "--terminal-mode", "unconstrained"]
    if registration is not None:
        path = tmp_path / "registration.json"
        path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "candidate": "candidate-1",
                    "commit": HEAD,
                    "adoption_rule": ADOPTION_RULE,
                    **registration,
                }
            )
        )
        args.extend(("--preregistration", str(path)))
    with pytest.raises(SystemExit, match="2"):
        cli.main(args)
    assert "registration" in capsys.readouterr().err.lower()


def test_matching_preregistration_authorizes_one_batch_with_both_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "registration.json"
    raw = json.dumps(
        {
            "schema_version": 1,
            "candidate": "candidate-1",
            "commit": HEAD,
            "adoption_rule": ADOPTION_RULE,
        }
    ).encode()
    path.write_bytes(raw)
    players, terminal = tmp_path / "players.json", tmp_path / "terminal.json"
    for source in (players, terminal):
        source.touch()
    dataset = tmp_path / "tennis_multiview" / "processed" / "meiji_4cam"
    dataset.mkdir(parents=True)
    monkeypatch.setattr(cli, "source_commit", lambda: HEAD)
    calls = []

    def trial(**inputs: object) -> dict[str, object]:
        calls.append(inputs["requested_splits"])
        assert inputs["terminal_modes"] == ["unconstrained", "match_complete"]
        assert inputs["root"] == dataset
        assert inputs["players"] == players
        assert inputs["terminal_reference"] == (terminal, REFERENCE_PIN)
        assert inputs["candidate"] == "candidate-1"
        assert inputs["head"] == HEAD
        assert inputs["registration"] == sha256(raw).hexdigest()
        return {"registration": inputs["registration"]}

    monkeypatch.setattr(cli, "run_evaluation", trial)
    assert (
        cli.main(
            [
                *_test_args(players, terminal),
                "--data-root",
                str(tmp_path),
                "--terminal-mode",
                "unconstrained",
                "--terminal-mode",
                "match_complete",
                "--preregistration",
                str(path),
            ]
        )
        == 0
    )
    assert calls == [["test"]]
    assert json.loads(capsys.readouterr().out) == {
        "registration": sha256(raw).hexdigest()
    }


def test_compare_reads_explicit_reports_from_distinct_directories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    baseline = tmp_path / "baseline" / "scores.json"
    candidate = tmp_path / "candidate" / "scores.json"
    for path, label in ((baseline, "baseline"), (candidate, "candidate")):
        path.parent.mkdir()
        path.write_text(json.dumps({"label": label}))
    monkeypatch.setattr(cli, "compare_reports", lambda base, trial: [base, trial])
    assert (
        cli.main(
            ["compare", "--baseline", str(baseline), "--candidate", str(candidate)]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == [
        {"label": "baseline"},
        {"label": "candidate"},
    ]
