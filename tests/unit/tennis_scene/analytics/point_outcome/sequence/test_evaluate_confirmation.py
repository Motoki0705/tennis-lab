from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from src.tennis_scene.analytics.point_outcome.sequence import evaluate_confirmation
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
REGISTRATION = {
    "schema_version": 2,
    "candidate": "candidate-1",
    "commit": HEAD,
    "adoption_rule": ADOPTION_RULE,
    "sequence_rules": "bounded_single_point",
}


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
        cli.main([*ARGS, "--sequence-rules", "legacy"])
    assert "--terminal-mode" in capsys.readouterr().err


def test_missing_sequence_rules_are_rejected_at_the_cli(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit, match="2"):
        cli.main([*ARGS, "--terminal-mode", "unconstrained"])
    assert "--sequence-rules" in capsys.readouterr().err


@pytest.fixture
def evaluation_inputs(tmp_path: Path) -> dict[str, Any]:
    return {
        "root": tmp_path,
        "resolver": cli._resolver(tmp_path),
        "players": tmp_path / "players.json",
        "terminal_reference": (tmp_path / "terminal.json", REFERENCE_PIN),
        "terminal_modes": ("unconstrained", "match_complete"),
        "sequence_rules": "bounded_single_point",
        "requested_splits": ("test",),
        "candidate": "candidate-1",
    }


@pytest.mark.parametrize(
    "registration",
    [
        None,
        "",
        "absent",
        b"",
        b"invalid",
        json.dumps({
            "schema_version": 1,
            "candidate": "candidate-1",
            "commit": HEAD,
            "adoption_rule": ADOPTION_RULE,
        }).encode(),
        {"sequence_rules": "legacy"},
        {"candidate": "another-candidate"},
        {"commit": HEAD[:12]},
        {"commit": "dead" * 10},
        {"adoption_rule": "other-rule"},
        {"schema_version": True},
    ],
)
def test_evaluator_rejects_test_before_reading_inputs(
    registration: bytes | str | dict[str, object] | None,
    evaluation_inputs: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Unregistered test opened an evaluation input")

    monkeypatch.setattr(evaluate_confirmation, "source_commit", lambda: HEAD)
    for reader in ("read_pinned_json", "read_meiji_observations", "read_meiji_references"):
        monkeypatch.setattr(evaluate_confirmation, reader, unexpected)
    path: str | Path | None = None
    if isinstance(registration, (bytes, dict)):
        path = tmp_path / "registration.json"
        path.write_bytes(
            registration if isinstance(registration, bytes)
            else json.dumps({**REGISTRATION, **registration}).encode()
        )
    elif registration is not None:
        path = tmp_path / registration if registration else registration
    with pytest.raises(ValueError, match="(?i)preregistration"):
        evaluate_confirmation.run_evaluation(
            **evaluation_inputs, preregistration=cast(Path | None, path)
        )


def test_evaluator_accepts_test_with_matching_preregistration(
    evaluation_inputs: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "registration.json"
    path.write_text(json.dumps(REGISTRATION))

    class ObservationsOpened(Exception):
        pass

    def read_observations(*_args: object, **_kwargs: object) -> None:
        raise ObservationsOpened

    monkeypatch.setattr(evaluate_confirmation, "source_commit", lambda: HEAD)
    monkeypatch.setattr(evaluate_confirmation, "read_pinned_json", lambda *_args: {})
    monkeypatch.setattr(evaluate_confirmation, "read_meiji_observations", read_observations)
    with pytest.raises(ObservationsOpened):
        evaluate_confirmation.run_evaluation(**evaluation_inputs, preregistration=path)


def test_cli_passes_preregistration_for_one_batch_with_both_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "registration.json"
    path.write_text(json.dumps(REGISTRATION))
    players, terminal = tmp_path / "players.json", tmp_path / "terminal.json"
    for source in (players, terminal):
        source.touch()
    dataset = tmp_path / "tennis_multiview" / "processed" / "meiji_4cam"
    dataset.mkdir(parents=True)
    calls = []

    def trial(**inputs: object) -> dict[str, object]:
        calls.append(inputs["requested_splits"])
        assert inputs["terminal_modes"] == ["unconstrained", "match_complete"]
        assert inputs["sequence_rules"] == "bounded_single_point"
        assert inputs["root"] == dataset
        assert inputs["players"] == players
        assert inputs["terminal_reference"] == (terminal, REFERENCE_PIN)
        assert inputs["candidate"] == "candidate-1"
        assert inputs["preregistration"] == path
        return {"candidate": inputs["candidate"]}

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
                "--sequence-rules",
                "bounded_single_point",
                "--preregistration",
                str(path),
            ]
        )
        == 0
    )
    assert calls == [["test"]]
    assert json.loads(capsys.readouterr().out) == {"candidate": "candidate-1"}


def test_condition_wall_time_includes_startup_and_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    times = iter((10.0, 16.5))

    def clock() -> float:
        calls.append("clock")
        return next(times)

    def target() -> None:
        pass

    def process(**kwargs: object) -> SimpleNamespace:
        assert kwargs == {"target": target, "args": ()}
        calls.append("create")
        return SimpleNamespace(
            start=lambda: calls.append("start"),
            join=lambda: calls.append("join"),
            close=lambda: calls.append("close"),
            exitcode=0,
        )

    monkeypatch.setattr(evaluate_confirmation, "perf_counter", clock)
    monkeypatch.setattr(
        evaluate_confirmation, "get_context", lambda _: SimpleNamespace(Process=process)
    )
    assert evaluate_confirmation._run_isolated(target, "test condition") == 6.5
    assert calls == ["clock", "create", "start", "join", "close", "clock"]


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
