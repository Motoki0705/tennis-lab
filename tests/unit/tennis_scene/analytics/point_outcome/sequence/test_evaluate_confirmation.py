from __future__ import annotations

import json
from argparse import Namespace
from hashlib import sha256
from pathlib import Path

import pytest

from src.tennis_scene.analytics.point_outcome.sequence import evaluate_confirmation
from src.tennis_scene.analytics.point_outcome.sequence.confirmation_metrics import (
    ADOPTION_RULE,
)

HEAD = "feed" * 10
ARGS = [
    "evaluate",
    "--split",
    "test",
    "--candidate",
    "candidate-1",
    "--players",
    "unopened/players.json",
    "--terminal-reference",
    "unopened/gt.json",
    "--terminal-reference-sha256",
    "a" * 64,
]


def test_missing_terminal_mode_is_rejected_at_the_cli(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit, match="2"):
        evaluate_confirmation.main(ARGS)
    assert "--terminal-mode" in capsys.readouterr().err


@pytest.mark.parametrize("registration", [None, {"commit": "dead" * 10}])
def test_test_scoring_requires_matching_preregistration(
    registration: dict[str, str] | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def unexpected(*_args: object) -> None:
        pytest.fail("Unregistered test reached the evaluator")

    monkeypatch.setattr(evaluate_confirmation, "source_commit", lambda: HEAD)
    monkeypatch.setattr(evaluate_confirmation, "_run", unexpected)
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
        evaluate_confirmation.main(args)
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
    monkeypatch.setattr(evaluate_confirmation, "source_commit", lambda: HEAD)
    calls = []

    def trial(args: Namespace, head: str, registration: str) -> dict[str, str]:
        calls.append(args.split)
        assert args.terminal_mode == ["unconstrained", "match_complete"]
        assert args.candidate == "candidate-1"
        assert head == HEAD
        assert registration == sha256(raw).hexdigest()
        return {"registration": registration}

    monkeypatch.setattr(evaluate_confirmation, "_run", trial)
    assert (
        evaluate_confirmation.main(
            [
                *ARGS,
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
