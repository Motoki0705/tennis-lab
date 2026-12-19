"""How ``tl lead`` reads the answer of the assignment registry's CLI.

Contract: the exit status alone never decides. A refusal that wrote nothing is
a refusal. A failure after written effects is settled from the registry's own
listing: the assignment took effect (applied, problems shown), it did not
(incomplete, the written effects shown), or the listing cannot be read
(uncertain). Miss we guard against: answering "refused" while the registry has
already moved the assignment, which leaves the lead without its local record.
Exercise split stdout/stderr failures, case variants, empty --repo and
competing takeover or shown calls during a release.
Also check that private notes never reach the registry, that a checked note
cannot be replaced via its path, and that a successful mutation cannot hide a
log publication failure or its recovery instructions.
Layer: unit. Reuse the canned registry results, recording argv and stdin;
the real CLI is covered by tests/e2e/agents_ops/test_lead_assignment.py.
Cost: fewer than 30 cases, milliseconds per case, no external resources.
"""

from __future__ import annotations

import importlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

OPS = Path(__file__).resolve().parents[3] / ".agents/ops"
EFFECTS = [{"kind": "comment", "state": "confirmed"}]


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    """``lead.assignment`` whose registry CLI answers from ``registry.answers``."""
    monkeypatch.syspath_prepend(str(OPS))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    module = importlib.import_module("lead.assignment")
    answers: dict[str, tuple[int, Any]] = {}
    observations: dict[str, dict[str, Any]] = {}
    calls: list[tuple[list[str], str | None]] = []

    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append((argv, kwargs.get("input")))
        name = next(word for word in answers if word in argv)
        code, body = answers[name]
        text = body if isinstance(body, str) else json.dumps(body)
        stdout = json.dumps(observations[name]) if name in observations else ""
        return subprocess.CompletedProcess(
            argv, code, text if code == 0 else stdout, text
        )

    monkeypatch.setattr(module.subprocess, "run", run)
    return SimpleNamespace(
        module=module, answers=answers, calls=calls, observations=observations
    )


def _listing(*statuses: str) -> tuple[int, Any]:
    rows = [{"repo": "o/r", "parent": 5, "status": status} for status in statuses]
    return 0, {"assignments": rows}


def test_refusal_that_wrote_nothing_is_a_refusal(registry: Any) -> None:
    registry.answers["register"] = (
        2,
        {"reason": "owned by another", "applied": "none"},
    )

    with pytest.raises(registry.module.LeadError) as refused:
        registry.module._registry("o/r", 5, "register")

    assert refused.value.reason == "assignment_refused"
    assert "owned by another" in refused.value.detail


@pytest.mark.parametrize(
    ("command", "held"),
    [
        (("register",), ("active",)),
        (("handoff", "--accept"), ("active",)),
        (("handoff",), ("handoff_pending",)),
        (("release",), ()),
    ],
)
def test_failure_after_the_assignment_took_effect_is_applied(
    registry: Any, command: tuple[str, ...], held: tuple[str, ...]
) -> None:
    registry.answers[command[0]] = (
        2,
        {"reason": "follow-up failed", "applied": EFFECTS},
    )
    registry.answers["assignments"] = _listing(*held)
    if command in (("handoff",), ("release",)):
        registry.observations[command[0]] = {
            "assignment_observed": held[0] if held else "released",
            "publication_error": "publication_failed",
        }

    answer = registry.module._registry("O/R", 5, *command)

    assert answer["_exit_code"] == 2 and answer["applied"] == EFFECTS
    # The caller reports it as applied with problems, never as a clean success.
    result = registry.module._integration(answer)
    assert result["exit_code"] == 1
    if registry.observations:
        assert "assignments" in registry.calls[-1][0]
        problems = result["applied_with_problems"]
        assert problems["registry_reason"] == "follow-up failed"
        assert problems["publication_error"] == "publication_failed"


@pytest.mark.parametrize(
    ("command", "held"),
    [
        (("register",), ()),
        (("handoff", "--accept"), ("handoff_pending",)),
        (("release",), ("active",)),
    ],
)
def test_failure_before_the_assignment_took_effect_is_incomplete(
    registry: Any, command: tuple[str, ...], held: tuple[str, ...]
) -> None:
    registry.answers[command[0]] = (2, {"reason": "write failed", "applied": EFFECTS})
    registry.answers["assignments"] = _listing(*held)

    with pytest.raises(registry.module.LeadError) as refused:
        registry.module._registry("O/R", 5, *command)

    assert refused.value.reason == "assignment_incomplete"
    assert refused.value.extra["registry"]["applied"] == EFFECTS


def test_unreadable_listing_after_a_partial_failure_is_uncertain(registry: Any) -> None:
    registry.answers["register"] = (2, {"reason": "write failed", "applied": EFFECTS})
    registry.answers["assignments"] = (2, "registry is locked")

    with pytest.raises(registry.module.LeadError) as refused:
        registry.module._registry("o/r", 5, "register")

    assert refused.value.reason == "assignment_uncertain"
    assert "write failed" in refused.value.detail


def test_partial_failure_of_a_command_that_keeps_the_assignment_is_a_refusal(
    registry: Any,
) -> None:
    registry.answers["summary"] = (2, {"reason": "display failed", "applied": EFFECTS})

    with pytest.raises(registry.module.LeadError) as refused:
        registry.module._registry("o/r", 5, "summary", "--text", "要約")

    assert refused.value.reason == "assignment_refused"
    assert refused.value.extra["registry"]["applied"] == EFFECTS


@pytest.mark.parametrize(
    ("command", "text"),
    [
        (["handoff"], "検証ログは /home/example/private/run.log"),
        (["handoff", "--accept"], "POSTGRES_PASSWORD=dummy-value"),
        (["finish"], "Authorization: Bearer dummy-value"),
        (["finish"], "Authorization: Basic ZHVtbXk6ZHVtbXk="),
        (["handoff"], "AWS_SECRET_ACCESS_KEY=dummy"),
        (["handoff", "--accept"], "psql --password dummy"),
        (["finish"], "保存先は%2Ftmp%2Flead%2Freviews%2F001"),
        (["handoff"], "確認には非公開の識別子を使用"),
    ],
)
def test_private_note_is_refused_before_contacting_the_registry(
    registry: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: list[str],
    text: str,
) -> None:
    monkeypatch.setenv("CODEX_THREAD_ID", "非公開の識別子")
    note = tmp_path / "note.md"
    note.write_text(text, encoding="utf-8")
    args = (
        importlib.import_module("lead.cli")
        .parser()
        .parse_args([*command, "5", "--repo", "o/r", "--note-file", str(note)])
    )

    with pytest.raises(registry.module.LeadError) as refused:
        args.handler(args)

    assert refused.value.reason == "unsafe_note"
    assert text not in refused.value.detail
    assert registry.calls == []


def test_only_the_checked_note_is_forwarded(
    registry: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    note = tmp_path / "note.md"
    public = "PR #8 のレビュー完了。\n次は src/tasks の確認。"
    note.write_text(public, encoding="utf-8")
    registry.answers["handoff"] = (0, {})
    original = registry.module._registry

    def replace_note(*args: Any, **kwargs: Any) -> Any:
        note.write_text("password=dummy-value", encoding="utf-8")
        return original(*args, **kwargs)

    monkeypatch.setattr(registry.module, "_registry", replace_note)
    registry.module.handoff(
        SimpleNamespace(
            repo="o/r",
            issue=5,
            note_file=note,
            accept=False,
            recover=False,
            summary=None,
        )
    )
    ((argv, stdin),) = registry.calls
    assert argv[argv.index("--note-file") + 1] == "-"
    assert stdin == public
    assert str(note) not in argv and public not in argv


@pytest.mark.parametrize(
    "publication",
    [
        {
            "publication_error": "publication_failed",
            "publication_recovery": {"actor": "timer"},
        },
        {
            "remaining_publications": [
                {"kind": "decision_log", "unpublished_count": 1}
            ],
            "decision_resume_command": "parent --parent 5 publish-decision-log",
        },
        {
            "publication_inventory_error": "journal_unavailable",
            "publication_exit": {
                "error": "journal_unavailable",
                "resume_command": "retry",
            },
        },
    ],
)
def test_applied_assignment_keeps_publication_problems_and_recovery(
    registry: Any, publication: dict[str, Any]
) -> None:
    registry.answers["summary"] = (0, {"parent_action_applied": True, **publication})
    result = registry.module.summary(SimpleNamespace(repo="o/r", issue=5, text="確認"))
    assert result["status"] == "updated"
    assert result["applied_with_problems"] == publication
    assert result["exit_code"] == 1


def test_completed_publication_does_not_report_a_problem(registry: Any) -> None:
    result = registry.module._integration(
        {
            "_exit_code": 0,
            "remaining_publications": [],
            "publication_exit": {"error": None},
        }
    )
    assert "applied_with_problems" not in result and "exit_code" not in result


def test_invalid_state_prevents_registration(
    registry: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".git").mkdir()
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    registry.answers["register"] = (0, {"parent_action_applied": True})
    with pytest.raises(registry.module.LeadError) as refused:
        registry.module.start(SimpleNamespace(repo="o/r", issue=5, summary=None))
    assert refused.value.reason == "state_in_worktree"
    assert not registry.calls


def test_empty_repo_never_registers_on_origin(
    registry: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(registry.module, "repo_slug", lambda cwd: "o/r")
    registry.answers["register"] = (0, {})
    args = (
        importlib.import_module("lead.cli")
        .parser()
        .parse_args(["start", "5", "--repo", ""])
    )
    with pytest.raises(registry.module.LeadError) as refused:
        args.handler(args)
    assert refused.value.reason == "invalid_repo"
    assert not registry.calls


def test_finish_excludes_takeover_and_shown_until_recorded(
    registry: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lead = registry.module
    note = tmp_path / "note.md"
    note.write_text("評価完了", encoding="utf-8")
    args = SimpleNamespace(
        repo="o/r",
        issue=5,
        summary=None,
        note_file=note,
        accept=True,
        recover=False,
        what="結果",
        url=None,
    )
    registry.answers.update(register=(0, {}), release=(0, {}), handoff=(0, {}))
    lead.start(args)
    lead.shown(args)
    original = lead._registry

    def during_release(
        repo: str, issue: int, command: str, *rest: str, **kwargs: Any
    ) -> Any:
        answer = original(repo, issue, command, *rest, **kwargs)
        if command == "release":
            for operation in (lead.handoff, lead.shown):
                with pytest.raises(lead.LeadError) as busy:
                    operation(args)
                assert busy.value.reason == "assignment_in_progress"
        return answer

    monkeypatch.setattr(lead, "_registry", during_release)
    lead.finish(args)
    assert lead.status(args)["finished_at"] is not None
    lead.handoff(args)
    current = lead.status(args)
    assert current["finished_at"] is None and current["shown"] == []
