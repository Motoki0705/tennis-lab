"""How ``tl lead`` reads the answer of the assignment registry's CLI.

Contract: the exit status alone never decides. A refusal that wrote nothing is
a refusal. A failure after written effects is settled from the registry's own
listing: the assignment took effect (applied, problems shown), it did not
(incomplete, the written effects shown), or the listing cannot be read
(uncertain). Miss we guard against: answering "refused" while the registry has
already moved the assignment, which leaves the lead without its local record.
Layer: unit. The registry CLI is replaced by canned process results; its real
behaviour is covered by tests/e2e/agents_ops/test_lead_assignment.py.
Cost: milliseconds per case.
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
def registry(monkeypatch: pytest.MonkeyPatch) -> Any:
    """``lead.assignment`` whose registry CLI answers from ``registry.answers``."""
    monkeypatch.syspath_prepend(str(OPS))
    module = importlib.import_module("lead.assignment")
    context = importlib.import_module("runtime.context")
    monkeypatch.setattr(
        context, "child_command", lambda *args: SimpleNamespace(argv=list(args))
    )
    answers: dict[str, tuple[int, Any]] = {}

    def run(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        name = next(word for word in answers if word in argv)
        code, body = answers[name]
        text = body if isinstance(body, str) else json.dumps(body)
        return subprocess.CompletedProcess(argv, code, text if code == 0 else "", text)

    monkeypatch.setattr(module.subprocess, "run", run)
    return SimpleNamespace(module=module, answers=answers)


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

    answer = registry.module._registry("o/r", 5, *command)

    assert answer["_exit_code"] == 2 and answer["applied"] == EFFECTS
    # The caller reports it as applied with problems, never as a clean success.
    assert registry.module._integration(answer)["exit_code"] == 1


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
        registry.module._registry("o/r", 5, *command)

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
