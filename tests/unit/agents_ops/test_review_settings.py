"""Frozen review choices, historical evidence, and explicit policy boundaries."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pytest

from tests.support.agents_ops.model_pins import (
    OLD_SOL,
    switched_review_config,
)

OPS = Path(__file__).resolve().parents[3] / ".agents/ops"


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(str(OPS))
    return importlib.import_module("lib.review_settings")


def pins() -> dict[str, str]:
    return {
        "REVIEW_AGENT": "codex",
        "REVIEW_CODEX_ALLOWED_PAIRS": "gpt-6.1-sol:xhigh,gpt-6-astra:xhigh",
        "REVIEW_CODEX_MODEL": "gpt-6-astra",
        "REVIEW_CODEX_EFFORT": "xhigh",
        "REVIEW_CODEX_SERVICE_TIER": "default",
    }


def test_repository_reviewer_is_astra_and_its_agent_pin_switches_to_opus(
    settings: Any, tmp_path: Path
) -> None:
    policy = settings.load_policy()
    assert policy["agent"] == "codex"
    assert policy["fixed"] == {
        "model": "gpt-6.3-astra",
        "effort": "max",
        "service_tier": "default",
    }
    # The Opus pins already sit in agents.conf: REVIEW_AGENT alone switches.
    opus = settings.load_policy(
        switched_review_config(tmp_path / "opus.conf", "claude")
    )
    assert opus["agent"] == "claude"
    # Claude has no service tier: the choice holds exactly the model/effort pair.
    assert opus["fixed"] == {
        "model": "claude-opus-5-5",
        "effort": "xhigh",
    }


@pytest.mark.parametrize(
    "mutation", ["mode", "version", "missing", "duplicate", "pair"]
)
def test_invalid_review_policy_is_never_replaced_with_defaults(
    settings: Any, mutation: str
) -> None:
    data = pins()
    if mutation == "mode":
        data["REVIEW_SELECTION_MODE"] = "automatic"
    elif mutation == "version":
        data["REVIEW_SELECTION_POLICY_VERSION"] = "3"
    elif mutation == "missing":
        del data["REVIEW_CODEX_ALLOWED_PAIRS"]
    elif mutation == "duplicate":
        data["REVIEW_CODEX_ALLOWED_PAIRS"] += ",gpt-6-astra:xhigh"
    else:
        data["REVIEW_CODEX_ALLOWED_PAIRS"] = "gpt-6-astra"
    with pytest.raises(ValueError):
        settings.policy_from_pins(data)


def claude_pins() -> dict[str, str]:
    return {
        "REVIEW_AGENT": "claude",
        "REVIEW_CLAUDE_MODEL": "claude-opus-5-5",
        "REVIEW_CLAUDE_EFFORT": "xhigh",
        "REVIEW_CLAUDE_ALLOWED_PAIRS": "claude-opus-5-5:xhigh",
    }


@pytest.mark.parametrize(
    "mutation", ["no_agent", "unknown_agent", "other_agent_pins", "service_tier"]
)
def test_agent_policy_reads_only_its_reviewer_pins(
    settings: Any, mutation: str
) -> None:
    data = claude_pins()
    if mutation == "no_agent":
        del data["REVIEW_AGENT"]
    elif mutation == "unknown_agent":
        data["REVIEW_AGENT"] = "agy"
    elif mutation == "other_agent_pins":
        # Another reviewer's pins never stand in for the selected one's.
        data = {**pins(), **data, "REVIEW_AGENT": "codex"}
        del data["REVIEW_CODEX_SERVICE_TIER"]
    else:
        policy = settings.policy_from_pins(data)
        policy["fixed"]["service_tier"] = "default"
        with pytest.raises(ValueError, match="fields"):
            settings.validate_values(policy["fixed"], "claude")
        return
    with pytest.raises(ValueError):
        settings.policy_from_pins(data)


def test_saved_codex_review_continues_only_through_its_continuation_pin(
    settings: Any,
) -> None:
    saved = {"model": OLD_SOL, "effort": "xhigh", "service_tier": "default"}
    data = {**pins(), **claude_pins()}
    with pytest.raises(ValueError, match="configured reviewer agent is claude"):
        settings.runner_selection(data, "codex", saved)
    data["REVIEW_CODEX_CONTINUATION_PAIRS"] = f"{OLD_SOL}:xhigh"
    assert settings.runner_selection(data, "codex", saved) == (saved, True)
    assert settings.continuation_pin("codex") == "REVIEW_CODEX_CONTINUATION_PAIRS"
