"""Frozen review choices, historical evidence, and explicit policy boundaries."""

from __future__ import annotations

import argparse
import copy
import importlib
import re
from pathlib import Path
from typing import Any

import pytest

from tests.support.agents_ops.model_pins import (
    CODEX_REVIEW_MODEL,
    OLD_ASTRA,
    OLD_SOL,
    REVIEW_OTHER_MODEL,
    codex_review_config,
    previous_config,
    switched_review_config,
)

OPS = Path(__file__).resolve().parents[3] / ".agents/ops"


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(str(OPS))
    return importlib.import_module("lib.review_settings")


def pins(mode: str = "fixed") -> dict[str, str]:
    return {
        "REVIEW_SELECTION_MODE": mode,
        "REVIEW_SELECTION_POLICY_VERSION": "1",
        "REVIEW_CODEX_ALLOWED_PAIRS": "gpt-6.1-sol:xhigh,gpt-6-astra:xhigh",
        "REVIEW_CODEX_MODEL": "gpt-6-astra",
        "REVIEW_CODEX_EFFORT": "xhigh",
        "REVIEW_CODEX_SERVICE_TIER": "default",
    }


def test_fixed_codex_reviewer_keeps_its_service_tier(
    settings: Any, tmp_path: Path
) -> None:
    policy = settings.load_policy(codex_review_config(tmp_path / "fixed.conf"))
    assert settings.policy_agent(policy) == "codex"
    implicit = settings.choose(policy)
    assert implicit["selected"] == {
        "model": CODEX_REVIEW_MODEL,
        "effort": "xhigh",
        "service_tier": "default",
    }
    assert implicit["specified_by"] == "settings"
    explicit = settings.choose(policy, model=CODEX_REVIEW_MODEL, reason="固定値を明示")
    assert explicit["selected"] == implicit["selected"]
    assert explicit["specified_by"] == "parent_choice"
    with pytest.raises(ValueError, match="allowed pair|fixed"):
        settings.choose(policy, model=REVIEW_OTHER_MODEL, reason="通常の確認")


def test_repository_reviewer_is_sol_and_its_agent_pin_switches_to_opus(
    settings: Any, tmp_path: Path
) -> None:
    policy = settings.load_policy()
    assert policy["mode"] == "fixed"
    assert (policy["version"], settings.policy_agent(policy)) == (2, "codex")
    implicit = settings.choose(policy)
    assert implicit["selected"] == {
        "model": CODEX_REVIEW_MODEL,
        "effort": "xhigh",
        "service_tier": "default",
    }
    assert implicit["specified_by"] == "settings"
    assert settings.validate_selection(implicit) == implicit
    for reason in (None, "", " \n"):
        with pytest.raises(ValueError, match="--model-reason-file"):
            settings.choose(policy, model=REVIEW_OTHER_MODEL, reason=reason)
    for model in (OLD_SOL, OLD_ASTRA):
        with pytest.raises(ValueError, match="allowed pair"):
            settings.choose(policy, model=model, effort="xhigh", reason="旧モデル")
    # The Opus pins already sit in agents.conf: REVIEW_AGENT alone switches.
    opus = settings.load_policy(
        switched_review_config(tmp_path / "opus.conf", "claude")
    )
    assert (opus["version"], settings.policy_agent(opus)) == (2, "claude")
    # Claude has no service tier: the choice holds exactly the model/effort pair.
    assert settings.choose(opus)["selected"] == {
        "model": "claude-opus-5-5",
        "effort": "xhigh",
    }


def test_fixed_effort_stays_pinned_when_select_would_be_ambiguous(
    settings: Any,
) -> None:
    data = pins()
    data["REVIEW_CODEX_ALLOWED_PAIRS"] += ",gpt-6-astra:high"
    assert (
        settings.choose(settings.policy_from_pins(data))["selected"]["effort"]
        == "xhigh"
    )
    data["REVIEW_SELECTION_MODE"] = "select"
    with pytest.raises(ValueError, match="unambiguous"):
        settings.choose(
            settings.policy_from_pins(data), model="gpt-6-astra", reason="比較確認"
        )


@pytest.mark.parametrize("model", ["gpt-6.1-sol", "gpt-6-astra"])
def test_select_requires_a_reason_and_an_allowed_pair(
    settings: Any, model: str
) -> None:
    policy = settings.policy_from_pins(pins("select"))
    with pytest.raises(ValueError, match="reason"):
        settings.choose(policy, model=model)
    selected = settings.choose(policy, model=model, reason="対象の難しさを確認")
    assert selected["selected"]["model"] == model
    assert selected["selected"]["effort"] == "xhigh"
    with pytest.raises(ValueError, match="allowed"):
        settings.choose(policy, model=model, effort="max", reason="不許可の組")


def test_human_constraint_cannot_be_overridden_by_parent(settings: Any) -> None:
    policy = settings.policy_from_pins(pins("select"))
    args = {
        "human_model": "gpt-6-astra",
        "human_reference": "人間の元指示を親が確認済み",
        "reason": "人間の明示指定",
    }
    chosen = settings.choose(policy, **args)
    assert chosen["selected"]["model"] == "gpt-6-astra"
    assert chosen["specified_by"] == "human_instruction"
    with pytest.raises(ValueError, match="human"):
        settings.choose(policy, model="gpt-6.1-sol", **args)


def test_human_source_preserves_effort_when_model_is_inferred(settings: Any) -> None:
    chosen = settings.choose(
        settings.policy_from_pins(pins()),
        model="gpt-6-astra",
        specified_by="human_instruction",
        human_effort="xhigh",
        human_reference="人間の明示effortを確認済み",
        reason="人間の指定",
    )
    # Matching the fixed choice must not erase the explicit human constraint.
    assert chosen["human"] == {
        "model": "gpt-6-astra",
        "effort": "xhigh",
        "reference": "人間の明示effortを確認済み",
    }
    assert chosen["selected"]["effort"] == "xhigh"


def test_human_source_rejects_parent_effort_conflict(settings: Any) -> None:
    with pytest.raises(ValueError, match="parent effort contradicts"):
        settings.choose(
            settings.policy_from_pins(pins()),
            model="gpt-6-astra",
            effort="xhigh",
            specified_by="human_instruction",
            human_effort="max",
            human_reference="人間の元指定はmax",
            reason="親による上書きは認めない",
        )


def test_human_source_rejects_disallowed_effort(settings: Any) -> None:
    with pytest.raises(ValueError, match="allowed pair"):
        settings.choose(
            settings.policy_from_pins(pins()),
            model="gpt-6-astra",
            specified_by="human_instruction",
            human_effort="max",
            human_reference="人間の元指定はmax",
            reason="不許可の指定は拒否する",
        )


def test_parent_arguments_preserve_human_review_effort(
    settings: Any, tmp_path: Path
) -> None:
    choice = importlib.import_module("parent.review_choice")
    reason = tmp_path / "reason.md"
    reason.write_text("人間の明示指定を優先する")
    parser = argparse.ArgumentParser()
    choice.add_arguments(parser)
    args = parser.parse_args(
        [
            "--review-model-source",
            "human_instruction",
            "--review-model",
            "gpt-6-astra",
            "--human-review-effort",
            "max",
            "--human-model-reference",
            "人間の元指示を確認済み",
            "--model-reason-file",
            str(reason),
        ]
    )
    # This path reads policy/reason and binds CLI arguments only; it creates no
    # parent request, runtime or GitHub operation.
    with pytest.raises(ValueError, match="allowed pair"):
        choice.selection(None, args)


@pytest.mark.parametrize("bad", ["missing", "coverage", "approval", "duplicate"])
def test_handoff_candidate_envelope_cannot_claim_coverage_or_approval(
    settings: Any, bad: str
) -> None:
    candidate = {
        "status": "candidate_only",
        "source_run": "parent-1-" + "a" * 32,
        "validation": {
            **{
                key: "a" * 64
                for key in (
                    "source_request_sha256",
                    "source_execution_sha256",
                    "source_result_sha256",
                    "runtime_sha256",
                    "events_sha256",
                    "final_sha256",
                    "output_sha256",
                )
            },
            "current_prs": [],
        },
        "cross_findings": [],
        "prs": [{"number": 100, "findings": [], "evidence_waits": []}],
    }
    handoff: dict[str, Any] = {
        "source_run": candidate["source_run"],
        "source_request_sha256": "a" * 64,
        "source_result_sha256": "a" * 64,
        "scope": "追加確認",
        "candidates": [candidate],
    }
    if bad == "missing":
        del handoff["candidates"]
    elif bad == "coverage":
        handoff["candidates"][0]["prs"][0]["coverage"] = "reviewed"
    elif bad == "approval":
        handoff["candidates"][0]["status"] = "approved"
    else:
        handoff["candidates"].append(copy.deepcopy(candidate))
    with pytest.raises(ValueError):
        settings.choose(settings.policy_from_pins(pins()), handoff=handoff)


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
        "REVIEW_SELECTION_MODE": "fixed",
        "REVIEW_SELECTION_POLICY_VERSION": "2",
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
            settings.validate_policy(policy)
        return
    with pytest.raises(ValueError):
        settings.policy_from_pins(data)


def test_frozen_selection_keeps_its_reviewer_across_the_switch(
    settings: Any, tmp_path: Path
) -> None:
    # A request frozen under the version-1 Codex policy stays valid history.
    codex = settings.choose(
        settings.load_policy(previous_config(tmp_path / "previous.conf")),
        model=OLD_SOL,
        reason="保存済みの選択",
    )
    assert settings.validate_selection(codex) == codex
    assert settings.policy_agent(codex["policy"]) == "codex"
    claude = settings.choose(settings.policy_from_pins(claude_pins()))
    assert settings.policy_agent(claude["policy"]) == "claude"
    # Selected settings must match the frozen policy's reviewer exactly.
    for selection, selected in (
        (claude, {**claude["selected"], "service_tier": "default"}),
        (codex, {"model": OLD_SOL, "effort": "xhigh"}),
    ):
        changed = {**selection, "selected": selected}
        with pytest.raises(ValueError, match="fields"):
            settings.validate_selection(changed)


def test_runner_never_launches_another_reviewer_than_configured(
    settings: Any,
) -> None:
    both = {**pins(), **claude_pins()}
    claude = settings.choose(settings.policy_from_pins(claude_pins()))
    assert settings.runner_selection(both, "claude", claude, None) == (
        claude["selected"],
        False,
    )
    assert settings.runner_selection(both, "claude", None, None) == (
        claude["selected"],
        False,
    )
    with pytest.raises(ValueError, match="different reviewer agent"):
        settings.runner_selection(both, "codex", claude, None)
    with pytest.raises(ValueError, match="configured reviewer agent is claude"):
        settings.runner_selection(both, "codex", None, None)


def test_saved_codex_review_continues_only_through_its_continuation_pin(
    settings: Any,
) -> None:
    saved = {"model": OLD_SOL, "effort": "xhigh", "service_tier": "default"}
    data = {**pins(), **claude_pins()}
    with pytest.raises(ValueError, match="configured reviewer agent is claude"):
        settings.runner_selection(data, "codex", None, saved)
    data["REVIEW_CODEX_CONTINUATION_PAIRS"] = f"{OLD_SOL}:xhigh"
    assert settings.runner_selection(data, "codex", None, saved) == (saved, True)
    assert settings.continuation_pin("codex") == "REVIEW_CODEX_CONTINUATION_PAIRS"


@pytest.mark.parametrize(
    "agent,profile,mode",
    [
        ("codex", None, "write"),
        ("claude", None, "write"),
        ("claude", "ops_report", "read-only"),
        ("codex", "ops_scout", "read-only"),
        ("codex", "issue_judgement", "read-only"),
    ],
)
def test_unrelated_profiles_ignore_review_policy_and_keep_argv_and_resume_contract(
    settings: Any, tmp_path: Path, agent: str, profile: str | None, mode: str
) -> None:
    runner = importlib.import_module("lib.agent_settings")
    base = runner.resolve(runner.DEFAULT_CONFIG, agent, profile, None, None, mode)
    config = tmp_path / "changed.conf"
    config.write_text(
        re.sub(
            r'^REVIEW_SELECTION_MODE="[^"]*"$',
            'REVIEW_SELECTION_MODE="invalid"',
            runner.DEFAULT_CONFIG.read_text(),
            flags=re.MULTILINE,
        )
    )
    changed = runner.resolve(config, agent, profile, None, None, mode)
    for session in (None, "existing-session"):
        assert runner.command(
            base, mode, tmp_path, tmp_path / "out", session, []
        ) == runner.command(changed, mode, tmp_path, tmp_path / "out", session, [])
    assert runner.execution_contract({"settings": base}) == runner.execution_contract(
        {"settings": changed}
    )


def test_agy_and_explanation_pins_do_not_depend_on_review_policy(
    settings: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.syspath_prepend(str(OPS / "lib"))
    agy = importlib.import_module("agy_headless")
    runner = importlib.import_module("lib.agent_settings")
    config = tmp_path / "changed.conf"
    config.write_text(
        re.sub(
            r'^REVIEW_SELECTION_MODE="[^"]*"$',
            'REVIEW_SELECTION_MODE="invalid"',
            runner.DEFAULT_CONFIG.read_text(),
            flags=re.MULTILINE,
        )
    )
    assert agy.load_config(config) == agy.load_config(runner.DEFAULT_CONFIG)
    assert (
        runner.read_pins(config)["AGY_VERSION"]
        == runner.read_pins(runner.DEFAULT_CONFIG)["AGY_VERSION"]
    )
