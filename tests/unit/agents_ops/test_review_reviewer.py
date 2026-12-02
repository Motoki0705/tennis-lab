"""The formal reviewer is the frozen policy's agent, before and after its switch."""

from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
from typing import Any

import pytest

from tests.support.agents_ops.model_pins import (
    OLD_SOL,
    previous_config,
    switched_review_config,
)

OPS = Path(__file__).resolve().parents[3] / ".agents/ops"


@pytest.fixture
def modules(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(str(OPS))
    return (
        importlib.import_module("lib.review_settings"),
        importlib.import_module("lib.ops_review.parent_review_impl"),
        importlib.import_module("lib.ops_review.merge_gate_impl"),
    )


def runtime_record(launch: Path, selection: dict[str, Any], agent: str) -> Any:
    runtime = launch / "agent-runtime"
    return {
        "final_path": str(runtime / "final.md"),
        "run_dir": str(runtime),
        "prompt_sha256": hashlib.sha256(
            (launch / "prompt.md").read_bytes()
        ).hexdigest(),
        "contract": {
            "mode": "read-only",
            "review_selection": selection,
            "settings": {"agent": agent, "profile": "review"},
        },
    }


@pytest.mark.parametrize("frozen", ["codex_before_switch", "claude"])
def test_saved_runtime_must_come_from_the_frozen_policys_reviewer(
    modules: Any, tmp_path: Path, frozen: str
) -> None:
    settings, impl, _ = modules
    (tmp_path / "prompt.md").write_text("review prompt")
    if frozen == "claude":
        opus = switched_review_config(tmp_path / "opus.conf", "claude")
        agent, selection = "claude", settings.choose(settings.load_policy(opus))
    else:
        # A review launched before the switch is still collected as its own run.
        agent, selection = (
            "codex",
            settings.choose(
                settings.load_policy(previous_config(tmp_path / "previous.conf")),
                model=OLD_SOL,
                reason="保存済みの選択",
            ),
        )
    materials = {"review_selection": selection}
    impl.require_matching_runtime(
        tmp_path, materials, runtime_record(tmp_path, selection, agent)
    )
    other = {"claude": "codex", "codex": "claude"}[agent]
    with pytest.raises(ValueError, match="does not match"):
        impl.require_matching_runtime(
            tmp_path, materials, runtime_record(tmp_path, selection, other)
        )


def test_review_usage_totals_claude_input_like_codex(modules: Any) -> None:
    _, _, gate = modules

    def record(agent: str, usage: dict[str, int] | None) -> dict[str, Any]:
        return {
            "contract": {"settings": {"agent": agent}},
            "runtime": {"usage": {"value": usage}},
        }

    # Codex counts cached input inside input_tokens.
    assert gate.review_tokens(
        record(
            "codex",
            {"input_tokens": 100, "cached_input_tokens": 60, "output_tokens": 7},
        )
    ) == {"input_tokens": 100, "cached_input_tokens": 60, "output_tokens": 7}
    # Claude reports cache reads and writes apart from input_tokens.
    claude = {
        "input_tokens": 10,
        "cache_creation_input_tokens": 30,
        "cache_read_input_tokens": 60,
        "output_tokens": 7,
    }
    assert gate.review_tokens(record("claude", claude)) == {
        "input_tokens": 100,
        "cached_input_tokens": 60,
        "output_tokens": 7,
    }
    del claude["cache_creation_input_tokens"]
    assert gate.review_tokens(record("claude", claude))["input_tokens"] is None
    assert gate.review_tokens(record("claude", None)) == {
        "input_tokens": None,
        "cached_input_tokens": None,
        "output_tokens": None,
    }
