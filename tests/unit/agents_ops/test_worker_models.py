"""Implementation model choices share the runner config and continuation policy."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from tests.support.agents_ops.model_pins import (
    OLD_ASTRA,
    OLD_SOL,
    REVIEW_FIXED_MODEL,
    WORKER_ALTERNATE_MODEL,
    WORKER_DEFAULT_MODEL,
    WORKER_SOL_MODEL,
)


def test_implementation_choices_follow_runner_config_without_parser_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ops = Path(__file__).resolve().parents[3] / ".agents/ops"
    monkeypatch.syspath_prepend(str(ops))
    settings = importlib.import_module("lib.agent_settings")
    config = tmp_path / "agents.conf"
    config.write_text(
        (ops / "lib/agents.conf")
        .read_text()
        .replace(
            f'\nCODEX_MODEL="{WORKER_DEFAULT_MODEL}"', '\nCODEX_MODEL="configured-sol"'
        )
        # The new default must itself be an allowed pair.
        .replace(
            '\nCODEX_ALLOWED_PAIRS="', '\nCODEX_ALLOWED_PAIRS="configured-sol:max,'
        )
    )

    def selected(model: str | None, previous: str | None = None) -> str:
        value = settings.resolve(
            config, "codex", None, model, None, "write", saved_model=previous
        )
        return str(value["selected"]["model"])

    assert selected(None) == "configured-sol"
    assert selected(WORKER_SOL_MODEL) == WORKER_SOL_MODEL
    assert selected(None, OLD_SOL) == OLD_SOL
    with pytest.raises(ValueError, match="continuation-only"):
        selected(OLD_SOL)
    for model in (OLD_ASTRA, WORKER_ALTERNATE_MODEL):
        with pytest.raises(ValueError, match="implementation model is not configured"):
            selected(None, model)

    cli = importlib.import_module("lead.cli").parser()
    args = [
        "worker",
        "start",
        "--issue",
        "1",
        "--name",
        "fixture",
        "--prompt-file",
        "task.md",
    ]
    assert cli.parse_args(args).model is None
    assert (
        cli.parse_args([*args, "--model", "configured-sol"]).model == "configured-sol"
    )
    # The actual runner resolver sees the same new pins; profile pins stay separate.
    assert settings.resolve(config, "codex", None, "configured-sol", None, "write")[
        "selected"
    ] == {
        "model": "configured-sol",
        "effort": "max",
        "service_tier": "default",
    }
    assert settings.resolve(config, "codex", "review", None, None, "read-only")[
        "selected"
    ] == {
        "model": REVIEW_FIXED_MODEL,
        "effort": "max",
        "service_tier": "default",
    }
