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
    monkeypatch.setattr(settings, "DEFAULT_CONFIG", config)
    repo_choices = settings.implementation_models(ops / "lib/agents.conf")
    assert settings.implementation_models() == ("configured-sol", *sorted(repo_choices))
    assert settings.implementation_model(None) == "configured-sol"
    assert settings.implementation_model(WORKER_SOL_MODEL) == WORKER_SOL_MODEL
    assert settings.implementation_model(None, previous=OLD_SOL) == OLD_SOL
    with pytest.raises(ValueError, match="continuation-only"):
        settings.implementation_model(OLD_SOL)
    for model in (OLD_ASTRA, WORKER_ALTERNATE_MODEL):
        with pytest.raises(ValueError, match="implementation model is not configured"):
            settings.implementation_model(None, previous=model)

    cli = importlib.import_module("parent.cli_impl")
    root = cli.parser()
    args = ["--parent", "1", "delegate", "--child", "10"]
    assert root.parse_args(args).model is None
    assert root.parse_args([*args, "--resume"]).model is None
    assert (
        root.parse_args([*args, "--model", "configured-sol"]).model == "configured-sol"
    )

    dispatcher = importlib.import_module("dispatcher.cli_impl").parser()
    args = [
        "start-child",
        "--parent",
        "1",
        "--child",
        "10",
        "--delegation-id",
        "fixture",
        "--prompt-file",
        "task.md",
    ]
    assert (
        dispatcher.parse_args([*args, "--model", "configured-sol"]).model
        == "configured-sol"
    )
    # The actual runner resolver sees the same new pins; profile pins stay separate.
    assert settings.resolve(config, "codex", None, "configured-sol", None, "write")[
        "selected"
    ] == {
        "model": "configured-sol",
        "effort": "max",
        "service_tier": "default",
    }
    review = importlib.import_module("lib.review_settings")
    choice = review.choose(
        review.load_policy(config),
        model=REVIEW_FIXED_MODEL,
        reason="実装workerのモデル設定とは独立した正式レビューの選択を確認する。",
    )
    assert settings.resolve(
        config, "codex", "review", None, None, "read-only", review_selection=choice
    )["selected"] == {
        "model": REVIEW_FIXED_MODEL,
        "effort": "max",
        "service_tier": "default",
    }
