"""Implementation workers start only with an explicit model:effort pair.

Contract: ``CODEX_ALLOWED_PAIRS`` in agents.conf is the one list of pairs a new
implementation worker (``--agent codex``, no profile) may start with. A missing
``--model``/``--effort`` is filled from ``CODEX_MODEL``/``CODEX_EFFORT`` before
the same check, and an unlisted pair is refused before launch with the list in
the message. Codex CLI silently substitutes efforts a model does not support, so
nothing outside the list (ultra, persistent, unknown values) may pass.

Regressions guarded: a non-max effort refused again by the old max-only rule; a
worker started at a non-max effort losing that effort on continuation; the old
parent's ``--model`` choices drifting from what the runner accepts; a broken or
stale worker policy (default pair outside the list, overlap with continuation-
only models, the replaced ``CODEX_SELECTABLE_MODELS``) being accepted silently;
the worker policy leaking into review or other profiles.

Layer: pure ``agent_settings`` calls on tmp copies of the repository config (no
subprocess). The runner's own effort retention on resume is exercised once end
to end in ``tests/e2e/agents_ops/test_agent_runtime.py``. Reuses the repository
pins from ``tests/support/agents_ops/model_pins.py``. Each case is milliseconds.
"""

from __future__ import annotations

import importlib
import re
from pathlib import Path
from typing import Any

import pytest

from tests.support.agents_ops.model_pins import (
    CONFIG,
    OLD_ASTRA,
    OLD_SOL,
    REVIEW_FIXED_MODEL,
    WORKER_DEFAULT_EFFORT,
    WORKER_DEFAULT_MODEL,
    WORKER_SOL_MODEL,
    pin,
)

OPS = Path(__file__).resolve().parents[3] / ".agents/ops"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
REPAIR = {"schema_version": 1, "repair_id": "ci-1", "pr": 42}


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(str(OPS))
    return importlib.import_module("lib.agent_settings")


def edited(tmp_path: Path, **pins: str | None) -> Path:
    """The repository config with whole pin lines replaced (None removes)."""
    lines = [
        line
        for line in CONFIG.read_text().splitlines()
        if line.partition("=")[0] not in pins
    ]
    lines += [f'{key}="{value}"' for key, value in pins.items() if value is not None]
    path = tmp_path / "agents.conf"
    path.write_text("\n".join(lines) + "\n")
    return path


def worker(settings: Any, model: str | None, effort: str | None, **kwargs: Any) -> Any:
    return settings.resolve(CONFIG, "codex", None, model, effort, "write", **kwargs)


def test_repository_pairs_are_the_explicit_list_and_parent_choices(
    settings: Any,
) -> None:
    pairs = {
        *(
            (model, effort)
            for model in (WORKER_DEFAULT_MODEL, WORKER_SOL_MODEL)
            for effort in EFFORTS
        ),
        ("gpt-5.6-sol", "max"),
    }
    assert settings.implementation_pairs() == tuple(sorted(pairs))
    # Parent CLIs pass only --model, paired with CODEX_EFFORT by the runner.
    assert WORKER_DEFAULT_EFFORT == "max"
    choices = settings.implementation_models()
    assert choices == (WORKER_DEFAULT_MODEL, "gpt-5.6-sol", WORKER_SOL_MODEL)
    for model in choices:
        assert settings.implementation_model(model) == model
    default = worker(settings, None, None)
    assert default["selected"] == {
        "model": WORKER_DEFAULT_MODEL,
        "effort": "max",
        "service_tier": "default",
    }
    assert default["overrides"] == {} and "model_continuation" not in default


@pytest.mark.parametrize("model", [WORKER_DEFAULT_MODEL, WORKER_SOL_MODEL])
@pytest.mark.parametrize("effort", EFFORTS)
def test_new_worker_runs_each_listed_pair_as_selected(
    settings: Any, model: str, effort: str
) -> None:
    resolved = worker(settings, model, effort)
    assert resolved["selected"] == {
        "model": model,
        "effort": effort,
        "service_tier": "default",
    }
    assert resolved["overrides"] == {"model": model, "effort": effort}
    assert "model_continuation" not in resolved


@pytest.mark.parametrize(
    ("model", "effort", "diagnostic"),
    [
        ("gpt-5.6-sol", "low", "pair is not allowed: gpt-5.6-sol:low"),
        (WORKER_DEFAULT_MODEL, "ultra", "pair is not allowed: gpt-6.3-astra:ultra"),
        (WORKER_DEFAULT_MODEL, "persistent", "pair is not allowed"),
        (WORKER_SOL_MODEL, "ultra", "pair is not allowed: gpt-6.2-sol:ultra"),
        (WORKER_SOL_MODEL, "minimal", "pair is not allowed"),
        ("gpt-9-unknown", "max", "model is not configured: gpt-9-unknown"),
        (OLD_ASTRA, None, "model is not configured"),
        (OLD_SOL, None, "continuation-only: gpt-6.1-sol"),
        (OLD_SOL, "max", "continuation-only"),
    ],
)
def test_unlisted_selection_is_refused_with_the_allowed_list(
    settings: Any, model: str, effort: str | None, diagnostic: str
) -> None:
    listed = ",".join(f"{m}:{e}" for m, e in settings.implementation_pairs())
    with pytest.raises(ValueError, match=re.escape(diagnostic)) as error:
        worker(settings, model, effort)
    assert f"CODEX_ALLOWED_PAIRS: {listed}" in str(error.value)


def test_single_override_is_completed_from_the_defaults_then_checked(
    settings: Any, tmp_path: Path
) -> None:
    only_effort = worker(settings, None, "low")
    assert only_effort["selected"]["model"] == WORKER_DEFAULT_MODEL
    assert only_effort["selection_sources"]["model"] == "CODEX_MODEL"
    assert only_effort["overrides"] == {"effort": "low"}
    only_model = worker(settings, WORKER_SOL_MODEL, None)
    assert only_model["selected"]["effort"] == "max"
    assert only_model["selection_sources"]["effort"] == "CODEX_EFFORT"
    # The filled-in default makes the pair, so the same --effort can be refused.
    config = edited(
        tmp_path,
        CODEX_MODEL="gpt-5.6-sol",
        CODEX_ALLOWED_PAIRS="gpt-5.6-sol:max,gpt-6.3-astra:low",
    )
    with pytest.raises(ValueError, match="gpt-5.6-sol:low"):
        settings.resolve(config, "codex", None, None, "low", "write")
    assert (
        settings.resolve(config, "codex", None, "gpt-6.3-astra", "low", "write")[
            "selected"
        ]["effort"]
        == "low"
    )
    with pytest.raises(ValueError, match="gpt-6.3-astra:max"):
        settings.resolve(config, "codex", None, "gpt-6.3-astra", None, "write")
    assert settings.implementation_models(config) == ("gpt-5.6-sol",)


@pytest.mark.parametrize(
    ("pins", "diagnostic"),
    [
        (
            {"CODEX_ALLOWED_PAIRS": "gpt-6.3-astra:low,gpt-6.2-sol:max"},
            "default CODEX_MODEL:CODEX_EFFORT gpt-6.3-astra:max is not in",
        ),
        ({"CODEX_ALLOWED_PAIRS": None}, "must set CODEX_ALLOWED_PAIRS"),
        (
            {"CODEX_ALLOWED_PAIRS": "gpt-6.3-astra:max,gpt-6.3-astra:max"},
            "repeats a pair",
        ),
        ({"CODEX_ALLOWED_PAIRS": "gpt-6.3-astra"}, "invalid CODEX_ALLOWED_PAIRS"),
        (
            {"CODEX_ALLOWED_PAIRS": "gpt-6.3-astra:max,gpt-6.3-astra:ultra"},
            "invalid CODEX_ALLOWED_PAIRS entry: 'gpt-6.3-astra:ultra'",
        ),
        (
            {"CODEX_ALLOWED_PAIRS": "gpt-6.3-astra:max,gpt-6.1-sol:max"},
            "CODEX_ALLOWED_PAIRS and CODEX_CONTINUATION_MODELS overlap",
        ),
        (
            {"CODEX_SELECTABLE_MODELS": "gpt-5.6-sol"},
            "CODEX_SELECTABLE_MODELS is replaced by CODEX_ALLOWED_PAIRS",
        ),
    ],
)
def test_broken_worker_policy_is_refused_even_for_listed_overrides(
    settings: Any, tmp_path: Path, pins: dict[str, str | None], diagnostic: str
) -> None:
    config = edited(tmp_path, **pins)
    with pytest.raises(ValueError, match=re.escape(diagnostic)):
        settings.resolve(config, "codex", None, WORKER_SOL_MODEL, "low", "write")
    with pytest.raises(ValueError, match=re.escape(diagnostic)):
        settings.implementation_models(config)
    # Review and job profiles read only their own pins.
    assert (
        settings.resolve(config, "codex", "review", None, None, "read-only")[
            "selected"
        ]["model"]
        == REVIEW_FIXED_MODEL
    )
    assert settings.resolve(
        config, "codex", "issue_judgement", None, None, "read-only"
    )["selected"]["model"] == pin("ISSUE_JUDGEMENT_CODEX_MODEL")


def test_continuation_keeps_saved_model_and_explicit_effort(settings: Any) -> None:
    """Mirror the runner's resume: saved overrides are passed back unchanged."""
    start = worker(settings, WORKER_SOL_MODEL, "low")
    resumed = worker(
        settings,
        start["overrides"]["model"],
        start["overrides"]["effort"],
        saved_model=start["selected"]["model"],
    )
    assert resumed["selected"] == start["selected"]
    assert settings.session_contract({"settings": resumed}) == (
        settings.session_contract({"settings": start})
    )
    with pytest.raises(ValueError, match="cannot change"):
        worker(settings, WORKER_DEFAULT_MODEL, "low", saved_model=WORKER_SOL_MODEL)
    # A saved pair must still be listed: no substitution with another effort.
    with pytest.raises(ValueError, match="pair is not allowed: gpt-5.6-sol:low"):
        worker(settings, None, "low", saved_model="gpt-5.6-sol")

    legacy = worker(settings, None, None, saved_model=OLD_SOL)
    assert legacy["selected"]["model"] == OLD_SOL
    assert legacy["selected"]["effort"] == "max"
    assert legacy["model_continuation"] == "CODEX_CONTINUATION_MODELS"
    with pytest.raises(ValueError, match="keeps effort max"):
        worker(settings, None, "low", saved_model=OLD_SOL)
    with pytest.raises(ValueError, match="model is not configured"):
        worker(settings, None, None, saved_model=OLD_ASTRA)
    # Retired terminal evidence is still reconciled; others are checked at max.
    for retired in sorted(settings.RETIRED_ASTRA_MODELS):
        settings.check_saved_implementation_model(retired)
    settings.check_saved_implementation_model(WORKER_SOL_MODEL)
    with pytest.raises(ValueError, match="model is not configured"):
        settings.check_saved_implementation_model("gpt-9-unknown")


@pytest.mark.parametrize(
    ("model", "saved"),
    [(WORKER_DEFAULT_MODEL, WORKER_DEFAULT_MODEL), ("gpt-5.6-sol", "gpt-5.6-sol")],
)
def test_repair_turn_uses_high_for_configured_models(
    settings: Any, model: str, saved: str
) -> None:
    """Repair effort is fixed high, even where model:high is not itself listed."""
    repaired = worker(settings, model, None, repair=REPAIR, saved_model=saved)
    assert repaired["selected"]["effort"] == "high"
    legacy = worker(settings, None, "high", repair=REPAIR, saved_model=OLD_SOL)
    assert legacy["model_continuation"] == "CODEX_CONTINUATION_MODELS"
    with pytest.raises(ValueError, match="repair effort must be high"):
        worker(settings, model, "low", repair=REPAIR, saved_model=saved)
    with pytest.raises(ValueError, match="continuation-only"):
        worker(settings, OLD_SOL, None, repair=REPAIR)
    # Its lineage normalization assumes max, so a non-max session is not repaired.
    for effort, same in (("max", True), ("xhigh", False)):
        start = worker(settings, WORKER_DEFAULT_MODEL, effort)
        fixed = worker(
            settings, None, None, repair=REPAIR, saved_model=WORKER_DEFAULT_MODEL
        )
        repair = {"mode": "write", "settings": fixed, "repair": REPAIR}
        assert (
            settings.session_contract(repair)
            == settings.session_contract({"mode": "write", "settings": start})
        ) is same
