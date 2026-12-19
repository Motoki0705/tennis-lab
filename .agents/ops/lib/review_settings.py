"""Validate the fixed reviewer and any explicitly permitted saved runs."""

import re
from pathlib import Path
from typing import Any

# Selected settings per reviewer agent, in their canonical order.
AGENT_FIELDS: dict[str, tuple[str, ...]] = {
    "claude": ("model", "effort"),
    "codex": ("model", "effort", "service_tier"),
}


def obj(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("review settings must be an object")
    return value


def exact(value: Any, keys: set[str]) -> dict[str, Any]:
    data = obj(value)
    if set(data) != keys:
        raise ValueError("invalid review settings fields")
    return data


def text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"review {name} must be nonempty")
    return value


def agent_fields(agent: Any) -> tuple[str, ...]:
    if not isinstance(agent, str) or agent not in AGENT_FIELDS:
        raise ValueError("invalid review agent")
    return AGENT_FIELDS[agent]


def continuation_pin(agent: str) -> str:
    """Pairs a saved session of ``agent`` may continue after leaving the policy."""
    agent_fields(agent)
    return f"REVIEW_{agent.upper()}_CONTINUATION_PAIRS"


def validate_values(value: Any, agent: str) -> dict[str, str]:
    data = exact(value, set(agent_fields(agent)))
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:/-]*", text(data["model"], "model")):
        raise ValueError("invalid review model")
    if not isinstance(data["effort"], str) or data["effort"] not in {
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    }:
        raise ValueError("invalid review effort")
    tier = data.get("service_tier")
    if "service_tier" in data and (
        not isinstance(tier, str) or tier not in {"default", "fast", "flex", "priority"}
    ):
        raise ValueError("invalid review service tier")
    return data


def _parse_pairs(value: str) -> list[dict[str, str]]:
    pairs = []
    for raw in value.split(","):
        if ":" not in raw:
            raise ValueError("invalid review allowed pair")
        model, effort = raw.rsplit(":", 1)
        pairs.append({"model": model, "effort": effort})
    pairs.sort(key=lambda pair: (pair["model"], pair["effort"]))
    return pairs


def policy_from_pins(pins: dict[str, str]) -> dict[str, Any]:
    def pin(key: str) -> str:
        return text(pins.get(key), key)

    if any(key.startswith("REVIEW_SELECTION_") for key in pins):
        raise ValueError("unsupported review selection settings")
    agent = pin("REVIEW_AGENT")
    prefix = f"REVIEW_{agent.upper()}_"
    fixed = validate_values(
        {k: pin(prefix + k.upper()) for k in agent_fields(agent)}, agent
    )
    pairs = _parse_pairs(pin(prefix + "ALLOWED_PAIRS"))
    for pair in pairs:
        validate_values({**fixed, **pair}, agent)
    if len(pairs) != len({(p["model"], p["effort"]) for p in pairs}):
        raise ValueError("review allowed pairs must be unique")
    if {k: fixed[k] for k in ("model", "effort")} not in pairs:
        raise ValueError("fixed review settings are not allowed")
    return {"agent": agent, "fixed": fixed}


def load_policy(config: Path | None = None) -> dict[str, Any]:
    from .agent_settings import DEFAULT_CONFIG, read_pins

    return policy_from_pins(read_pins(config or DEFAULT_CONFIG))


def _allows_continuation(
    pins: dict[str, str], agent: str, saved: dict[str, str]
) -> bool:
    raw = pins.get(continuation_pin(agent))
    if raw is None:
        return False
    pairs = _parse_pairs(raw)
    for pair in pairs:
        validate_values({**saved, **pair}, agent)
    if len(pairs) != len({(p["model"], p["effort"]) for p in pairs}):
        raise ValueError("review continuation pairs must be unique")
    return {k: saved[k] for k in ("model", "effort")} in pairs


def runner_selection(
    pins: dict[str, str],
    agent: str,
    saved: dict[str, str] | None,
) -> tuple[dict[str, str], bool]:
    """Resolve new launches and the exact selection from a previous run."""
    policy = policy_from_pins(pins)
    if saved is not None:
        validate_values(saved, agent)
        if _allows_continuation(pins, agent, saved) and saved != policy["fixed"]:
            return dict(saved), True
    if policy["agent"] != agent:
        raise ValueError(f"configured reviewer agent is {policy['agent']}, not {agent}")
    return dict(policy["fixed"]), False


def runtime_view(runtime: dict[str, Any]) -> dict[str, Any]:
    """Display observations even when they disagree, excluding private sources."""
    settings = obj(obj(runtime.get("contract", {})).get("settings", {}))
    fields = sorted(agent_fields(settings.get("agent")))
    selected = obj(settings.get("selected", {}))
    effective = obj(obj(runtime.get("runtime", {})).get("effective", {}))
    return {
        "selected": {key: selected.get(key) for key in fields},
        "effective": {
            key: {
                k: v
                for k, v in obj(effective.get(key, {})).items()
                if k in {"status", "value", "reason"}
            }
            for key in fields
        },
    }
