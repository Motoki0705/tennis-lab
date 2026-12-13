"""Resolve the headless role/job pins without loading the caller's environment."""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import shutil
from pathlib import Path
from typing import Any

DEFAULT_CONFIG = Path(__file__).with_name("agents.conf")
MODEL_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._:/-]*")
CONTINUATION_MODELS_PIN = "CODEX_CONTINUATION_MODELS"
ALLOWED_PAIRS_PIN = "CODEX_ALLOWED_PAIRS"
# Replaced pins are rejected rather than ignored, so a stale config cannot widen
# or narrow the worker choices unnoticed.
REPLACED_PINS = {"CODEX_SELECTABLE_MODELS": ALLOWED_PAIRS_PIN}
EFFORTS = ("low", "medium", "high", "xhigh", "max")
RETIRED_ASTRA_MODELS = frozenset({"gpt-6-astra", "gpt-6.2-astra"})
RESEARCH_KNOWLEDGE_PROFILE = "research_knowledge"
# The only MCP server a read-only Claude profile may connect, set by its host.
CLAUDE_MCP_SERVERS = {"review": "review"}


def _parse_pins(raw: bytes) -> dict[str, str]:
    pins: dict[str, str] = {}
    for line in raw.decode().splitlines():
        fields = shlex.split(line, comments=True)
        if not fields:
            continue
        if len(fields) != 1 or not re.fullmatch(r"[A-Z][A-Z0-9_]*=.+", fields[0]):
            raise ValueError("agents.conf must contain literal NAME=value assignments")
        key, value = fields[0].split("=", 1)
        if key in pins or not value.strip():
            raise ValueError("agents.conf contains duplicate/empty pins")
        pins[key] = value
    return pins


def read_pins(config: Path) -> dict[str, str]:
    """Read literal pins for all runtimes without evaluating shell or environment."""
    return _parse_pins(config.read_bytes())


def implementation_pairs(config: Path | None = None) -> tuple[tuple[str, str], ...]:
    """Sorted (model, effort) pairs a new implementation worker may start with."""
    allowed, _ = _implementation_policy(read_pins(config or DEFAULT_CONFIG))
    return tuple(sorted(allowed))


def implementation_models(config: Path | None = None) -> tuple[str, ...]:
    """Model choices for a new worker that omits ``--effort``, default first.

    The parent CLIs pass only ``--model``; the runner then pairs it with
    ``CODEX_EFFORT``. A model is listed only when that pair is allowed.
    """
    pins = read_pins(config or DEFAULT_CONFIG)
    allowed, _ = _implementation_policy(pins)
    model, effort = pins["CODEX_MODEL"], pins["CODEX_EFFORT"]
    return (model, *sorted(m for m, e in allowed if e == effort and m != model))


def check_saved_implementation_model(model: str) -> None:
    """A retired model's terminal evidence can still be reconciled and handed off."""
    if model not in RETIRED_ASTRA_MODELS:
        implementation_model(None, previous=model)


def _model_list(pins: dict[str, str], key: str) -> set[str]:
    raw = pins.get(key)
    if raw is None:
        return set()
    models = raw.split(",")
    if len(models) != len(set(models)) or any(
        not MODEL_NAME.fullmatch(model) for model in models
    ):
        raise ValueError(f"invalid model list: {key}")
    return set(models)


def _pair_text(pairs: frozenset[tuple[str, str]]) -> str:
    return ",".join(f"{model}:{effort}" for model, effort in sorted(pairs))


def _implementation_policy(
    pins: dict[str, str],
) -> tuple[frozenset[tuple[str, str]], frozenset[str]]:
    """Validate the new-worker pairs and continuation-only models as one policy.

    The default ``CODEX_MODEL:CODEX_EFFORT`` must itself be an allowed pair, and a
    model is either startable (has a pair) or continuation-only, never both.
    """
    for key, replacement in REPLACED_PINS.items():
        if key in pins:
            raise ValueError(
                f"{key} is replaced by {replacement}; list model:effort pairs there"
            )
    for key in ("CODEX_MODEL", "CODEX_EFFORT", ALLOWED_PAIRS_PIN):
        if not pins.get(key):
            raise ValueError(f"agents.conf must set {key}")
    pairs = []
    for item in pins[ALLOWED_PAIRS_PIN].split(","):
        model, separator, effort = item.rpartition(":")
        if not separator or not MODEL_NAME.fullmatch(model) or effort not in EFFORTS:
            raise ValueError(f"invalid {ALLOWED_PAIRS_PIN} entry: {item!r}")
        pairs.append((model, effort))
    allowed = frozenset(pairs)
    if len(allowed) != len(pairs):
        raise ValueError(f"{ALLOWED_PAIRS_PIN} repeats a pair")
    default = (pins["CODEX_MODEL"], pins["CODEX_EFFORT"])
    if default not in allowed:
        raise ValueError(
            f"default CODEX_MODEL:CODEX_EFFORT {default[0]}:{default[1]} "
            f"is not in {ALLOWED_PAIRS_PIN} ({_pair_text(allowed)})"
        )
    continuations = frozenset(_model_list(pins, CONTINUATION_MODELS_PIN))
    if continuations & {model for model, _ in allowed}:
        raise ValueError(f"{ALLOWED_PAIRS_PIN} and {CONTINUATION_MODELS_PIN} overlap")
    return allowed, continuations


def _check_implementation(
    pins: dict[str, str],
    selected: dict[str, str],
    *,
    continuing: bool,
    repair: bool,
) -> str | None:
    """Reject a worker selection before launch; return the continuation pin used.

    A new or continued turn needs an allowed (model, effort) pair. Only a saved
    session may use a continuation-only model, at the historical max effort. A
    repair turn's fixed high effort applies to any configured model.
    """
    allowed, continuations = _implementation_policy(pins)
    model, effort = selected["model"], selected["effort"]
    choices = f"{ALLOWED_PAIRS_PIN}: {_pair_text(allowed)}"
    if model in continuations:
        if not continuing:
            raise ValueError(
                f"implementation model is continuation-only: {model}; "
                f"new workers use {choices}"
            )
        if effort != ("high" if repair else "max"):
            raise ValueError(
                f"continuation-only implementation model {model} keeps effort max"
            )
        return CONTINUATION_MODELS_PIN
    if model not in {m for m, _ in allowed}:
        raise ValueError(f"implementation model is not configured: {model}; {choices}")
    if not repair and (model, effort) not in allowed:
        raise ValueError(
            f"implementation model/effort pair is not allowed: {model}:{effort}; "
            f"{choices}"
        )
    return None


def implementation_model(
    model: str | None, *, previous: str | None = None, config: Path | None = None
) -> str:
    """Validate a selection and preserve the original model on continuation."""
    settings = resolve(
        config or DEFAULT_CONFIG,
        "codex",
        None,
        model,
        None,
        "write",
        saved_model=previous,
    )
    return str(settings["selected"]["model"])


def resolve(
    config: Path,
    agent: str,
    profile: str | None,
    model: str | None,
    effort: str | None,
    mode: str,
    *,
    review_selection: dict[str, Any] | None = None,
    repair: dict[str, Any] | None = None,
    saved_model: str | None = None,
    saved_review: dict[str, str] | None = None,
) -> dict[str, Any]:
    if repair is not None:
        from lib.repair_turn import validate_request

        validate_request(repair)
        if (agent, profile, mode) != ("codex", None, "write"):
            raise ValueError("repair requires write-mode implementation Codex")
        if effort not in (None, "high"):
            raise ValueError("repair effort must be high")
        effort = "high"
    raw = config.read_bytes()
    pins = _parse_pins(raw)
    if profile is not None:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", profile):
            raise ValueError("invalid --profile")
        if model is not None or effort is not None:
            raise ValueError("--profile cannot be combined with --model/--effort")
    if profile == RESEARCH_KNOWLEDGE_PROFILE and (agent, mode) != (
        "claude",
        "read-only",
    ):
        raise ValueError("research_knowledge requires read-only Claude")
    if profile == "corpus_curation" and (agent, mode) != ("codex", "read-only"):
        raise ValueError("corpus_curation requires read-only Codex")
    prefix = (profile.upper() + "_" if profile else "") + agent.upper() + "_"

    def pin(name: str) -> str:
        key = prefix + name
        if not pins.get(key):
            raise ValueError(f"agents.conf must set {key}")
        return pins[key]

    defaults = {"model": pin("MODEL"), "effort": pin("EFFORT")}
    if agent == "codex":
        defaults["service_tier"] = pin("SERVICE_TIER")
    selected = {**defaults}
    overrides = {
        k: v for k, v in {"model": model, "effort": effort}.items() if v is not None
    }
    selected.update(overrides)
    if saved_model is not None:
        if (agent, profile) != ("codex", None):
            raise ValueError("saved worker model requires implementation Codex")
        if model is not None and model != saved_model:
            raise ValueError("continuation cannot change the worker model")
        selected["model"] = saved_model
    continuation_pin = None
    if review_selection is not None and (profile, mode) != ("review", "read-only"):
        raise ValueError("review selection requires the read-only review profile")
    if profile == "review":
        from lib.review_settings import continuation_pin as review_continuation
        from lib.review_settings import runner_selection

        selected, continuing = runner_selection(
            pins, agent, review_selection, saved_review
        )
        if continuing:
            continuation_pin = review_continuation(agent)
    if any(
        not isinstance(value, str) or not MODEL_NAME.fullmatch(value)
        for value in (defaults["model"], selected["model"])
    ):
        raise ValueError("invalid model pin/override")
    if (agent, profile) == ("codex", None):
        # Before the generic level check, so ultra/persistent also list the pairs.
        continuation_pin = _check_implementation(
            pins,
            selected,
            continuing=saved_model is not None,
            repair=repair is not None,
        )
    if defaults["effort"] not in EFFORTS or selected["effort"] not in EFFORTS:
        raise ValueError("invalid effort pin/override")
    if agent == "codex" and selected["service_tier"] not in {
        "default",
        "fast",
        "flex",
        "priority",
    }:
        raise ValueError("invalid service tier")
    if profile == "issue_judgement" and mode != "read-only":
        raise ValueError(f"{profile} requires read-only mode")
    settings = {
        "source": str(config.resolve()),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "role": profile or ("parent" if agent == "claude" else "implementation"),
        "agent": agent,
        "profile": profile,
        "defaults": defaults,
        "overrides": overrides,
        "selected": selected,
        "selection_sources": {
            k: "review_selection"
            if review_selection is not None
            else "task"
            if k in overrides
            else prefix + k.upper()
            for k in selected
        },
        # No profile sets a thread limit. Saved session contracts compare this key.
        "max_threads": None,
    }
    if agent == "codex" and profile == "review":
        settings["web_search"] = "disabled"
    if continuation_pin is not None:
        settings["model_continuation"] = continuation_pin
    return settings


def execution_contract(contract: dict[str, Any]) -> dict[str, Any]:
    """Compare runtime inputs, retaining config provenance in the original record.

    A configuration path, comment or unrelated profile does not change the
    selected agent/model/effort/permissions. Unknown fields remain significant.
    """
    provenance = {
        "source",
        "sha256",
        "defaults",
        "overrides",
        "selection_sources",
        "model_continuation",
    }
    return {
        **contract,
        "settings": {
            k: v for k, v in contract["settings"].items() if k not in provenance
        },
    }


def session_contract(contract: dict[str, Any]) -> dict[str, Any]:
    """Compare a lineage, allowing only an explicitly identified repair's effort."""
    value = execution_contract(contract)
    if "repair" in value:
        from lib.repair_turn import validate_contract

        validate_contract(contract)
        value.pop("repair")
        value["settings"] = {
            **value["settings"],
            "selected": {**value["settings"]["selected"], "effort": "max"},
        }
    return value


def command(
    settings: dict[str, Any],
    mode: str,
    cwd: Path,
    out: Path,
    session: str | None,
    read_dirs: list[str],
    json_schema: Path | None = None,
    mcp_config: Path | None = None,
) -> list[str]:
    selected = settings["selected"]
    if settings["agent"] == "claude":
        cmd = [
            "claude",
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--model",
            selected["model"],
            "--effort",
            selected["effort"],
            "--strict-mcp-config",
        ]
        if mode == "read-only":
            cmd += ["--tools", "Read", "Grep", "Glob", "--permission-mode", "dontAsk"]
        else:
            cmd += ["--permission-mode", "bypassPermissions"]
        if settings["profile"] == RESEARCH_KNOWLEDGE_PROFILE:
            # The launch setting, unlike the regular read block, does not admit
            # additionalDirectories from managed, user, project or local settings.
            cmd += [
                "--restricted",
                "--safe-mode",
                "--settings",
                json.dumps(
                    {
                        "permissions": {
                            "blockFileToolReadsOutsideWorkingDirectories": True
                        }
                    }
                ),
            ]
        for directory in read_dirs:
            cmd += ["--add-dir", directory]
        if json_schema is not None:
            cmd += [
                "--json-schema",
                json.dumps(
                    json.loads(json_schema.read_text(encoding="utf-8")),
                    ensure_ascii=False,
                ),
            ]
        if mcp_config is not None:
            name = CLAUDE_MCP_SERVERS.get(settings["profile"])
            servers = json.loads(mcp_config.read_text(encoding="utf-8"))
            if (
                name is None
                or not isinstance(servers, dict)
                or set(servers) != {name}
                or not isinstance(servers[name], dict)
                or set(servers[name]) - {"command", "args", "env", "tool_timeout_sec"}
            ):
                raise ValueError(
                    "Claude read-only run requires the host-provided MCP server "
                    "of its profile"
                )
            server = dict(servers[name])
            if "tool_timeout_sec" in server:
                # Claude Code names the per-server tool-call limit in milliseconds.
                seconds = server.pop("tool_timeout_sec")
                if type(seconds) is not int or seconds <= 0:
                    raise ValueError("invalid MCP tool timeout")
                server["timeout"] = seconds * 1000
            cmd += [
                "--mcp-config",
                json.dumps({"mcpServers": {name: server}}),
                "--allowedTools",
                f"mcp__{name}__*",
            ]
        if session:
            cmd += ["--resume", session]
        return cmd
    # WSL drvfs CODEX_HOME cannot host the daemon's Unix socket. Keep the
    # supported CLI feature override on both initial and resumed invocations.
    isolated_read = settings["profile"] == "corpus_curation"
    cmd = ["codex", "--disable", "daemon_auto_start", "exec", "--cd", str(cwd)]
    if mode == "read-only" and not isolated_read:
        cmd += ["--sandbox", "read-only"]
    if session:
        cmd += ["resume"]
    cmd += [
        "--json",
        "--output-last-message",
        str(out),
        "--model",
        selected["model"],
        "-c",
        "model_reasoning_effort=" + json.dumps(selected["effort"]),
        "-c",
        "service_tier=" + json.dumps(selected["service_tier"]),
    ]
    if mode == "write":
        cmd += ["--dangerously-bypass-approvals-and-sandbox"]
    if json_schema is not None:
        cmd += ["--output-schema", str(json_schema)]
    if mcp_config is not None:
        if settings["profile"] != "review" or mode != "read-only":
            raise ValueError("MCP connection requires a read-only review profile")
        servers = json.loads(mcp_config.read_text(encoding="utf-8"))
        if not isinstance(servers, dict) or not servers:
            raise ValueError("MCP config must name at least one host-provided server")
        for name, server in servers.items():
            if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or not isinstance(
                server, dict
            ):
                raise ValueError("invalid MCP server name/configuration")
            if set(server) - {
                "command",
                "args",
                "env",
                "tool_timeout_sec",
                "startup_timeout_sec",
            }:
                raise ValueError("unsupported MCP server setting")
            for key, value in server.items():
                if key == "env":
                    if not isinstance(value, dict) or any(
                        not re.fullmatch(r"[A-Z_][A-Z0-9_]*", k)
                        or not isinstance(v, str)
                        for k, v in value.items()
                    ):
                        raise ValueError("invalid MCP environment")
                    for env_key, env_value in value.items():
                        cmd += [
                            "-c",
                            f"mcp_servers.{name}.env.{env_key}="
                            + json.dumps(env_value),
                        ]
                else:
                    cmd += ["-c", f"mcp_servers.{name}.{key}=" + json.dumps(value)]
    if settings["profile"] == "review":
        cmd += ["-c", "web_search=" + json.dumps(settings["web_search"])]
    if isolated_read:
        profile = settings["profile"]
        if session or read_dirs:
            raise ValueError(
                f"{profile} requires a fresh turn with only the pinned input directory"
            )
        executable = shutil.which("codex")
        if executable is None:
            raise ValueError(f"{profile} requires the Codex CLI")
        # The sandbox re-execs the CLI. Grant the exact executable, not its host home.
        cmd[0] = str(Path(executable).resolve(strict=True))
        roots = ", ".join(
            f'{json.dumps(root, ensure_ascii=False)}="read"'
            for root in dict.fromkeys((":minimal", str(cwd), cmd[0]))
        )
        cmd += [
            "--skip-git-repo-check",
            "--ignore-user-config",
            "--ignore-rules",
            "--strict-config",
            "-c",
            f'default_permissions="{profile}"',
            "-c",
            f"permissions={{{profile}={{filesystem={{{roots}}},network={{enabled=false}}}}}}",
            "-c",
            'approval_policy="never"',
            "-c",
            'web_search="disabled"',
            "-c",
            "project_doc_max_bytes=0",
            "-c",
            'shell_environment_policy.inherit="none"',
            "-c",
            'shell_environment_policy.set.PATH="/usr/bin:/bin"',
            "--disable",
            "apps",
            "--disable",
            "plugins",
            "--disable",
            "hooks",
            "--disable",
            "memories",
        ]
    if settings["profile"] in {
        "review",
        "issue_judgement",
        "corpus_curation",
    }:
        cmd += ["--disable", "multi_agent"]
    if session:
        cmd += [session]
    return [*cmd, "-"]
