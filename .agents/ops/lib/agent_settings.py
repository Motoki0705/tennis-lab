"""Fixed read-only profiles for literature and video experiments."""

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
PROFILES = {
    "research_knowledge": "claude",
    "corpus_curation": "codex",
    "event_vlm": "codex",
}
EFFORTS = ("low", "medium", "high", "xhigh", "max")
RESEARCH_KNOWLEDGE_PROFILE = "research_knowledge"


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


def resolve(profile: str) -> dict[str, Any]:
    raw = DEFAULT_CONFIG.read_bytes()
    pins = _parse_pins(raw)
    agent = PROFILES[profile]
    prefix = f"{profile}_{agent}_".upper()

    def pin(name: str) -> str:
        key = prefix + name
        if not pins.get(key):
            raise ValueError(f"agents.conf must set {key}")
        return pins[key]

    selected = {"model": pin("MODEL"), "effort": pin("EFFORT")}
    if agent == "codex":
        selected["service_tier"] = pin("SERVICE_TIER")
    if not MODEL_NAME.fullmatch(selected["model"]) or selected["effort"] not in EFFORTS:
        raise ValueError("invalid research model or effort")
    if agent == "codex" and selected["service_tier"] not in {
        "default",
        "fast",
        "flex",
        "priority",
    }:
        raise ValueError("invalid service tier")
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "agent": agent,
        "profile": profile,
        "selected": selected,
    }


def command(
    settings: dict[str, Any],
    cwd: Path,
    out: Path,
    read_dirs: list[str],
    json_schema: Path | None = None,
) -> list[str]:
    selected = settings["selected"]
    if settings["agent"] == "claude":
        cmd = [
            "claude",
            "-p",
            "--no-session-persistence",
            "--output-format",
            "stream-json",
            "--verbose",
            "--model",
            selected["model"],
            "--effort",
            selected["effort"],
            "--strict-mcp-config",
        ]
        cmd += ["--tools", "Read", "Grep", "Glob", "--permission-mode", "dontAsk"]
        # The launch setting, unlike the regular read block, does not admit
        # additionalDirectories from managed, user, project or local settings.
        cmd += [
            "--restricted",
            "--safe-mode",
            "--settings",
            json.dumps(
                {"permissions": {"blockFileToolReadsOutsideWorkingDirectories": True}}
            ),
        ]
        if json_schema is not None:
            cmd += [
                "--json-schema",
                json.dumps(
                    json.loads(json_schema.read_text(encoding="utf-8")),
                    ensure_ascii=False,
                ),
            ]
        return cmd
    # WSL drvfs CODEX_HOME cannot host the daemon's Unix socket. Keep the
    # supported CLI feature override for isolated runs.
    isolated_read = settings["profile"] == "corpus_curation"
    cmd = ["codex", "--disable", "daemon_auto_start", "exec", "--cd", str(cwd)]
    if not isolated_read:
        cmd += ["--sandbox", "read-only"]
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
    # A config-file sqlite_home takes precedence over CODEX_SQLITE_HOME.
    for name in ("sqlite_home", "log_dir"):
        cmd += ["-c", name + "=" + json.dumps(settings[name], ensure_ascii=False)]
    if json_schema is not None:
        cmd += ["--output-schema", str(json_schema)]
    if isolated_read:
        profile = settings["profile"]
        if read_dirs:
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
    return [*cmd, "--disable", "multi_agent", "-"]
