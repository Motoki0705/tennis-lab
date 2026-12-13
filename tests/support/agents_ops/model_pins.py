"""Model expectations from the repository pins, with pre-upgrade/Codex configs."""

from __future__ import annotations

import shlex
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[3] / ".agents/ops/lib/agents.conf"


def pin(name: str) -> str:
    for line in CONFIG.read_text().splitlines():
        if line.startswith(name + "="):
            return shlex.split(line, comments=True)[0].split("=", 1)[1]
    raise KeyError(name)


WORKER_DEFAULT_MODEL = pin("CODEX_MODEL")
WORKER_DEFAULT_EFFORT = pin("CODEX_EFFORT")
WORKER_ALTERNATE_MODEL = "gpt-6.2-astra"  # previously selectable
# A non-default model that new implementation workers may start with.
WORKER_SOL_MODEL = "gpt-6.2-sol"
REVIEW_AGENT = pin("REVIEW_AGENT")
REVIEW_FIXED_MODEL = pin(f"REVIEW_{REVIEW_AGENT.upper()}_MODEL")
REVIEW_OTHER_MODEL = "gpt-6.2-astra"
# The repository keeps the Opus pins for switching REVIEW_AGENT to claude.
OPUS_REVIEW_MODEL = pin("REVIEW_CLAUDE_MODEL")

CODEX_REVIEW_MODEL = "gpt-6.2-sol"
OLD_SOL = "gpt-6.1-sol"
OLD_ASTRA = "gpt-6-astra"


def _write(path: Path, replace: dict[str, str], omit: set[str]) -> Path:
    # The review block is replaced as a whole: its pin names depend on the agent.
    lines = [
        line
        for line in CONFIG.read_text().splitlines()
        if not line.startswith("REVIEW_")
        and line.partition("=")[0] not in omit | replace.keys()
    ]
    lines += [f'{key}="{value}"' for key, value in replace.items()]
    path.write_text("\n".join(lines) + "\n")
    return path


def switched_review_config(path: Path, agent: str) -> Path:
    """The repository pins with only REVIEW_AGENT changed."""
    lines = CONFIG.read_text().splitlines()
    (index,) = [i for i, line in enumerate(lines) if line.startswith("REVIEW_AGENT=")]
    lines[index] = f'REVIEW_AGENT="{agent}"'
    path.write_text("\n".join(lines) + "\n")
    return path


def codex_review_config(path: Path, *, review_mode: str = "fixed") -> Path:
    """Sol 6.2 review policy before the switch to Astra 6.3."""
    return _write(
        path,
        {
            "REVIEW_AGENT": "codex",
            "REVIEW_CODEX_MODEL": CODEX_REVIEW_MODEL,
            "REVIEW_CODEX_EFFORT": "xhigh",
            "REVIEW_CODEX_SERVICE_TIER": "default",
            "REVIEW_SELECTION_MODE": review_mode,
            "REVIEW_SELECTION_POLICY_VERSION": "2",
            "REVIEW_CODEX_ALLOWED_PAIRS": f"{CODEX_REVIEW_MODEL}:xhigh",
            "REVIEW_CODEX_CONTINUATION_PAIRS": f"{OLD_SOL}:xhigh",
        },
        set(),
    )


def previous_config(
    path: Path, *, review_mode: str = "select", worker_model: str = OLD_SOL
) -> Path:
    """Pre-upgrade pins: older worker models and the version-1 Codex reviewer.

    Workers then started only with their default model at effort max.
    """
    return _write(
        path,
        {
            "CODEX_MODEL": worker_model,
            "CODEX_EFFORT": "max",
            "CODEX_ALLOWED_PAIRS": f"{worker_model}:max",
            "REVIEW_CODEX_MODEL": OLD_ASTRA,
            "REVIEW_CODEX_EFFORT": "xhigh",
            "REVIEW_CODEX_SERVICE_TIER": "default",
            "REVIEW_SELECTION_MODE": review_mode,
            "REVIEW_SELECTION_POLICY_VERSION": "1",
            "REVIEW_CODEX_ALLOWED_PAIRS": f"{OLD_SOL}:xhigh,{OLD_ASTRA}:xhigh",
        },
        {"CODEX_CONTINUATION_MODELS"},
    )
