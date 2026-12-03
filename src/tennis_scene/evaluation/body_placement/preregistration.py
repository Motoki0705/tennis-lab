"""Read the final-test registration from the committed research state."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from src.tennis_scene.evaluation.body_placement.scoring import DECISION_RULE

STATE_PATH = "knowledge/research/meiji-player-gap-heading/state.md"
REGISTRATION_HEADING = "## 最終testの事前登録"
_COMMIT = re.compile(r"[0-9a-f]{40}")
_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")
_SECTION = re.compile(r" {0,3}#{1,2}[ \t]+.+")


@dataclass(frozen=True)
class Preregistration:
    git_commit: str
    path: str
    sha256: str
    experiment_id: str
    commit: str
    placement_overrides: dict[str, object]


def _registration_block(markdown: str) -> str:
    fence: str | None = None
    lines: list[str] | None = None
    blocks: list[str] = []
    in_registration = False
    matching_sections = 0
    for line in markdown.splitlines():
        marker = _FENCE.fullmatch(line)
        if fence is not None:
            if (
                marker is not None
                and marker[1].startswith(fence)
                and not marker[2].strip()
            ):
                fence = None
                if lines is not None:
                    blocks.append("\n".join(lines))
                    lines = None
            elif lines is not None:
                lines.append(line)
        elif marker is not None:
            fence = marker[1]
            if in_registration and marker[2].strip() == "json":
                lines = []
        elif _SECTION.fullmatch(line):
            in_registration = line.strip() == REGISTRATION_HEADING
            matching_sections += int(in_registration)
    if matching_sections != 1 or len(blocks) != 1 or lines is not None:
        raise ValueError(
            f"Expected exactly one JSON block under {REGISTRATION_HEADING} in the committed study state"
        )
    return blocks[0]


def canonical_overrides(value: object) -> str:
    if not isinstance(value, dict):
        raise ValueError("placement_overrides must be a JSON object")
    return json.dumps(value, sort_keys=True, allow_nan=False)


def read_preregistration(
    repo_root: Path,
    git_commit: str,
    path: str,
) -> tuple[Preregistration, list[str]]:
    if not _COMMIT.fullmatch(git_commit) or path != STATE_PATH:
        raise ValueError(
            f"Preregistration requires a full Git commit and repository path {STATE_PATH}"
        )
    try:
        resolved = subprocess.check_output(
            ["git", "rev-parse", "--verify", f"{git_commit}^{{commit}}"],
            cwd=repo_root,
            stderr=subprocess.PIPE,
            text=True,
        ).strip()
        if resolved != git_commit:
            raise ValueError("Preregistration requires the commit itself")
        content = subprocess.check_output(
            ["git", "show", f"{git_commit}:{path}"],
            cwd=repo_root,
            stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as error:
        raise ValueError(
            f"Preregistration must exist in the named Git commit: {git_commit}:{path}"
        ) from error

    item = json.loads(_registration_block(content.decode("utf-8")))
    if not isinstance(item, dict):
        raise ValueError("Expected a test preregistration JSON object")
    experiment, commit, rule, command, overrides = (
        item.get(key)
        for key in (
            "experiment_id",
            "commit",
            "decision_rule",
            "evaluation_command",
            "placement_overrides",
        )
    )
    if (
        not isinstance(experiment, str)
        or not experiment.strip()
        or not isinstance(commit, str)
        or not _COMMIT.fullmatch(commit)
        or rule != DECISION_RULE
        or not isinstance(command, list)
        or not all(isinstance(token, str) for token in command)
        or not isinstance(overrides, dict)
    ):
        raise ValueError(
            "Test preregistration requires an experiment ID, candidate commit, placement_overrides, fixed decision rule and score command"
        )
    canonical_overrides(overrides)
    return Preregistration(
        git_commit, path, sha256(content).hexdigest(), experiment, commit, overrides
    ), command
