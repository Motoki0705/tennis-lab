"""Bounded common-runner discovery, with independent worktree attribution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from lib.agent_settings import PROFILES
from lib.json_values import object_value
from lib.opsproc import _live_group_members
from runtime.context import runner_command

from . import processes
from .storage import CleanupError, read_json, unique

# These are runner directories, not workflow result.json files. Never recurse
# through arbitrary state/scratch trees (which also contain broken test data).
RUN_LOCATIONS = (
    "logs/*",
    "lead/*/issue-*/workers/*/turn-*",
    "lead/*/issue-*/reviews/*/run",
)


def reclaimed_legacy_log(directory: Path, record: dict[str, Any]) -> bool:
    """Check old v1 evidence locally. A research runner cannot inspect these roles."""
    settings = record["contract"].get("settings")
    runner, agent = record.get("runner"), record.get("process")
    if (
        not isinstance(settings, dict)
        or "profile" not in settings
        or (settings["profile"], settings.get("agent"), settings.get("role"))
        not in (
            (None, "codex", "implementation"),
            (None, "claude", "parent"),
            ("review", "codex", "review"),
            ("review", "claude", "review"),
            ("issue_judgement", "codex", "issue_judgement"),
        )
        or type(record.get("schema_version")) is not int
        or record["schema_version"] != 1
        or not isinstance(record.get("run_id"), str)
        or not record["run_id"]
        or record.get("run_dir") != str(directory)
        or record.get("result") not in ("completed", "failed")
        or record.get("cleanup_complete") is not True
        or runner is None
        or not processes.valid_identity(runner)
        or processes.process_identity(runner["pid"]) == runner
    ):
        return False
    if agent is None:
        return record["result"] == "failed" and record.get("agent_spawned") is False
    return bool(
        record.get("agent_spawned") is True
        and processes.valid_identity(agent)
        and processes.process_identity(agent["pid"]) != agent
        and not _live_group_members(agent["pid"])
    )


class Runtime:
    """Inspect and stop only common-runner processes bound to this checkout."""

    def __init__(self, runner: Path) -> None:
        self.runner = runner.resolve()

    def inspect(
        self,
        directory: Path,
        *,
        stop: bool = False,
        timeout: float | None = 60,
    ) -> dict[str, Any]:
        before = read_json(directory / "result.json")
        command = runner_command(
            self.runner, "stop" if stop else "status", "--run-dir", str(directory)
        )
        proc = command.run(
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
        if proc.returncode:
            raise ValueError(
                "runner status/stop failed; inspect private runtime records"
            )
        summary = object_value(json.loads(proc.stdout, object_pairs_hook=unique))
        record = read_json(directory / "result.json")
        if (
            summary.get("schema_version") != 1
            or record.get("schema_version") != 1
            or not isinstance(summary.get("run_id"), str)
            or not summary.get("run_id")
            or summary["run_id"] != record.get("run_id")
            or before.get("run_id") != record.get("run_id")
            or any(
                type(summary.get(k)) is not bool
                for k in ("runner_alive", "agent_alive", "agent_group_alive")
            )
        ):
            raise ValueError("invalid runner status evidence")
        return {"summary": summary, "record": record}

    def ended(self, evidence: dict[str, Any]) -> bool:
        summary, record = evidence["summary"], evidence["record"]
        return bool(
            record.get("result") in {"completed", "failed"}
            and record.get("cleanup_complete") is True
            and not any(
                summary[k] for k in ("runner_alive", "agent_alive", "agent_group_alive")
            )
        )


class RunRecords:
    def __init__(self, state_root: Path) -> None:
        self.root = state_root

    def directories(self) -> set[Path]:
        directories: set[Path] = set()
        for pattern in RUN_LOCATIONS:
            for directory in self.root.glob(pattern):
                if any(
                    p.is_symlink()
                    for p in (directory, *directory.parents)
                    if p != self.root.parent
                ):
                    continue
                if any(
                    (directory / name).exists()
                    for name in ("result.json", "invocation.json")
                ):
                    directories.add(directory)
        return directories

    def select(
        self,
        physical: Path,
        *,
        contract_root: Path | None = None,
        discovered_only: bool = False,
    ) -> tuple[list[Path], list[dict[str, Any]], list[str]]:
        root = contract_root or physical
        directories = set() if discovered_only else self.directories()
        for directory in processes.run_directories(physical):
            # Tools can inherit this env from an agent running in another cwd.
            # It locates a record; only the contract/registry attributes it.
            directories.add(directory)
        selected, errors = [], []
        diagnostics: list[dict[str, Any]] = []
        for directory in sorted(directories):
            try:
                record = read_json(directory / "result.json")
                cwd = record.get("contract", {}).get("cwd")
                if not isinstance(cwd, str) or not Path(cwd).is_absolute():
                    raise CleanupError("missing absolute runner contract.cwd")
                if processes.within(cwd, root):
                    if directory.is_relative_to(self.root / "lead"):
                        if (
                            record.get("result") not in {"completed", "failed"}
                            or record.get("cleanup_complete") is not True
                        ):
                            errors.append(
                                f"unfinished run from a previous generation: {directory}"
                            )
                        continue
                    settings = record["contract"].get("settings")
                    if (
                        isinstance(settings, dict)
                        and isinstance(settings.get("profile"), str)
                        and settings["profile"] in PROFILES
                        and settings.get("agent") == PROFILES[settings["profile"]]
                    ):
                        selected.append(directory)
                    elif not reclaimed_legacy_log(directory, record):
                        errors.append(
                            f"unfinished or unknown legacy runner: {directory}"
                        )
            except (OSError, ValueError, CleanupError, AttributeError) as exc:
                # invocation.json is written independently of the mutable result.
                evidence: set[str] = set()
                invocation_error = None
                try:
                    cwd = (
                        read_json(directory / "invocation.json")
                        .get("contract", {})
                        .get("cwd")
                    )
                    if not isinstance(cwd, str) or not Path(cwd).is_absolute():
                        raise CleanupError("missing absolute invocation contract.cwd")
                    evidence.add(cwd)
                except (OSError, ValueError, CleanupError, AttributeError) as other:
                    invocation_error = str(other)
                relation = (
                    "related"
                    if any(processes.within(value, root) for value in evidence)
                    else "unrelated"
                    if evidence
                    else "unknown"
                )
                reason = f"{relation} runner record unreadable: {directory}: {exc}"
                diagnostics.append(
                    {
                        "worktree": str(root),
                        "directory": str(directory),
                        "relation": relation,
                        "reason": reason,
                        "cwd_evidence": sorted(evidence),
                        "invocation_error": invocation_error,
                    }
                )
                if relation != "unrelated":
                    errors.append(reason)
        return selected, diagnostics, errors
