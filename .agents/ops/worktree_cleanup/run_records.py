"""Bounded research-runner discovery, with independent worktree attribution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from lib.agent_settings import PROFILES
from lib.json_values import object_value
from runtime.context import runner_command

from . import processes
from .storage import CleanupError, read_json, unique

# Runner directories, not workflow result.json files. Never recurse through
# arbitrary state/scratch trees (which also contain broken test data).
RUN_LOCATION = "logs/*"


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
        directories = set()
        for directory in self.root.glob(RUN_LOCATION):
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
        # Tools can inherit this env from an agent running in another cwd.
        # It locates a record; only the contract attributes it.
        directories |= processes.run_directories(physical)
        selected, errors = [], []
        diagnostics: list[dict[str, Any]] = []
        for directory in sorted(directories):
            try:
                record = read_json(directory / "result.json")
                cwd = record.get("contract", {}).get("cwd")
                if not isinstance(cwd, str) or not Path(cwd).is_absolute():
                    raise CleanupError("missing absolute runner contract.cwd")
                if processes.within(cwd, root):
                    settings = record["contract"].get("settings")
                    if (
                        isinstance(settings, dict)
                        and isinstance(settings.get("profile"), str)
                        and settings["profile"] in PROFILES
                        and settings.get("agent") == PROFILES[settings["profile"]]
                    ):
                        selected.append(directory)
                    else:
                        # Only a known research profile may be sent to the runner.
                        errors.append(f"unknown runner profile: {directory}")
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
