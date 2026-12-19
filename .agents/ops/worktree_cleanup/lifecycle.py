"""Local stop coordination; no GitHub writes, ownership impersonation, or success inference."""

from __future__ import annotations

import hashlib
import importlib
import os
import subprocess
import sys
import time
from pathlib import Path
from threading import Event
from typing import Any

from board.membership import reference
from registry import ACTIVE
from registry.state import set_assignment_status
from runtime.context import code_root, ops_root

from . import processes, references
from .registry import ExpiryStore
from .run_records import RunRecords, Runtime
from .storage import CleanupError, read_json, state_root

OPS = ops_root()
RUNNER = OPS / "lib/agent_exec.sh"
QUEUE = code_root() / ".agents/skills/training-queue/scripts/training_queue.sh"


class Stopper:
    def __init__(
        self, repo: Path, *, root: Path | None = None, timeout: float = 30.0
    ) -> None:
        self.repo = repo
        self.root = root or state_root()
        self.store = ExpiryStore(self.root / "parent-sessions")
        self.timeout = timeout
        self.diagnostics: list[dict[str, Any]] = []
        self.reference_checks: list[dict[str, Any]] = []
        self.released_parents: dict[Path, list[dict[str, Any]]] = {}
        self.observed: dict[str, list[dict[str, Any]]] = {}
        self.recorded_pids: dict[str, set[int]] = {}
        self.owner_inspections: dict[Path, list[dict[str, Any]]] = {}

    def stop_run(
        self,
        directory: Path,
        root: Path,
        runner: Path = RUNNER,
        *,
        task_id: str | None = None,
        branch: str | None = None,
    ) -> None:
        result_file = directory / "result.json"
        self.check_contract(read_json(result_file), root, task_id, branch)
        runtime = Runtime(runner)
        try:
            proof = runtime.inspect(directory)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            # Status failure still requires a stop if the saved contract matches.
            proof = None
        record = read_json(result_file) if proof is None else proof["record"]
        self.check_contract(record, root, task_id, branch)
        if proof is not None and runtime.ended(proof):
            return

        proof = runtime.inspect(directory, stop=True)
        deadline = time.monotonic() + self.timeout
        while not runtime.ended(proof):
            if time.monotonic() >= deadline:
                raise CleanupError(
                    f"runner termination/cleanup unconfirmed: {directory}"
                )
            Event().wait(0.05)
            proof = runtime.inspect(directory)
        self.check_contract(proof["record"], root, task_id, branch)

    @staticmethod
    def check_contract(
        record: dict[str, Any], root: Path, task_id: str | None, branch: str | None
    ) -> None:
        contract = record.get("contract")
        if (
            not isinstance(contract, dict)
            or not processes.within(contract.get("cwd", ""), root)
            or (task_id is not None and contract.get("task_id") != task_id)
            or (branch is not None and contract.get("branch") != branch)
        ):
            raise CleanupError(
                "runner contract does not match the expired worktree/delegation"
            )

    def registry(
        self, root: Path, native: list[dict[str, Any]], stamp: str, *, expiry_id: str
    ) -> None:
        if not self.store.path.exists():
            return
        sessions = {session for agent in native for session in agent["sessions"]}
        # Existing manual parents predate owner_runtime. Herdr already pins the
        # session's native process by PID/start time in its private pane record.
        owners = set()
        for path in (self.root / "herdr-labels/panes").glob("*.json"):
            pane = read_json(path)
            if pane.get("version") != 1 or pane.get("state") != "active":
                continue
            if any(
                stamp.get("pid") == agent["identity"]["pid"]
                and stamp.get("start") == agent["identity"]["start_ticks"]
                for stamp in pane.get("processes", [])
                for agent in native
            ):
                owners.add(pane.get("owner"))
        released = set()
        with self.store.locked():
            unverified = set()
            # Only a current process reference can carry a session's ownership
            # across assignments. A saved cwd alone is historical provenance.
            for key, row in self.store.parents.items():
                if row["status"] not in ACTIVE:
                    continue
                saved_runtime = row.get("owner_runtime", {})
                if (
                    saved_runtime.get("session") == row["session"]
                    and saved_runtime.get("generation") == row["generation"]
                ):
                    if any(
                        agent["identity"] == saved_runtime.get("process")
                        and (
                            not agent["sessions"] or row["session"] in agent["sessions"]
                        )
                        for agent in native
                    ):
                        sessions.add(row["session"])
                    elif processes.within(saved_runtime.get("cwd", ""), root):
                        unverified.add(key)

            for key, row in self.store.parents.items():
                expiry = row.get("worktree_expiry", {})
                saved_release = (
                    expiry.get("path") == str(root)
                    and expiry.get("intent_id") == expiry_id
                    and type(expiry.get("released_generation")) is int
                )
                release_intents = row.get("worktree_expiry_releases", [])
                if expiry_id in release_intents or saved_release:
                    released.add(reference(key))
                released_here = (
                    saved_release
                    and row["status"] == "released"
                    and expiry["released_generation"] == row["generation"]
                )
                owner = released_here or (
                    row["status"] in ACTIVE
                    and (
                        row["session"] in sessions
                        or hashlib.sha256(row["session"].encode()).hexdigest() in owners
                    )
                )
                if owner:
                    released.add(reference(key))
                    # Publish the release and its intent in the same registry
                    # transaction. Future assignments keep this receipt.
                    if expiry_id not in release_intents:
                        row["worktree_expiry_releases"] = [*release_intents, expiry_id]
                    row["worktree_expiry"] = {
                        "path": str(root),
                        "decided_at": stamp,
                        "intent_id": expiry_id,
                        "result": "stop_requested",
                        "released_generation": row["generation"],
                    }
                    # This is forced release, never successful completion.
                    if row["status"] != "released":
                        set_assignment_status(row, "released")
                elif key in unverified:
                    repo, parent = reference(key)
                    diagnostic = {
                        "repo": repo,
                        "parent": parent,
                        "reason": "owner_scope_unverified",
                    }
                    if diagnostic not in self.diagnostics:
                        self.diagnostics.append(diagnostic)
            self.store.save()
        self.released_parents[root] = [
            {"repo": repo, "parent": parent} for repo, parent in sorted(released)
        ]

    def preflight(self, root: Path, *, physical: Path | None = None) -> dict[str, Any]:
        """Read-only stop planning; never invoke runner status/stop or repair."""
        physical = physical or root
        runs, diagnostics, errors = RunRecords(self.root).select(
            physical, contract_root=root
        )
        view = processes.snapshot()
        scoped = processes.scoped_processes(physical, view)
        scoped.extend(agent["identity"] for agent in processes.agents(physical))
        known, pids, owners = self.managed_processes(root, view, runs=runs)
        known.extend([*self.known_processes(root), *self.known_processes(physical)])
        # A fresh scan also reports entries whose stat was inaccessible in the
        # planning snapshot. Retain all earlier observations across that scan.
        check = references.scan(
            physical, related=[*known, *scoped], inspect_only=owners, managed_pids=pids
        )
        check["stage"] = "before_quarantine" if physical == root else "after_quarantine"
        scoped.extend(item["identity"] for item in check["references"])
        errors.extend(check["errors"])
        return {
            "path": str(root),
            "runner_runs": len(runs),
            "native_scope": scoped,
            "reference_gate": check,
            "ignored_legacy_proof": str(self.legacy_native_proof(root))
            if self.legacy_native_proof(root).exists()
            else None,
            "diagnostics": diagnostics,
            "errors": errors,
        }

    def queue_jobs(self, root: Path) -> tuple[Path, set[str]]:
        # Reuse the existing shell-word decoder, including printf %q paths.
        legacy = importlib.import_module("cleanup.inventory")

        queue = Path(
            os.environ.get("TRAINING_QUEUE_DIR") or self.repo / ".training_queue"
        )
        selected = set()
        for state in ("jobs", "running"):
            directory = queue / state
            if not directory.exists():
                continue
            for path in directory.glob("*.job"):
                try:
                    text = path.read_text()
                except FileNotFoundError:
                    continue
                words = tuple(legacy.shell_words(text))
                paths, cwds = legacy.job_paths(words)
                job = legacy.QueueJob(
                    path.name, text, words, paths, cwds, legacy.nested_code(text, words)
                )
                if legacy.queue_refs_for([job], str(root)):
                    selected.add(path.name)
        return queue, selected

    def queue(self, root: Path) -> None:
        queue, selected = self.queue_jobs(root)
        for name in sorted(selected):
            result = subprocess.run(
                ["bash", str(QUEUE), "cancel", name],
                cwd=self.repo,
                env={**os.environ, "TRAINING_QUEUE_DIR": str(queue)},
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode:
                raise CleanupError(
                    f"queue cancellation failed: {name}: {result.stderr.strip()}"
                )
            deadline = time.monotonic() + self.timeout
            while True:
                sys.path.insert(0, str(code_root()))
                history = importlib.import_module("src.utils.training_queue")
                terminal = history.read_completion(queue, name) or {}
                if terminal.get("state") in {"cancelled", "done", "failed"} and not any(
                    (queue / state / name).exists() for state in ("jobs", "running")
                ):
                    break
                if time.monotonic() >= deadline:
                    raise CleanupError(f"queue termination unconfirmed: {name}")
                Event().wait(0.05)

    def loose_runs(
        self,
        root: Path,
        *,
        contract_root: Path | None = None,
        discovered_only: bool = False,
    ) -> None:
        directories, diagnostics, errors = RunRecords(self.root).select(
            root, contract_root=contract_root, discovered_only=discovered_only
        )
        self.diagnostics.extend(diagnostics)
        for directory in directories:
            try:
                self.stop_run(directory, contract_root or root)
            except (OSError, ValueError, CleanupError) as exc:
                errors.append(f"related runner stop failed: {directory}: {exc}")
        if errors:
            raise CleanupError("; ".join(errors))

    def legacy_native_proof(self, root: Path) -> Path:
        return (
            self.root
            / "native-stops"
            / (hashlib.sha256(os.fsencode(root)).hexdigest() + ".json")
        )

    def native_proof(self, root: Path) -> Path:
        # v1-v3 orphan guesses remain untouched and never gate deletion.
        # Only their valid observed identities can enter this minimal journal.
        return (
            self.root
            / "native-observed"
            / (hashlib.sha256(os.fsencode(root)).hexdigest() + ".json")
        )

    def known_processes(self, root: Path) -> list[dict[str, Any]]:
        saved = processes.read_stop_proof(self.native_proof(root))
        observed = []
        legacy = self.legacy_native_proof(root)
        if legacy.exists():
            try:
                old = read_json(legacy)
                if old.get("schema_version") not in {1, 2, 3} or not isinstance(
                    old.get("tracked"), list
                ):
                    raise CleanupError("unrecognized legacy native evidence")
                for item in old["tracked"]:
                    if not processes.valid_identity(item):
                        raise CleanupError("invalid legacy observed identity")
                    observed.append(item)
            except (OSError, ValueError, CleanupError) as error:
                diagnostic = {
                    "worktree": str(root),
                    "legacy_native_proof": str(legacy),
                    "reason": f"legacy orphan evidence ignored; unreadable observed identities: {error}",
                }
                if diagnostic not in self.diagnostics:
                    self.diagnostics.append(diagnostic)
        return [
            *self.observed.get(str(root), []),
            *(saved["tracked"] if saved else []),
            *observed,
        ]

    def managed_processes(
        self, root: Path, view: dict[int, Any], *, runs: list[Path] | None = None
    ) -> tuple[list[dict[str, Any]], set[int], list[dict[str, Any]]]:
        known: list[dict[str, Any]] = []
        pids: set[int] = set()
        owners: list[dict[str, Any]] = []

        def add_identity(entries: list[dict[str, Any]], value: Any) -> None:
            if value is None:
                return
            if (
                not isinstance(value, dict)
                or not {"pid", "boot_id", "start_ticks"} <= value.keys()
            ):
                raise CleanupError("invalid process identity in selected managed job")
            item = {key: value[key] for key in ("pid", "boot_id", "start_ticks")}
            if not processes.valid_identity(item):
                raise CleanupError("invalid process identity in selected managed job")
            entries.append(item)

        for row in self.store.read_data()["parents"].values():
            owner = row.get("owner_runtime", {})
            if (
                owner.get("session") == row["session"]
                and owner.get("generation") == row["generation"]
                and processes.within(owner.get("cwd", ""), root)
            ):
                add_identity(owners, owner.get("process"))
            # Never claim or cancel work reserved by an earlier generation.
            for job in (row.get("dispatch") or {}).get("jobs", {}).values():
                if job.get("phase") != "ended" and processes.within(
                    job.get("cwd", ""), root
                ):
                    raise CleanupError("unfinished job from a previous generation")
        if runs is None:
            runs, _, _ = RunRecords(self.root).select(root)
        for directory in runs:
            record = read_json(directory / "result.json")
            add_identity(known, record.get("runner"))
            add_identity(known, record.get("process"))
        queue, names = self.queue_jobs(root)
        for name in names:
            for suffix in ("owner", "state"):
                path = queue / "state" / (name.removesuffix(".job") + "." + suffix)
                try:
                    values = dict(
                        line.split("=", 1)
                        for line in path.read_text().splitlines()
                        if "=" in line
                    )
                except FileNotFoundError:
                    continue
                pid = values.get("pid", "")
                if not pid.isdecimal() or int(pid) <= 0:
                    continue
                node = view.get(int(pid), {})
                if (
                    suffix == "owner"
                    and values.get("job") == name
                    and node.get("identity", {}).get("start_ticks")
                    == values.get("start_time")
                ):
                    add_identity(known, node["identity"])
                elif suffix == "state":
                    # Legacy job state has no generation pin. It can classify
                    # opaque references, but cannot authorize a PID signal.
                    pids.add(int(pid))
        return known, pids, owners

    def prepare_native(
        self,
        root: Path,
        *,
        inherited: list[dict[str, Any]] | None = None,
        moved: bool = False,
    ) -> tuple[dict[int, Any], list[dict[str, Any]]]:
        view = processes.snapshot()
        seeds = processes.scoped_processes(root, view)
        if self.store.journal.exists():
            # Replay expiry's interrupted split transaction before any new
            # read of ownership. Dry-run never enters this mutation path.
            with self.store.locked():
                pass
        known, pids, owners = (
            ([], set(), []) if moved else self.managed_processes(root, view)
        )
        inspections = self.owner_inspections.setdefault(root, [])
        inspections.extend(owner for owner in owners if owner not in inspections)
        check = references.scan(
            root,
            related=[*self.known_processes(root), *known, *seeds, *(inherited or [])],
            inspect_only=inspections,
            managed_pids=pids,
            view=view,
        )
        self.recorded_pids.setdefault(str(root), set()).update(pids)
        self.record_reference_check(root, check, view=view)
        native = processes.agents(root)
        for row in check["references"]:
            ident = row["identity"]
            if not any(agent["identity"] == ident for agent in native):
                # Include fd/maps-only native agents in session/Herdr ownership
                # reconciliation, without trusting a generic child's inherited SID.
                native.append(
                    processes.agent_metadata(ident)
                    or {"identity": ident, "sessions": []}
                )
        return view, native

    def record_reference_check(
        self,
        root: Path,
        check: dict[str, Any],
        *,
        view: dict[int, Any] | None = None,
    ) -> None:
        """Persist every new observed stop obligation before deciding the gate."""
        self.reference_checks.append(check)
        seen = {
            processes.identity_key(item) for item in self.observed.get(str(root), [])
        }
        proof = self.native_proof(root)
        if proof.exists() or any(
            processes.identity_key(item) not in seen for item in check["related"]
        ):
            saved = processes.prepare_stop(
                processes.snapshot() if view is None else view,
                check["related"],
                proof,
            )
            self.observed[str(root)] = saved["tracked"]
        # When stop_tree already confirmed every saved identity ended, a scan
        # seeded with those same identities must not recreate a completed duty.

    def stop_native(
        self, root: Path, native: list[dict[str, Any]], view: dict[int, Any]
    ) -> None:
        proof = self.native_proof(root)
        saved = processes.prepare_stop(
            view, [agent["identity"] for agent in native], proof
        )
        self.observed[str(root)] = saved["tracked"]
        if native:
            for agent in native:
                processes.stop_tree(agent["identity"], proof=proof)
        else:
            processes.stop_tree(None, proof=proof)

    def confirm_references(
        self, root: Path, *, original: Path | None = None
    ) -> dict[str, Any]:
        known = self.known_processes(root)
        pids = set(self.recorded_pids.get(str(root), set()))
        owners = self.owner_inspections.get(root, [])
        if original is not None:
            known.extend(self.known_processes(original))
            pids.update(self.recorded_pids.get(str(original), set()))
            owners = [*owners, *self.owner_inspections.get(original, [])]
        check = references.scan(
            root, related=known, inspect_only=owners, managed_pids=pids
        )
        self.record_reference_check(root, check)
        if check["references"] or check["errors"] or self.native_proof(root).exists():
            raise CleanupError(f"worktree reference gate failed: {check}")
        return check

    def stop_moved(self, root: Path, original: Path, stamp: str) -> None:
        # Select only physical references in quarantine. Do not reread the old
        # path's registry: a successor may already own different jobs there.
        for _ in range(2):
            view, native = self.prepare_native(
                root, inherited=self.known_processes(original), moved=True
            )
            self.loose_runs(root, contract_root=original, discovered_only=True)
            self.stop_native(root, native, view)
            check = references.scan(
                root,
                related=[*self.known_processes(root), *self.known_processes(original)],
                inspect_only=self.owner_inspections.get(original),
                managed_pids=self.recorded_pids.get(str(original), set()),
            )
            self.record_reference_check(root, check)
            if (
                not check["references"]
                and not check["errors"]
                and not self.native_proof(root).exists()
            ):
                return
        self.confirm_references(root, original=original)

    def stop(self, root: Path, stamp: str, *, expiry_id: str) -> None:
        self.released_parents.pop(root, None)
        view, native = self.prepare_native(root)
        errors = []
        for action in (
            lambda: self.registry(root, native, stamp, expiry_id=expiry_id),
            lambda: self.queue(root),
            lambda: self.loose_runs(root),
        ):
            try:
                action()
            except (OSError, ValueError, CleanupError) as exc:
                errors.append(str(exc))
        try:
            self.stop_native(root, native, view)
        except (OSError, ValueError, CleanupError) as exc:
            errors.append(str(exc))
        if processes.agents(root):
            errors.append("native agents remain in expired worktree")
        if self.store.path.exists():
            with self.store.locked():
                for row in self.store.parents.values():
                    expiry = row.get("worktree_expiry", {})
                    if expiry.get("path") == str(root) and (
                        "released_generation" not in expiry
                        or (
                            expiry.get("intent_id") == expiry_id
                            and expiry["released_generation"] == row["generation"]
                            and row["status"] == "released"
                        )
                    ):
                        expiry.update(
                            result="stop_failed" if errors else "stopped", errors=errors
                        )
                self.store.save()
        if errors:
            raise CleanupError("; ".join(errors))
