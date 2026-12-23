"""Mirror, hydrate and evict whole units with durable verification evidence."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import journals, publication
from .filesystem import (
    Snapshot,
    StorageError,
    append_json,
    checkpoint_directory_inodes,
    copy_tree,
    first_few,
    json_records,
    names,
    read_json,
    real_directory,
    remove_tree,
    rename,
    snapshot,
    sync_dir,
    tree_size,
    write_json,
)
from .layout import Config, Unit, discover
from .references import inspect_references
from .usage import Inspector, Usage

IDLE_NS = 14 * 24 * 3600 * 10**9


class BusyUnit(StorageError):
    """Expected temporary use, distinct from unverifiable safety conditions."""


def mounted(config: Config) -> None:
    check = subprocess.run(["mountpoint", "-q", str(config.mount)], check=False)
    if check.returncode != 0:
        raise StorageError(
            f"E: is not mounted at {config.mount}; no mirror or deletion is permitted"
        )
    if config.mount.stat().st_dev == config.repo.stat().st_dev:
        raise StorageError("D: and E: must be different filesystems")
    if config.repo.resolve() != config.repo or config.mount.resolve() != config.mount:
        raise StorageError("storage roots must not traverse symlinks")
    for path, required in ((config.repo, "relatime"), (config.mount, "noatime")):
        info = (
            subprocess.check_output(
                ["findmnt", "-T", str(path), "-n", "-o", "FSTYPE,OPTIONS"], text=True
            )
            .strip()
            .split()
        )
        if len(info) != 2 or info[0] != "ext4" or required not in info[1].split(","):
            raise StorageError(f"{path} must use ext4 with {required}")
    if config.mirror.exists():
        real_directory(config.mirror, config.mount)


class Engine:
    def __init__(
        self,
        config: Config,
        *,
        inspector: Inspector | None = None,
        mount_check: Callable[[Config], None] = mounted,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.config = config
        self.inspector = inspector or Inspector()
        self.process_scope: dict[str, Any] = {}
        self.external_links: list[dict[str, Any]] = []
        self.mount_check = mount_check
        self.clock = clock

    def timestamp(self) -> str:
        return datetime.fromtimestamp(self.clock(), UTC).isoformat()

    @property
    def now_ns(self) -> int:
        return int(self.clock() * 10**9)

    def check_mount(self) -> None:
        self.mount_check(self.config)

    def manifest_path(self, unit: Unit) -> Path:
        key = hashlib.sha256(unit.path.encode()).hexdigest()
        return self.config.mirror / ".storage-tier/manifests" / f"{key}.json"

    def manifest(self, unit: Unit) -> dict[str, Any] | None:
        path = self.manifest_path(unit)
        if not path.exists():
            return None
        value = read_json(path)
        if unit.kind == "checkpoint-files" and value.get("kind") == "checkpoint":
            raise StorageError(
                "legacy whole-ckpt manifest; run explicit index ckpt, then index each ckpt/<directory>"
            )
        if (
            type(value.get("schema_version")) is not int
            or value["schema_version"] != 1
            or value.get("algorithm") != "sha256"
            or value.get("unit") != unit.path
            or value.get("kind") != unit.kind
            or not isinstance(value.get("mirror"), dict)
            or "." not in value["mirror"]
        ):
            raise StorageError(f"invalid manifest: {path}")
        for name, entry in value["mirror"].items():
            if (
                not isinstance(name, str)
                or Path(name).is_absolute()
                or ".." in Path(name).parts
                or not isinstance(entry, dict)
            ):
                raise StorageError(f"invalid manifest entry: {path}")
            if entry.get("kind") not in {"file", "dir"} or not all(
                type(entry.get(key)) is int
                for key in (
                    "dev",
                    "ino",
                    "size",
                    "mtime_ns",
                    "ctime_ns",
                    "atime_ns",
                    "mode",
                    "nlink",
                    "blocks",
                )
            ):
                raise StorageError(f"invalid manifest metadata: {path}")
            if entry["kind"] == "file" and (
                not isinstance(entry.get("sha256"), str) or len(entry["sha256"]) != 64
            ):
                raise StorageError(f"invalid manifest digest: {path}")
        return value

    def record(
        self, unit: Unit, local: Snapshot | None, mirror: Snapshot, *, dry_run: bool
    ) -> dict[str, Any]:
        value = {
            "schema_version": 1,
            "unit": unit.path,
            "kind": unit.kind,
            "verified_at": self.timestamp(),
            "algorithm": "sha256",
            "local": local.entries if local is not None else None,
            "mirror": mirror.entries,
        }
        if not dry_run:
            self.check_mount()
            write_json(self.manifest_path(unit), value)
            self.audit(
                "verified",
                unit,
                bytes=mirror.bytes,
                algorithm="sha256",
                both_sides=local is not None,
            )
        return value

    def audit(self, event: str, unit: Unit | None = None, **details: Any) -> None:
        append_json(
            self.config.state / "audit.jsonl",
            {
                "event": event,
                "unit": unit.path if unit else None,
                "time": self.timestamp(),
                "process_scope": self.process_scope,
                **(
                    {"unmanaged_links_D": self.external_links}
                    if self.external_links
                    else {}
                ),
                **details,
            },
        )

    @contextmanager
    def locked(
        self, *, dry_run: bool, reference_targets: bool = True
    ) -> Iterator[None]:
        self.check_mount()  # Never create even a lock when E: is missing.
        self.external_links = inspect_references(
            self.config, read_targets=reference_targets
        )
        if dry_run:
            yield
            return
        self.config.state.mkdir(mode=0o700, exist_ok=True)
        fd = os.open(
            self.config.state / "lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
        )
        with os.fdopen(fd, "w") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise StorageError("another storage operation is running") from exc
            yield

    def path(self, unit: Unit, *, mirror: bool = False) -> Path:
        if unit.path == "ckpt" and unit.kind != "checkpoint-files":
            raise StorageError(
                "whole-ckpt units are retired; index checkpoint children and root files"
            )
        base = self.config.mirror if mirror else self.config.repo
        path = base / unit.path
        try:
            real_directory(path, self.config.mount if mirror else base)
        except FileNotFoundError:
            if not mirror and (self.config.mirror / unit.path).exists():
                raise StorageError(
                    f"unit is archived on E: and missing on D: {unit.path}; use storage_tier hydrate {unit.path}"
                ) from None
            raise
        if unit.sweepable:
            self.check_checkpoint_alias(path, base)
        return path

    def check_checkpoint_alias(self, path: Path, base: Path) -> None:
        info = path.lstat()
        if (info.st_dev, info.st_ino) in checkpoint_directory_inodes(base):
            raise StorageError(
                f"checkpoint directory alias cannot be a sweepable unit: {path}"
            )

    def recovery_path(self, unit: Unit) -> Path:
        return self.config.state / "recovery-required" / self.manifest_path(unit).name

    def require_complete_local(self, unit: Unit) -> None:
        if os.path.lexists(self.recovery_path(unit)):
            raise StorageError(
                f"partial/unverified recovery blocks mirror and eviction: {unit.path}; "
                "preserve the recovered tree, then hydrate or verify the complete E: copy"
            )

    def clear_recovery(self, unit: Unit) -> None:
        marker = self.recovery_path(unit)
        if os.path.lexists(marker):
            self.audit("recovery_verified", unit, verification="sha256-both-sides")
            marker.unlink()
            sync_dir(marker.parent)

    def observe_usage(self, usage: Usage) -> None:
        """Keep command-wide retry evidence alongside the latest process census."""
        previous = self.process_scope.get("rechecks")
        current = usage.scope()
        checks = current["rechecks"]
        if previous is not None:
            for name in ("attempts", "wait_seconds"):
                checks[name] += previous[name]
            checks["processes"] = previous["processes"] + checks["processes"]
            checks["resolved_processes"] = len(
                {
                    (record["pid"], record["starttime_ticks"])
                    for record in checks["processes"]
                    if record["outcome"] != "unknown"
                }
            )
        self.process_scope.clear()
        self.process_scope.update(current)

    def quiet(
        self, unit: Unit, path: Path, tree: Snapshot, *, destructive: bool = False
    ) -> None:
        usage = self.inspector.inspect(
            (self.config.repo / unit.path, path), tree, check_mounts=destructive
        )
        self.observe_usage(usage)
        if usage.unknown:
            raise StorageError("usage cannot be verified: " + "; ".join(usage.unknown))
        if usage.busy:
            raise BusyUnit("; ".join(usage.busy))

    def assert_idle(self, tree: Snapshot) -> None:
        last = tree.last_access_ns
        if last is None:
            raise BusyUnit("empty unit has no regular-file atime; keeping it")
        if last > self.now_ns - IDLE_NS:
            raise BusyUnit("regular-file atime is less than 14 days old")

    def check_mirror(self, unit: Unit, manifest: dict[str, Any]) -> Snapshot:
        self.check_mount()
        observed = snapshot(self.path(unit, mirror=True))
        recorded = Snapshot(manifest["mirror"])
        if not recorded.same_metadata(observed):
            raise StorageError(
                f"E: size/mtime/ctime or tree changed since verification: {unit.path} "
                f"({recorded.differences(observed)})"
            )
        return observed

    def check_contents(
        self, unit: Unit, manifest: dict[str, Any], tree: Snapshot
    ) -> None:
        """Compare a hashed E: tree with its record; no command replaces the evidence."""
        different = Snapshot(manifest["mirror"]).different_contents(tree)
        if different:
            raise StorageError(
                "E: SHA-256 does not match its recorded manifest: "
                f"{unit.path} ({different})"
            )

    def recheck_links(self, unit: Unit, *, dry_run: bool) -> dict[str, Any] | None:
        """Renew E: metadata if only link counts or ctime changed and every hash matches."""
        manifest = self.manifest(unit)
        if (
            manifest is None
            or unit.kind == "checkpoint-files"
            or not os.path.lexists(self.config.mirror / unit.path)
        ):
            return None
        self.check_mount()
        path = self.path(unit, mirror=True)
        recorded, before = Snapshot(manifest["mirror"]), snapshot(path)
        links = recorded.relinked(before)
        if not links:
            return None
        self.quiet(unit, path, before)
        current = snapshot(path, hashes=True)
        if not before.same_metadata(current):
            raise StorageError("E: changed while rechecking hardlinked files")
        self.check_contents(unit, manifest, current)
        self.quiet(unit, path, current)
        renewed = {
            **manifest,
            "verified_at": self.timestamp(),
            "mirror": current.entries,
        }
        if not dry_run:
            self.check_mount()
            write_json(self.manifest_path(unit), renewed)
            self.audit(
                "mirror_links_rechecked",
                unit,
                bytes=current.bytes,
                files=len(links),
                # `files` is the full count: a large unit lists its first names only.
                link_counts=dict(sorted(links.items())[:20]),
                verification="E-sha256-against-manifest",
                previous_verified_at=manifest["verified_at"],
            )
        return {
            "action": "would_recheck_links" if dry_run else "links_rechecked",
            "bytes": current.bytes,
            "files": len(links),
            "manifest": renewed,
        }

    def ensure_parent(self, path: Path, base: Path) -> None:
        if base == self.config.mirror and not base.exists():
            self.ensure_parent(base, self.config.mount)
        current = base
        for part in path.relative_to(base).parts:
            if not current.exists():
                current.mkdir()
            real_directory(
                current, self.config.mount if base == self.config.mirror else base
            )
            current /= part
        if not current.exists():
            current.mkdir()
        real_directory(
            current, self.config.mount if base == self.config.mirror else base
        )

    def index(self, unit: Unit, *, dry_run: bool) -> dict[str, Any]:
        if unit.kind == "checkpoint-files":
            from .checkpoint_files import operate

            return operate(self, unit, "index", dry_run=dry_run)
        path = self.path(unit, mirror=True)
        before = snapshot(path)
        if not dry_run:
            self.quiet(unit, path, before)
        tree = snapshot(path, hashes=True)
        if not before.same_metadata(tree):
            raise StorageError("E: changed while indexing")
        previous = self.manifest(unit)
        if previous is not None:
            self.check_contents(unit, previous, tree)
        if not dry_run:
            self.quiet(unit, path, tree)
        manifest = self.record(unit, None, tree, dry_run=dry_run)
        digest = hashlib.sha256(
            json.dumps(tree.content(), sort_keys=True).encode()
        ).hexdigest()
        preserved = all(
            entry["atime_ns"] == tree.entries[name]["atime_ns"]
            for name, entry in before.entries.items()
        )
        return {
            "action": "would_index" if dry_run else "indexed",
            "bytes": tree.bytes,
            "files": sum(e["kind"] == "file" for e in tree.entries.values()),
            "sha256_tree": digest,
            "atime_preserved": preserved,
            "manifest": manifest,
        }

    def verify(self, unit: Unit, *, dry_run: bool) -> dict[str, Any]:
        if unit.kind == "checkpoint-files":
            from .checkpoint_files import operate

            return operate(self, unit, "verify", dry_run=dry_run)
        local_path, mirror_path = self.path(unit), self.path(unit, mirror=True)
        local_before = snapshot(local_path)
        self.quiet(unit, local_path, local_before)
        mirror_before = snapshot(mirror_path)
        self.quiet(unit, mirror_path, mirror_before)
        local, mirror = (
            snapshot(local_path, hashes=True),
            snapshot(mirror_path, hashes=True),
        )
        if (
            not local_before.same_metadata(local)
            or not mirror_before.same_metadata(mirror)
            or local.content() != mirror.content()
        ):
            raise StorageError(f"SHA-256/tree mismatch: {unit.path}")
        if not local.same_metadata(snapshot(local_path)) or not mirror.same_metadata(
            snapshot(mirror_path)
        ):
            raise StorageError("unit changed during verification")
        self.quiet(unit, local_path, local)
        self.quiet(unit, mirror_path, mirror)
        manifest = self.record(unit, local, mirror, dry_run=dry_run)
        if not dry_run:
            self.clear_recovery(unit)
        return {
            "action": "would_verify" if dry_run else "verified",
            "bytes": local.bytes,
            "manifest": manifest,
        }

    def cycle(self, unit: Unit, *, dry_run: bool) -> dict[str, Any]:
        """Mirror one unit, or sweep it if its D: copy is idle."""
        links: dict[str, Any] = {}
        evidence: dict[str, Any] | None = None
        rechecked = self.recheck_links(unit, dry_run=dry_run)
        if rechecked is not None:
            renewed = rechecked.pop("manifest")
            links = {"mirror_links": rechecked}
            # A dry-run saves no renewed record, so the later steps are given it.
            evidence = renewed if dry_run else None
        if unit.sweepable and self.manifest(unit) is not None:
            try:
                self.assert_idle(snapshot(self.path(unit)))
            except BusyUnit:
                pass
            else:
                return {
                    **links,
                    **self.sweep(unit, dry_run=dry_run, evidence=evidence),
                }
        result = self.mirror(unit, dry_run=dry_run, evidence=evidence)
        proposed = result.pop("manifest", None)
        if result["action"] == "would_mirror":
            result["next"] = "verify the published mirror before eviction"
        else:
            result["eviction"] = self.sweep(
                unit, dry_run=dry_run, evidence=proposed if dry_run else None
            )
        return {**links, **result}

    def sweep(
        self, unit: Unit, *, dry_run: bool, evidence: dict[str, Any] | None
    ) -> dict[str, Any]:
        """Evict without an operator, unless E: files have names outside the unit.

        A write through such a name would reach the only copy left after eviction.
        `evict` compares this record with E: again before it removes anything.
        """
        manifest = evidence if evidence is not None else self.manifest(unit)
        if unit.sweepable and manifest is not None:
            shared = Snapshot(manifest["mirror"]).shared_files()
            if shared:
                return {
                    "action": "kept",
                    "reason": (
                        "E: files are hardlinked outside the unit "
                        f"({first_few(shared)}); remove those links, or run evict "
                        "to accept that a write through them changes the only copy"
                    ),
                }
        try:
            return self.evict(unit, dry_run=dry_run, evidence=evidence)
        except BusyUnit as exc:
            return {"action": "kept", "reason": str(exc)}

    def mirror(
        self, unit: Unit, *, dry_run: bool, evidence: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        if evidence is not None and not dry_run:
            raise StorageError("unpublished manifests may only be used in a dry-run")
        if unit.kind == "checkpoint-files":
            from .checkpoint_files import operate

            return operate(self, unit, "mirror", dry_run=dry_run)
        self.require_complete_local(unit)
        source = self.path(unit)
        before = snapshot(source)
        self.quiet(unit, source, before)
        destination = self.config.mirror / unit.path
        old_manifest = evidence if evidence is not None else self.manifest(unit)
        old: Snapshot | None = None
        if os.path.lexists(destination):
            old = snapshot(self.path(unit, mirror=True))
            self.quiet(unit, destination, old)
            if old_manifest is not None:
                self.check_mirror(unit, old_manifest)
                if old_manifest.get("local") is not None and Snapshot(
                    old_manifest["local"]
                ).same_metadata(before):
                    return {
                        "action": "unchanged",
                        "bytes": before.bytes,
                        "manifest": old_manifest,
                    }
        local = snapshot(source, hashes=True)
        if not before.same_metadata(local):
            raise StorageError("D: changed while mirroring")
        if old is not None:
            mirror = snapshot(destination, hashes=True)
            if not old.same_metadata(mirror):
                raise StorageError("E: changed while mirroring")
            old = mirror  # Keep the old mirror's verified hashes for retirement.
            if local.content() == mirror.content():
                self.quiet(unit, source, snapshot(source))
                self.quiet(unit, destination, mirror)
                if not local.same_metadata(snapshot(source)):
                    raise StorageError("D: changed while verifying E:")
                manifest = self.record(unit, local, mirror, dry_run=dry_run)
                return {
                    "action": "would_verify" if dry_run else "verified",
                    "bytes": local.bytes,
                    "manifest": manifest,
                }
            if old_manifest is None:
                raise StorageError(
                    "unrecorded E: unit differs from D:; refusing to overwrite the authoritative copy"
                )
        if dry_run:
            return {
                "action": "would_mirror",
                "bytes": local.bytes,
                "eviction": "requires a published and verified mirror",
            }
        self.check_mount()
        self.ensure_parent(destination.parent, self.config.mirror)
        stage = destination.with_name(f".storage-tier-stage-{uuid.uuid4().hex}")
        published = False
        copied: Snapshot | None = None
        receipt = publication.prepare(
            self,
            unit,
            "mirror",
            source,
            destination,
            stage,
            local,
            None,
            old,
            old_manifest,
        )
        try:
            copy_tree(source, stage, local)
            copied = snapshot(stage, hashes=True)
            if copied.content() != local.content() or not local.same_metadata(
                snapshot(source)
            ):
                raise StorageError(
                    "copy/source failed SHA-256 or stability verification"
                )
            self.quiet(unit, source, snapshot(source))
            self.check_mount()
            if old is not None:
                if not old.same_metadata(snapshot(destination)):
                    raise StorageError("E: changed before publication")
                self.quiet(unit, destination, old, destructive=True)
            publication.verified(receipt, copied)
            rename(stage, destination, exchange=old is not None)
            published = True
            final = snapshot(destination)
            if not copied.same_metadata(final, moved=True):
                raise StorageError(
                    "E: changed during publication; refusing to record stale hashes"
                )
            for name, entry in final.entries.items():
                if entry["kind"] == "file":
                    entry["sha256"] = copied.entries[name]["sha256"]
            manifest = self.record(unit, local, final, dry_run=False)
            publication.complete(*receipt)
            if old is not None:
                self.remove_stage(unit, stage, old)
            return {"action": "mirrored", "bytes": local.bytes, "manifest": manifest}
        finally:
            # After an exchange, preserve the old mirror if manifest publication
            # failed; its named staging path is reported by discovery on retry.
            if receipt[1]["phase"] == "copying" and not published and stage.exists():
                if copied is not None and copied.content() == local.content():
                    self.remove_stage(
                        unit, stage, copied, purpose="discard-mirror-stage"
                    )
                    publication.complete(*receipt)
                else:
                    self.audit(
                        "stage_preserved",
                        unit,
                        stage=str(stage),
                        operation="mirror",
                        reason="unpublished copy has no complete verified removal plan",
                    )

    def remove_stage(
        self,
        unit: Unit,
        stage: Path,
        expected: Snapshot,
        *,
        purpose: str = "retire-mirror",
        mirror: bool = True,
    ) -> None:
        """Remove only a verified stage, with the eviction safety path."""
        base = self.config.mirror if mirror else self.config.repo
        anchor = self.config.mount if mirror else base
        transaction_id = uuid.uuid4().hex
        retained = stage.with_name(f".storage-tier-retained-{transaction_id}")
        transaction = self.config.state / "transactions" / f"{transaction_id}.json"
        journal = self.config.state / "removals" / f"{transaction_id}.jsonl"
        removed: list[str] = []
        incidents: list[dict[str, Any]] = []

        def progress(event: dict[str, Any]) -> None:
            append_json(journal, {"time": self.timestamp(), **event})
            if event["event"] == "removed":
                removed.append(event["entry"])
            elif event["event"] == "file_removal_failed":
                incidents.append(event)

        record = {
            "schema_version": 1,
            "operation": purpose,
            "storage": "E" if mirror else "D",
            "unit": unit.path,
            "kind": unit.kind,
            "quarantine": str(stage.relative_to(base)),
            "retained": str(retained.relative_to(base)),
            "dev": expected.entries["."]["dev"],
            "ino": expected.entries["."]["ino"],
            "phase": "prepared",
            "removal_plan": expected.entries,
            "removal_journal": str(journal.relative_to(self.config.state)),
        }
        write_json(transaction, record)
        try:
            self.check_mount()
            real_directory(stage, anchor)
            moved = snapshot(stage)
            if not expected.same_metadata(moved, moved=True) or any(
                entry["kind"] == "file"
                and entry["atime_ns"] != moved.entries[name]["atime_ns"]
                for name, entry in expected.entries.items()
            ):
                raise StorageError(
                    "verified stage changed before removal; preserving it"
                )
            for name, entry in moved.entries.items():
                if entry["kind"] == "file":
                    entry["sha256"] = expected.entries[name]["sha256"]
            self.quiet(unit, stage, moved, destructive=True)
            retained.mkdir(mode=0o700)
            sync_dir(retained.parent)
            info = retained.lstat()
            record["retained_identity"] = {"dev": info.st_dev, "ino": info.st_ino}
            record["phase"], record["removal_plan"] = "verified", moved.entries
            write_json(transaction, record)
            remove_tree(
                stage,
                moved,
                retained=retained,
                retained_identity=(info.st_dev, info.st_ino),
                progress=progress,
            )
            self.audit(
                "mirror_retired" if purpose == "retire-mirror" else "stage_discarded",
                unit,
                transaction=transaction_id,
                operation=purpose,
                removed_entries=removed,
                removal_journal=str(journal),
            )
            record["phase"] = "complete"
            write_json(transaction, record)
            transaction.unlink()
            sync_dir(transaction.parent)
        except BaseException as exc:
            self.audit(
                "stage_removal_interrupted",
                unit,
                transaction=transaction_id,
                operation=purpose,
                stage=str(stage),
                error=str(exc),
                removed_entries=removed,
                removal_failures=incidents,
                partial_deletion_possible=record["phase"] == "verified",
                removal_journal=str(journal),
            )
            if isinstance(exc, BusyUnit):
                raise StorageError(
                    f"stage removal is in use after publication: {exc}"
                ) from exc
            raise

    def hydrate(self, unit: Unit, *, dry_run: bool) -> dict[str, Any]:
        if unit.kind == "checkpoint-files":
            from .checkpoint_files import operate

            return operate(self, unit, "hydrate", dry_run=dry_run)
        destination = self.config.repo / unit.path
        with suppress(FileNotFoundError):
            real_directory(destination.parent, self.config.repo)
        if os.path.lexists(destination):
            raise StorageError(
                f"D: destination already exists; refusing to merge or overwrite: {destination}"
            )
        source = self.path(unit, mirror=True)
        before = snapshot(source)
        self.quiet(unit, source, before)
        previous = self.manifest(unit)
        # A change of link counts or ctime alone is settled by the full hash comparison.
        if previous is not None and not Snapshot(previous["mirror"]).relinked(before):
            self.check_mirror(unit, previous)
        mirror = snapshot(source, hashes=True)
        if not before.same_metadata(mirror):
            raise StorageError("E: changed during hydrate")
        if previous is not None:
            self.check_contents(unit, previous, mirror)
        if dry_run:
            return {"action": "would_hydrate", "bytes": mirror.bytes}
        self.check_mount()
        self.ensure_parent(destination.parent, self.config.repo)
        stage = destination.with_name(f".storage-tier-hydrate-{uuid.uuid4().hex}")
        local: Snapshot | None = None
        receipt = publication.prepare(
            self,
            unit,
            "hydrate",
            source,
            destination,
            stage,
            mirror,
            None,
            None,
            previous,
        )
        try:
            copy_tree(source, stage, mirror, now_ns=self.now_ns)
            local = snapshot(stage, hashes=True)
            if local.content() != mirror.content() or not mirror.same_metadata(
                snapshot(source)
            ):
                raise StorageError("hydrate copy/source verification failed")
            self.quiet(unit, source, snapshot(source))
            self.check_mount()
            publication.verified(receipt, local)
            rename(stage, destination)
            final = snapshot(destination)
            if not local.same_metadata(final, moved=True):
                raise StorageError(
                    "D: changed during hydrate publication; refusing to record stale hashes"
                )
            for name, entry in final.entries.items():
                if entry["kind"] == "file":
                    entry["sha256"] = local.entries[name]["sha256"]
            self.record(unit, final, mirror, dry_run=False)
            publication.complete(*receipt)
            self.audit(
                "hydrated", unit, bytes=mirror.bytes, verification="sha256-both-sides"
            )
            self.clear_recovery(unit)
            return {"action": "hydrated", "bytes": mirror.bytes}
        finally:
            if receipt[1]["phase"] == "copying" and stage.exists():
                if local is not None and local.content() == mirror.content():
                    self.remove_stage(
                        unit,
                        stage,
                        local,
                        purpose="discard-hydrate-stage",
                        mirror=False,
                    )
                    publication.complete(*receipt)
                else:
                    self.audit(
                        "stage_preserved",
                        unit,
                        stage=str(stage),
                        operation="hydrate",
                        reason="unpublished copy has no complete verified removal plan",
                    )

    def evict(
        self, unit: Unit, *, dry_run: bool, evidence: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        if evidence is not None and not dry_run:
            raise StorageError("unpublished manifests may only be used in a dry-run")
        if not unit.sweepable:
            return {
                "action": "kept",
                "reason": "resident input is mirror-only"
                if unit.kind == "resident"
                else "ckpt is mirror-only",
            }
        self.require_complete_local(unit)
        source = self.path(unit)
        before = snapshot(source)
        self.assert_idle(before)
        self.quiet(unit, source, before, destructive=True)
        manifest = evidence if evidence is not None else self.manifest(unit)
        if manifest is None:
            raise StorageError(
                f"no verified mirror manifest: {unit.path}; run mirror first"
            )
        self.check_mirror(unit, manifest)
        local = snapshot(source, hashes=True)
        if (
            not before.same_metadata(local)
            or local.content() != Snapshot(manifest["mirror"]).content()
        ):
            raise StorageError(
                f"D: SHA-256/tree mismatch against manifest: {unit.path}"
            )
        final = snapshot(source)
        if not local.same_metadata(final):
            raise StorageError("D: changed before eviction")
        self.assert_idle(final)
        self.quiet(unit, source, final, destructive=True)
        self.check_mirror(unit, manifest)
        detail = {
            **final.allocation(),
            "verification": "D-sha256+E-size-mtime-ctime",
            "manifest_verified_at": manifest["verified_at"],
            "last_access_ns": final.last_access_ns,
        }
        if dry_run:
            return {"action": "would_evict", **detail}
        transaction_id = uuid.uuid4().hex
        quarantine = source.with_name(f".storage-tier-trash-{transaction_id}")
        retained = source.with_name(f".storage-tier-retained-{transaction_id}")
        transaction = self.config.state / "transactions" / f"{transaction_id}.json"
        removal_journal = self.config.state / "removals" / f"{transaction_id}.jsonl"
        removed_entries: list[str] = []
        incidents: list[dict[str, Any]] = []

        def removal_progress(event: dict[str, Any]) -> None:
            append_json(removal_journal, {"time": self.timestamp(), **event})
            if event["event"] == "removed":
                removed_entries.append(event["entry"])
            elif event["event"] == "file_removal_failed":
                incidents.append(event)

        record = {
            "schema_version": 1,
            "unit": unit.path,
            "kind": unit.kind,
            "quarantine": str(quarantine.relative_to(self.config.repo)),
            "retained": str(retained.relative_to(self.config.repo)),
            "dev": final.entries["."]["dev"],
            "ino": final.entries["."]["ino"],
            "phase": "prepared",
            "removal_journal": str(removal_journal.relative_to(self.config.state)),
            **detail,
        }
        write_json(transaction, record)
        free_before = os.statvfs(source).f_bavail * os.statvfs(source).f_frsize
        moved_identity: tuple[int, int] | None = None
        try:
            rename(source, quarantine)
            moved_info = quarantine.lstat()
            moved_identity = (moved_info.st_dev, moved_info.st_ino)
            record["moved"] = {"dev": moved_identity[0], "ino": moved_identity[1]}
            write_json(transaction, record)
            moved = snapshot(quarantine)
            if not final.same_metadata(moved, moved=True):
                raise StorageError("D: unit was replaced or changed during quarantine")
            self.assert_idle(moved)
            self.quiet(unit, quarantine, moved, destructive=True)
            self.check_mirror(unit, manifest)
            real_directory(quarantine, self.config.repo)
            self.check_checkpoint_alias(quarantine, self.config.repo)
            for name, entry in moved.entries.items():
                if entry["kind"] == "file":
                    entry["sha256"] = local.entries[name]["sha256"]
            retained.mkdir(mode=0o700)
            sync_dir(retained.parent)
            retained_info = retained.lstat()
            record["retained_identity"] = {
                "dev": retained_info.st_dev,
                "ino": retained_info.st_ino,
            }
            record["phase"] = "verified"
            record["removal_plan"] = moved.entries
            write_json(transaction, record)
            self.audit("deletion_verified", unit, transaction=transaction_id, **detail)
            remove_tree(
                quarantine,
                moved,
                retained=retained,
                retained_identity=(retained_info.st_dev, retained_info.st_ino),
                progress=removal_progress,
            )
            sync_dir(quarantine.parent)
            free_after = (
                os.statvfs(self.config.repo).f_bavail
                * os.statvfs(self.config.repo).f_frsize
            )
            result = {
                "action": "evicted",
                "observed_free_delta_bytes": free_after - free_before,
                **detail,
            }
            self.audit(
                "deleted",
                unit,
                transaction=transaction_id,
                removal_journal=str(removal_journal),
                removed_entries=removed_entries,
                **result,
            )
            record["phase"] = "complete"
            write_json(transaction, record)
            transaction.unlink()
            sync_dir(transaction.parent)
            return result
        except BaseException as exc:
            # Restore only our pinned unit. A successor at the original name is
            # preserved, and an occupied origin leaves a recoverable quarantine.
            if moved_identity is not None and os.path.lexists(quarantine):
                with suppress(OSError):
                    current = quarantine.lstat()
                    if (current.st_dev, current.st_ino) == moved_identity:
                        rename(quarantine, source)
            self.audit(
                "deletion_interrupted",
                unit,
                transaction=transaction_id,
                error=str(exc),
                removal_journal=str(removal_journal),
                removed_entries=removed_entries,
                partial_deletion_possible=record["phase"] == "verified",
                removal_failures=incidents,
            )
            raise

    def archive_retained(
        self,
        value: dict[str, Any],
        name: str,
        source: Path,
        *,
        base: Path | None = None,
    ) -> Path | None:
        base = self.config.repo if base is None else base
        raw = value.get("retained")
        if raw is None:
            return None
        if not isinstance(raw, str):
            raise StorageError("invalid retained-entry path")
        retained = base / raw
        if retained.parent != source.parent or not retained.name.startswith(
            ".storage-tier-retained-"
        ):
            raise StorageError("invalid retained-entry path in transaction")
        assets = base / ".storage-tier/recovered-assets" / Path(name).stem
        if not os.path.lexists(retained) and not os.path.lexists(assets):
            return None
        expected = value.get("retained_identity")
        if expected is None and os.path.lexists(retained):
            # A process can stop after mkdir and before recording this identity.
            # Establish custody for archival only, never authorize deletion.
            anchor = self.config.mount if base == self.config.mirror else base
            real_directory(retained, anchor)
            info = retained.lstat()
            expected = {"dev": info.st_dev, "ino": info.st_ino}
            value["retained_identity"] = expected
            value["retained_identity_observed_during_recovery"] = True
            write_json(self.config.state / "transactions" / name, value)
        if not isinstance(expected, dict) or set(expected) != {"dev", "ino"}:
            raise StorageError(
                "retained directory identity is unproven; manual inspection required"
            )
        current = retained if os.path.lexists(retained) else assets
        anchor = self.config.mount if base == self.config.mirror else self.config.repo
        real_directory(current, anchor)
        info = current.lstat()
        if (info.st_dev, info.st_ino) != (expected["dev"], expected["ino"]):
            raise StorageError(
                "retained directory identity changed; manual inspection required"
            )
        if current == retained:
            assets.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            real_directory(assets.parent, anchor)
            rename(retained, assets)
        value["retained_archive"] = str(assets)
        return assets

    def recover_stage_removal(
        self, unit: Unit, value: dict[str, Any], name: str
    ) -> dict[str, Any]:
        """Archive remnants on their own tier, never roll back publication."""
        purpose = value.get("operation")
        mirror = purpose in {"retire-mirror", "discard-mirror-stage"}
        if value.get("storage") != ("E" if mirror else "D"):
            raise StorageError("invalid stage removal storage")
        base = self.config.mirror if mirror else self.config.repo
        anchor = self.config.mount if mirror else base
        source = base / unit.path
        stage = base / value["quarantine"]
        prefix = ".storage-tier-stage-" if mirror else ".storage-tier-hydrate-"
        if stage.parent != source.parent or not stage.name.startswith(prefix):
            raise StorageError("invalid removal stage path")
        archive_tree = base / ".storage-tier/recovered-trees" / Path(name).stem
        current = stage if os.path.lexists(stage) else archive_tree
        tree: str | None = None
        if os.path.lexists(current):
            real_directory(current, anchor)
            info = current.lstat()
            if (info.st_dev, info.st_ino) != (value["dev"], value["ino"]):
                raise StorageError("stage identity changed; manual inspection required")
            if current == stage:
                self.ensure_parent(archive_tree.parent, base)
                rename(stage, archive_tree)
            tree = str(archive_tree)
        elif value["phase"] == "prepared":
            raise StorageError("prepared stage is missing; manual inspection required")
        assets = self.archive_retained(value, name, source, base=base)
        archive = self.config.state / "recovered-transactions" / name
        value["tree_archive"] = tree
        write_json(archive, value)
        required = purpose == "retire-mirror" and value["phase"] != "complete"
        if required:
            write_json(
                self.recovery_path(unit),
                {
                    "unit": unit.path,
                    "transaction": name,
                    "recovery_plan": str(archive),
                    "tree_archive": tree,
                    "retained_assets": str(assets) if assets else None,
                    "removal_journal": value.get("removal_journal"),
                },
            )
        self.audit(
            "stage_removal_recovery",
            unit,
            transaction=name,
            tree_archive=tree,
            operation=purpose,
            retained_assets=str(assets) if assets else None,
            recovery_required=required,
        )
        transaction = self.config.state / "transactions" / name
        transaction.unlink()
        sync_dir(transaction.parent)
        return {
            "unit": unit.path,
            "action": "stage_archived",
            "operation": purpose,
            "tree_archive": tree,
            "retained_assets": str(assets) if assets else None,
            "recovery_plan": str(archive),
            "recovery_required": required,
            "partial_deletion_possible": value["phase"] == "verified",
        }

    def recover(self) -> list[dict[str, Any]]:
        directory = self.config.state / "transactions"
        results: list[dict[str, Any]] = []
        for name in json_records(directory):
            value = read_json(directory / name)
            if value.get("schema_version") != 1 or value.get("phase") not in {
                "prepared",
                "verified",
                "complete",
            }:
                raise StorageError(
                    "invalid deletion transaction; manual inspection required"
                )
            unit = Unit(value["unit"], value["kind"])
            if value.get("operation") in {
                "retire-mirror",
                "discard-mirror-stage",
                "discard-hydrate-stage",
            }:
                if unit not in (
                    discover(self.config, self.config.repo).units
                    + discover(self.config, self.config.mirror).units
                ):
                    raise StorageError(
                        "stage transaction unit is not independently discovered"
                    )
                results.append(self.recover_stage_removal(unit, value, name))
                continue
            if unit not in discover(self.config, self.config.mirror).units:
                raise StorageError(
                    "transaction unit is not an independently discovered E: unit"
                )
            source = self.config.repo / unit.path
            quarantine = self.config.repo / value["quarantine"]
            real_directory(source.parent, self.config.repo)
            if quarantine.parent != source.parent or not quarantine.name.startswith(
                ".storage-tier-trash-"
            ):
                raise StorageError("invalid transaction quarantine")
            if os.path.lexists(quarantine):
                info = quarantine.lstat()
                moved = value.get("moved", {"dev": value["dev"], "ino": value["ino"]})
                if not isinstance(moved, dict) or set(moved) != {"dev", "ino"}:
                    raise StorageError("invalid moved quarantine identity")
                if (info.st_dev, info.st_ino) != (moved["dev"], moved["ino"]):
                    raise StorageError(
                        "quarantine identity changed; manual inspection required"
                    )
                if (info.st_dev, info.st_ino) != (value["dev"], value["ino"]):
                    rename(quarantine, source)
                    self.audit("successor_restored", unit, transaction=name)
                    (directory / name).unlink()
                    sync_dir(directory)
                    raise StorageError(
                        "a successor was quarantined during a race; restored without deletion"
                    )
                rename(quarantine, source)
                action = "restored_after_interruption"
            elif source.exists():
                info = source.lstat()
                if (info.st_dev, info.st_ino) != (value["dev"], value["ino"]):
                    raise StorageError(
                        "recovered source identity changed; manual inspection required"
                    )
                action = "kept_after_interruption"
            elif value["phase"] in {"verified", "complete"}:
                action = "removed_before_interruption"
            else:
                raise StorageError(
                    "prepared transaction has neither source nor quarantine"
                )
            retained_assets = self.archive_retained(value, name, source)
            self.audit(
                "deletion_recovery",
                unit,
                action=action,
                transaction=name,
                prior_phase=value["phase"],
                removal_journal=value.get("removal_journal"),
                retained_assets=str(retained_assets) if retained_assets else None,
            )
            # Keep the verified full-entry plan after clearing the active blocker.
            # The append-only journal also retains intents whose outcome may be
            # unknown if a process died between unlink and its completion record.
            archive = self.config.state / "recovered-transactions" / name
            write_json(archive, value)
            recovery_required = value["phase"] == "verified" and (
                not source.exists()
                or "removal_plan" not in value
                or not Snapshot(value["removal_plan"]).same_metadata(
                    snapshot(source), moved=True
                )
                or (retained_assets is not None and bool(names(retained_assets)))
            )
            if recovery_required:
                write_json(
                    self.recovery_path(unit),
                    {
                        "unit": unit.path,
                        "transaction": name,
                        "recovery_plan": str(archive),
                        "removal_journal": value.get("removal_journal"),
                        "retained_assets": str(retained_assets)
                        if retained_assets
                        else None,
                    },
                )
            (directory / name).unlink()
            sync_dir(directory)
            results.append(
                {
                    "unit": unit.path,
                    "action": action,
                    "partial_deletion_possible": value["phase"] == "verified",
                    "removal_journal": value.get("removal_journal"),
                    "recovery_plan": str(archive),
                    "recovery_required": recovery_required,
                    "retained_assets": str(retained_assets)
                    if retained_assets
                    else None,
                }
            )
        from .checkpoint_files import recover as recover_checkpoint_files

        results.extend(publication.recover(self))
        results.extend(recover_checkpoint_files(self))
        return results

    def run(
        self, command: str, requested: list[str], *, dry_run: bool
    ) -> tuple[int, dict[str, Any]]:
        if command == "cycle" and not dry_run and not requested:
            marker_path = self.config.state / "active.json"
            if not marker_path.exists():
                raise StorageError(
                    "automatic cycle requires activate after migration and host validation"
                )
            marker = read_json(marker_path)
            if marker != {
                "schema_version": 1,
                "repository": str(self.config.repo),
                "mirror_mount": str(self.config.mount),
            }:
                raise StorageError(
                    "automatic cycle activation does not match this repository and mount"
                )
        with self.locked(
            dry_run=dry_run or command == "scan",
            reference_targets=not (dry_run and requested and command != "scan"),
        ):
            temporaries = journals.inspect_json(self.config.repo, self.config.mirror)
            repaired_logs = journals.inspect_logs(
                self.config.state, repair=command == "recover" and not dry_run
            )
            local = discover(self.config, self.config.repo)
            mirror = discover(self.config, self.config.mirror)
            inventory = {u.path: u for u in [*local.units, *mirror.units]}
            report: dict[str, Any] = {
                "command": command,
                "dry_run": dry_run or command == "scan",
                "time": self.timestamp(),
                "repo": str(self.config.repo),
                "mirror": str(self.config.mirror),
                "layout_errors": local.errors + mirror.errors,
                "unmanaged": {"D": local.unmanaged, "E": mirror.unmanaged},
                "output_references": {"D": local.references, "E": mirror.references},
                "legacy_outputs": {
                    "D": local.legacy_outputs,
                    "E": mirror.legacy_outputs,
                },
                "results": [],
                "unmanaged_links_D": self.external_links,
                "uncommitted_json": temporaries,
            }
            usage = self.inspector.inspect((), Snapshot({}))
            self.process_scope.clear()
            self.process_scope.update(usage.scope())
            report["process_scope"] = self.process_scope
            report["usage"] = {"busy": usage.busy, "unknown": usage.unknown}
            if not dry_run and command != "scan":
                for repair in repaired_logs:
                    self.audit("journal_repaired", **repair)
                self.audit("process_scope", operation=command)
            if command == "scan":
                sizes = []
                for path in mirror.unmanaged:
                    if len(Path(path).parts) == 2 and Path(path).parts[0] == "data":
                        try:
                            sizes.append(
                                {"path": path, **tree_size(self.config.mirror / path)}
                            )
                        except (OSError, StorageError) as exc:
                            report["layout_errors"].append(
                                f"unmanaged size {path}: {exc}"
                            )
                            sizes.append({"path": path, "error": str(exc)})
                report["unmanaged_data_sizes_E"] = sizes
                report["units"] = [
                    {
                        "unit": u.path,
                        "kind": u.kind,
                        "local": u in local.units,
                        "mirror": u in mirror.units,
                    }
                    for u in sorted(inventory.values())
                ]
                return int(bool(report["layout_errors"] or usage.unknown)), report
            if command == "recover":
                if dry_run:
                    raise StorageError(
                        "recover changes transaction state; inspect scan/audit first"
                    )
                report["results"] = repaired_logs + self.recover()
                report["layout_errors"] = (
                    discover(self.config, self.config.repo).errors
                    + discover(self.config, self.config.mirror).errors
                )
                unclaimed = [
                    error
                    for error in report["layout_errors"]
                    if error.startswith("unfinished storage transaction:")
                ]
                if unclaimed:
                    report["error"] = (
                        "unclaimed storage artifacts remain; preserve them outside "
                        "managed roots as documented before retrying recover"
                    )
                    self.audit("recovery_incomplete", artifacts=unclaimed)
                return int(bool(unclaimed)), report
            transactions = self.config.state / "transactions"
            if publication.pending(self):
                raise StorageError(
                    "unfinished publication; run recover before continuing"
                )
            if json_records(transactions):
                raise StorageError(
                    "unfinished deletion transactions; run recover before continuing"
                )
            if not requested and report["layout_errors"]:
                report["error"] = (
                    "layout has errors; inspect scan before selecting units"
                )
                if not dry_run:
                    self.audit("failed", operation=command, error=report["error"])
                return 1, report
            selected: list[Unit] = []
            for path in requested:
                candidate = Path(path)
                if candidate.is_absolute() or ".." in candidate.parts:
                    raise StorageError(f"unit must be repo-relative: {path}")
                matches = [
                    u for u in inventory.values() if candidate.is_relative_to(u.path)
                ]
                # ckpt is a projection of root files, not a recursive parent
                # unit. A child directory wins; a direct root-file path selects
                # only the projection. `ckpt` explicitly means root files.
                if matches and any(u.kind != "checkpoint-files" for u in matches):
                    matches = [u for u in matches if u.kind != "checkpoint-files"]
                elif matches and len(candidate.parts) > 2:
                    matches = []
                if len(matches) != 1:
                    raise StorageError(
                        f"unknown/ambiguous unit: {path}; inspect scan and dataset boundaries"
                    )
                if matches[0] not in selected:
                    selected.append(matches[0])
            if not requested:
                selected = (
                    mirror.units if command in {"index", "hydrate"} else local.units
                )
            operation = {
                "cycle": self.cycle,
                "index": self.index,
                "mirror": self.mirror,
                "verify": self.verify,
                "hydrate": self.hydrate,
                "evict": self.evict,
            }[command]
            failed = False
            for unit in selected:
                try:
                    result = operation(unit, dry_run=dry_run)
                    result.pop("manifest", None)
                    report["results"].append({"unit": unit.path, **result})
                except BusyUnit as exc:
                    report["results"].append(
                        {"unit": unit.path, "action": "kept", "reason": str(exc)}
                    )
                except (OSError, ValueError, StorageError) as exc:
                    failed = True
                    report["results"].append(
                        {"unit": unit.path, "action": "failed", "error": str(exc)}
                    )
                    if not dry_run:
                        self.audit("failed", unit, operation=command, error=str(exc))
            return int(failed), report
