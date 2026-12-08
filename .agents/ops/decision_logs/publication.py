"""Explicit, batched publication. Never invokes a runner or capture adapter."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any, cast

from parent import metrics
from parent.publication_deadline import publication_dispatch
from worker_logs.journal import PublicationError, atomic, require
from worker_logs.ownership import require_owner
from worker_logs.publication import GitHub as WorkerGitHub
from worker_logs.publication import (
    GitHubHTTPError,
    MergeRejected,
    canonical_remote,
    pr_head,
    read_pr_at_head,
)
from worker_logs.publication import Publisher as GitTransport
from worker_logs.safety import Guard
from worker_logs.schema import digest, integer, json_bytes, sha

from . import publication_policy as policy
from . import publication_state as storage
from .journal import Journal
from .navigation import (
    PARENT_DIRECTORY,
    PARENT_INDEX_MARKER,
    ROOT,
    NavigationSnapshot,
    event_path,
    generate,
    missing_worker_navigation,
    parent_index_paths,
)
from .navigation import snapshot as navigation_snapshot
from .schema import new_id


def now() -> str:
    return datetime.now(UTC).isoformat()


class GitHub(WorkerGitHub):
    def files(self, number: int) -> list[Any]:
        """Batches can exceed 100 files; no page or duplicate may be hidden."""
        found: list[Any] = []
        names: set[str] = set()
        page = 1
        while True:
            values = self.request(
                f"repos/{self.repo}/pulls/{number}/files?per_page=100&page={page}"
            )
            require(
                isinstance(values, list) and len(values) <= 100, "github_pagination"
            )
            for value in values:
                require(
                    isinstance(value, dict)
                    and isinstance(value.get("filename"), str)
                    and value["filename"] not in names,
                    "github_pagination",
                )
                names.add(value["filename"])
                found.append(value)
            if len(values) < 100:
                return found
            page += 1


@dataclass(frozen=True)
class VerifiedPublication:
    before: dict[str, bytes]
    after: dict[str, bytes]
    changes: dict[str, str]
    parent: int
    expected: dict[str, bytes]
    parents: frozenset[int] | None


class Publisher:
    def __init__(
        self,
        root: Path,
        journal: Journal,
        github: GitHub | None = None,
        *,
        record_ids: set[str] | None = None,
    ) -> None:
        self.root, self.journal = root.resolve(), journal
        self.path = journal.path.with_name("publication.json")
        self.github = github or GitHub(journal.repo)
        self.transport = GitTransport(self.root, self.path)
        with metrics.timed("publication.decision_logs"):
            self.root = Path(self.git("rev-parse", "--show-toplevel").decode().strip())
        self.transport = GitTransport(self.root, self.path)
        self.document: dict[str, Any] = {}
        self._snapshots: dict[tuple[bytes, tuple[str, ...]], dict[str, bytes]] = {}
        self._parent_directories: dict[str, frozenset[int]] = {}
        self._names: dict[bytes, frozenset[str]] = {}
        self._missing: dict[bytes, frozenset[int]] = {}
        self._blobs: dict[bytes, bytes] = {}
        self._planned: NavigationSnapshot | None = None
        self._verified: VerifiedPublication | None = None
        self.record_ids = record_ids
        self.owner_check: Callable[[], bool] | None = None
        self.actor: dict[str, Any] | None = None
        self.publication_actor: dict[str, Any] | None = None

    def git(self, *args: str, cwd: Path | None = None) -> bytes:
        return cast(bytes, self.transport.git(*args, cwd=cwd))

    def main(self) -> str:
        require_owner(self.owner_check)
        return cast(str, self.transport.main())

    def log_tree(self, ref: str) -> bytes:
        require(digest(ref, 40), "unsafe_reference")
        return self.git("ls-tree", "-z", ref, "--", ROOT)

    def compatible_base(
        self,
        base: str,
        main: str,
        *,
        parent: int | None = None,
        include_missing: bool = False,
    ) -> bool:
        if base == main:
            return True
        require(
            self.git("merge-base", base, main).decode().strip() == base,
            "base_not_ancestor",
        )
        if parent is None:
            return self.log_tree(base) == self.log_tree(main)
        directories = self.parent_directories(base)
        if directories != self.parent_directories(main):
            return False
        selected = self.navigation_parents(base, parent, include_missing)
        if selected != self.navigation_parents(main, parent, include_missing):
            return False
        paths = self.navigation_paths(selected, directories | {parent})
        return self.git("ls-tree", "-z", base, "--", *paths) == self.git(
            "ls-tree", "-z", main, "--", *paths
        )

    def snapshot(
        self, ref: str, *, paths: tuple[str, ...] = (ROOT,)
    ) -> dict[str, bytes]:
        tree = self.log_tree(ref), paths
        if tree in self._snapshots:
            return dict(self._snapshots[tree])
        entries = {}
        raw = self.git("ls-tree", "-r", "-z", ref, "--", *paths)
        for entry in raw.rstrip(b"\0").split(b"\0") if raw else []:
            metadata, name = entry.split(b"\t", 1)
            mode, kind, oid = metadata.split()
            require(mode == b"100644" and kind == b"blob", "unsafe_file_type")
            entries[name.decode("utf-8")] = oid
        # Most blobs are shared by the base, candidate and confirmed main.
        # The object ID lets later snapshots read just the new Git objects.
        oids = list(
            dict.fromkeys(oid for oid in entries.values() if oid not in self._blobs)
        )
        if oids:
            objects = {}
            data = BytesIO(
                self.transport.git(
                    "cat-file", "--batch", "--buffer", stdin=b"\n".join(oids) + b"\n"
                )
            )
            for oid in oids:
                header = data.readline().split()
                require(
                    len(header) == 3
                    and header[:2] == [oid, b"blob"]
                    and header[2].isdigit(),
                    "git_failed",
                )
                size = int(header[2])
                content = data.read(size)
                require(len(content) == size and data.read(1) == b"\n", "git_failed")
                objects[oid] = content
            require(not data.read(1), "git_failed")
            self._blobs.update(objects)
        files = {name: self._blobs[oid] for name, oid in entries.items()}
        self._snapshots[tree] = files
        return dict(files)

    def parent_directories(self, ref: str) -> frozenset[int]:
        require(digest(ref, 40), "unsafe_reference")
        if ref not in self._parent_directories:
            parents = set()
            raw = self.git("ls-tree", "-z", ref, "--", f"{ROOT}/")
            for entry in raw.rstrip(b"\0").split(b"\0") if raw else []:
                metadata, name = entry.split(b"\t", 1)
                if match := PARENT_DIRECTORY.fullmatch(name.decode("utf-8")):
                    require(
                        metadata.split()[:2] == [b"040000", b"tree"], "unsafe_file_type"
                    )
                    parents.add(int(match[1]))
            self._parent_directories[ref] = frozenset(parents)
        return self._parent_directories[ref]

    def publication_inputs(
        self,
        ref: str,
        parent: int,
        *,
        scoped: bool,
        selected: frozenset[int] | None = None,
    ) -> tuple[dict[str, bytes], frozenset[int] | None]:
        if not scoped:
            return self.snapshot(ref), None
        parents = self.parent_directories(ref)
        paths = self.navigation_paths(
            selected or frozenset({parent}), parents | {parent}
        )
        return self.snapshot(ref, paths=paths), parents

    def log_names(self, ref: str) -> frozenset[str]:
        tree = self.log_tree(ref)
        if tree not in self._names:
            raw = self.git("ls-tree", "-r", "-z", "--name-only", ref, "--", ROOT)
            self._names[tree] = frozenset(raw.decode().rstrip("\0").split("\0"))
        return self._names[tree]

    def missing_navigation(self, ref: str) -> frozenset[int]:
        tree = self.log_tree(ref)
        if tree not in self._missing:
            self._missing[tree] = missing_worker_navigation(self.log_names(ref))
        return self._missing[tree]

    def navigation_parents(
        self, ref: str, parent: int, include_missing: bool
    ) -> frozenset[int]:
        return (
            self.missing_navigation(ref) | {parent}
            if include_missing
            else frozenset({parent})
        )

    @staticmethod
    def navigation_paths(
        selected: frozenset[int], directories: frozenset[int]
    ) -> tuple[str, ...]:
        return (
            *(f"{ROOT}/parent-{number}" for number in sorted(selected)),
            *parent_index_paths(directories),
        )

    def save(self) -> None:
        require_owner(self.owner_check)
        atomic(self.path, self.document)

    def batch_actor(self, batch: dict[str, Any]) -> dict[str, Any] | None:
        """Use the frozen batch actor, including legacy partial confirmations."""
        ids = {p["record"]["id"] for p in batch["payloads"]}
        entries = self.journal.read()["entries"]
        actors = {
            json_bytes(e["publication_actor"]): e["publication_actor"]
            for e in entries
            if e["event"] == "publication"
            and e["record_id"] in ids
            and "publication_actor" in e
            and ("publication_actor" not in batch or e["status"] == "published")
        }
        if "publication_actor" in batch:
            actor = batch["publication_actor"]
            require(
                all(a == actor for a in actors.values()), "publication_identity_changed"
            )
        else:
            # Earlier batches did not persist their actor separately. Existing
            # publication facts are authoritative; never allocate a new request
            # from the remaining subset of that batch's records.
            if not actors:
                actors = {
                    json_bytes(
                        {
                            "parent": e["private"]["publication_actor"]["parent"],
                            "request_id": e["record"]["id"],
                        }
                    ): {
                        "parent": e["private"]["publication_actor"]["parent"],
                        "request_id": e["record"]["id"],
                    }
                    for e in entries
                    if e["event"] == "capture"
                    and e["record"]["id"] in ids
                    and "publication_actor" in e["private"]
                }
            require(len(actors) <= 1, "publication_identity_changed")
            actor = next(iter(actors.values()), None)
        if actor is not None:
            request = next(
                (
                    e
                    for e in entries
                    if e["event"] == "capture"
                    and e["record"]["id"] == actor["request_id"]
                ),
                None,
            )
            require(
                request is not None
                and request["record"]["kind"] == "action"
                and request["record"]["data"]["operation"] == "publish"
                and request["private"].get("publication_actor", {}).get("parent")
                == actor["parent"],
                "publication_identity_changed",
            )
        return cast(dict[str, Any] | None, actor)

    def request_actor(self, attribution: dict[str, Any]) -> dict[str, Any]:
        request = next(
            e
            for e in self.journal.read()["entries"]
            if e["event"] == "capture"
            and e["record"]["id"] == attribution["request_id"]
        )
        return cast(dict[str, Any], request["private"]["publication_actor"])

    def expected(self, batch: dict[str, Any]) -> dict[str, bytes]:
        return {event_path(p["record"]): json_bytes(p) for p in batch["payloads"]}

    def plan(
        self,
        batch: dict[str, Any],
        base: str,
        *,
        scoped: bool = False,
        include_missing: bool = False,
    ) -> dict[str, bytes]:
        parent = batch["parent"]
        selected = self.navigation_parents(base, parent, include_missing)
        before, parents = self.publication_inputs(
            base, parent, scoped=scoped, selected=selected
        )
        expected = self.expected(batch)
        for name, raw in expected.items():
            require(name not in before or before[name] == raw, "record_already_exists")
        if parents is not None:
            parents = parents | {parent}
        self._planned = navigation_snapshot({**before, **expected}, parents)
        return {
            n: raw for n, raw in self._planned.files.items() if before.get(n) != raw
        }

    def verify(
        self, batch: dict[str, Any], revision: dict[str, Any], head: str | None = None
    ) -> dict[str, str]:
        head = head or revision["head"]
        diff = self.commit_diff(revision, head)
        parent = batch["parent"]
        mode = revision.get("navigation")
        scoped = mode in {"parent", "parents"}
        selected = self.navigation_parents(revision["base"], parent, mode == "parents")
        before, _ = self.publication_inputs(
            revision["base"], parent, scoped=scoped, selected=selected
        )
        after, parents = self.publication_inputs(
            head, parent, scoped=scoped, selected=selected
        )
        candidate = VerifiedPublication(
            before,
            after,
            dict(diff),
            parent,
            self.expected(batch),
            parents,
        )
        # Git structure is checked on each call. Reuse the expensive canonical
        # README check only for identical input and output bytes and policy inputs.
        if candidate != self._verified:
            if scoped:
                # Check IDs against the full path inventory without loading
                # historical envelopes or views from other parents.
                new_paths = candidate.expected.keys()
                new_ids = {name.rpartition("/")[2] for name in new_paths}
                require(
                    all(
                        name in new_paths or name.rpartition("/")[2] not in new_ids
                        for name in self.log_names(head)
                    ),
                    "record_already_exists",
                )
            policy.verify(
                candidate.before,
                candidate.after,
                candidate.changes,
                parent=candidate.parent,
                expected=candidate.expected,
                planned=self._planned,
                parents=candidate.parents,
            )
            self._verified = candidate
        return diff

    def commit_diff(
        self, revision: dict[str, Any], head: str | None = None
    ) -> dict[str, str]:
        head = head or revision["head"]
        require(digest(head, 40), "journal_invalid")
        require(
            self.git("rev-list", "--parents", "-n", "1", head).decode().split()
            == [head, revision["base"]],
            "unexpected_commit_parent",
        )
        return dict(
            policy.changes(
                self.git(
                    "diff",
                    "--raw",
                    "--abbrev=40",
                    "--no-renames",
                    "-z",
                    revision["base"],
                    head,
                )
            )
        )

    def worktree(self, batch: dict[str, Any], revision: int | None = None) -> Path:
        common = Path(
            self.git("rev-parse", "--path-format=absolute", "--git-common-dir")
            .decode()
            .strip()
        ).resolve()
        require(common.name == ".git", "invalid_repository_layout")
        directory = common.parent / ".claude/worktrees"
        require(directory.resolve() == directory, "worktree_symlink")
        index = revision if revision is not None else len(batch["revisions"])
        return directory / f"decision-log-{batch['key']}-{index:04d}"

    @staticmethod
    def revision_ref(batch: dict[str, Any], revision: int) -> str:
        return f"refs/tennis-lab/decision-logs/{batch['key']}/{revision:04d}"

    def local_revision(self, ref: str) -> str | None:
        rows = self.git("for-each-ref", "--format=%(refname) %(objectname)", ref)
        for line in rows.decode().splitlines():
            name, oid = line.split()
            if name == ref:
                return oid
        return None

    def cleanup(self, batch: dict[str, Any]) -> int:
        retained = 0
        for index, revision in enumerate(batch["revisions"], 1):
            if (
                revision.get("navigation") in {"parent", "parents"}
                and revision["head"] is not None
            ):
                ref = self.revision_ref(batch, index)
                if self.local_revision(ref) == revision["head"]:
                    require_owner(self.owner_check)
                    self.git("update-ref", "-d", ref, revision["head"])
            tree = self.worktree(batch, index)
            if not tree.exists() and not tree.is_symlink():
                continue
            if (
                tree.is_symlink()
                or revision["head"] is None
                or self.git(
                    "rev-parse", "--path-format=absolute", "--git-common-dir", cwd=tree
                )
                != self.git("rev-parse", "--path-format=absolute", "--git-common-dir")
                or self.git("rev-parse", "HEAD", cwd=tree).decode().strip()
                != revision["head"]
                or self.git(
                    "status",
                    "--porcelain",
                    "--untracked-files=all",
                    "--ignored",
                    cwd=tree,
                ).strip()
            ):
                retained += 1
                continue
            require_owner(self.owner_check)
            self.git("worktree", "remove", str(tree))
        return retained

    def prepared_worktree(
        self, tree: Path, files: dict[str, bytes], base: str, before: dict[str, bytes]
    ) -> None:
        """Resume only exact plan bytes or untouched base files; preserve tampering."""
        try:
            staged = policy.changes(
                self.git(
                    "diff",
                    "--cached",
                    "--raw",
                    "--abbrev=40",
                    "--no-renames",
                    "-z",
                    base,
                    cwd=tree,
                )
            )
            working = policy.changes(
                self.git(
                    "diff", "--raw", "--abbrev=40", "--no-renames", "-z", base, cwd=tree
                )
            )
        except PublicationError:
            raise PublicationError("worktree_dirty") from None
        # Ignore rules control publication paths too. They must not hide a
        # recovery file outside the frozen plan from validation or cleanup.
        others = self.git("ls-files", "--others", "-z", cwd=tree).rstrip(b"\0")
        untracked = {n.decode() for n in others.split(b"\0")} if others else set()
        require(
            set(staged) | set(working) | untracked <= files.keys(), "worktree_dirty"
        )
        for name, raw in files.items():
            target = tree / name
            require(
                not any(p.is_symlink() for p in (target, *target.parents)),
                "worktree_dirty",
            )
            actual = target.read_bytes() if target.is_file() else None
            require(
                actual == raw or name not in staged and actual == before.get(name),
                "worktree_dirty",
            )
            if target.exists():
                require(
                    target.is_file() and not target.stat().st_mode & 0o111,
                    "worktree_dirty",
                )
            if name in staged:
                require(self.git("show", ":" + name, cwd=tree) == raw, "worktree_dirty")

    def commit(self, batch: dict[str, Any], revision: dict[str, Any]) -> None:
        require_owner(self.owner_check)
        mode = revision.get("navigation")
        scoped = mode in {"parent", "parents"}
        files = self.plan(
            batch, revision["base"], scoped=scoped, include_missing=mode == "parents"
        )
        require(bool(files), "unsafe_diff")
        require_owner(self.owner_check)
        tree = self.worktree(batch)
        require(not tree.is_symlink(), "worktree_symlink")
        if scoped and not tree.exists():
            head = self.commit_from_index(batch, revision, files)
        else:
            head = self.commit_from_worktree(batch, revision, files, tree)
            self.verify(batch, revision, head)
        require_owner(self.owner_check)
        revision["head"] = head
        batch.update(stage="committed", state="pending", error=None)
        self.save()

    def commit_from_index(
        self, batch: dict[str, Any], revision: dict[str, Any], files: dict[str, bytes]
    ) -> str:
        ref = self.revision_ref(batch, len(batch["revisions"]))
        head = self.local_revision(ref)
        if head is not None:
            self.verify(batch, revision, head)
            return head
        head = self.transport.index_commit(
            revision["base"],
            files,
            f"Publish parent {batch['parent']} decision records",
        )
        self.verify(batch, revision, head)
        require_owner(self.owner_check)
        self.git("update-ref", ref, head, "0" * 40)
        return head

    def commit_from_worktree(
        self,
        batch: dict[str, Any],
        revision: dict[str, Any],
        files: dict[str, bytes],
        tree: Path,
    ) -> str:
        mode = revision.get("navigation")
        scoped = mode in {"parent", "parents"}
        if not tree.exists():
            require_owner(self.owner_check)
            tree.parent.mkdir(parents=True, exist_ok=True)
            require_owner(self.owner_check)
            self.git("worktree", "add", "--detach", str(tree), revision["base"])
        require(
            self.git(
                "rev-parse", "--path-format=absolute", "--git-common-dir", cwd=tree
            )
            == self.git("rev-parse", "--path-format=absolute", "--git-common-dir"),
            "worktree_changed",
        )
        head = self.git("rev-parse", "HEAD", cwd=tree).decode().strip()
        dirty = self.git(
            "status", "--porcelain", "--untracked-files=all", "--ignored", cwd=tree
        ).strip()
        if head == revision["base"]:
            before, _ = self.publication_inputs(
                revision["base"],
                batch["parent"],
                scoped=scoped,
                selected=self.navigation_parents(
                    revision["base"], batch["parent"], mode == "parents"
                ),
            )
            self.prepared_worktree(tree, files, revision["base"], before)
        else:
            require(not dirty, "worktree_dirty")
        if head == revision["base"]:
            # Only exact plan bytes are written to the locked, detached
            # worktree. A successor can continue these writes after handoff.
            # Recheck the owner before staging, committing and saving.
            require_owner(self.owner_check)
            for name, raw in files.items():
                target = tree / name
                require(
                    not any(
                        p.is_symlink()
                        for p in (target, *target.parents)
                        if p != tree.parent
                    ),
                    "worktree_symlink",
                )
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw)
            # Only the fully validated public file set is force-added; old main's
            # ignore rules may predate this new publication format.
            require_owner(self.owner_check)
            self.git("add", "--force", "--", *sorted(files), cwd=tree)
            require_owner(self.owner_check)
            self.git(
                "commit",
                "-m",
                f"Publish parent {batch['parent']} decision records",
                cwd=tree,
            )
            head = self.git("rev-parse", "HEAD", cwd=tree).decode().strip()
        return head

    def remote(self, batch: dict[str, Any]) -> str | None:
        raw = (
            self.git("ls-remote", "--heads", "origin", f"refs/heads/{batch['branch']}")
            .decode()
            .split()
        )
        require(
            not raw or len(raw) == 2 and raw[1] == f"refs/heads/{batch['branch']}",
            "remote_head_changed",
        )
        return raw[0] if raw else None

    def push(self, batch: dict[str, Any]) -> None:
        head = batch["revisions"][-1]["head"]
        remote = self.remote(batch)
        known = {r["head"] for r in batch["revisions"] if r["head"]}
        require(remote is None or remote in known, "remote_head_changed")
        if remote != head:
            require_owner(self.owner_check)
            # A clean verified replacement is generated from new main; the lease
            # prevents overwriting any unrelated remote update.
            self.git(
                "push",
                f"--force-with-lease=refs/heads/{batch['branch']}:{remote or ''}",
                "origin",
                f"{head}:refs/heads/{batch['branch']}",
            )
        batch.update(stage="pushed", state="pending", error=None)
        self.save()

    def observed_pr(
        self, batch: dict[str, Any], *, any_revision: bool = False
    ) -> dict[str, Any]:
        revisions = batch["revisions"] if any_revision else batch["revisions"][-1:]
        heads = {r["head"] for r in revisions if r["head"] is not None}
        number = batch["pr_number"]
        pr = read_pr_at_head(self.github.get, number, heads)
        require(pr.get("number") == number, "pr_identity_changed")
        return pr

    def pull_request(
        self, batch: dict[str, Any], diff: dict[str, str]
    ) -> dict[str, Any]:
        if batch["pr_number"] is None:
            found = self.github.find(batch["branch"])
            require(len(found) <= 1, "multiple_log_prs")
            if found:
                pr = found[0]
            else:
                require(not batch["pr_create_attempted"], "pr_creation_uncertain")
                require_owner(self.owner_check)
                with publication_dispatch():
                    batch.update(pr_create_attempted=True, stage="pr_create")
                    self.save()
                    require_owner(self.owner_check)
                    pr = self.github.create(
                        batch["branch"],
                        f"親判断記録: #{batch['parent']}",
                        policy.body(batch),
                    )
            require(integer(pr.get("number")), "github_invalid_response")
            batch["pr_number"] = pr["number"]
            self.save()
        pr = self.observed_pr(batch)
        policy.identity(pr, batch, batch["revisions"][-1]["head"], len(diff))
        return dict(pr)

    def reconcile_pr(self, batch: dict[str, Any]) -> dict[str, Any]:
        pr = self.observed_pr(batch, any_revision=True)
        known = next(r for r in batch["revisions"] if r["head"] == pr_head(pr))
        policy.identity(pr, batch, known["head"])
        if pr.get("merged") is True:
            # Confirmation still requires the latest revision. Never rewrite a
            # closed PR or forget a revision that was not applied to it.
            return dict(pr)
        require(pr.get("state") == "open", "closed_unmerged")
        latest = batch["revisions"][-1]
        if known is not latest:
            require(not batch["merge_attempted"], "merge_response_uncertain")
            self.verify(batch, known)
            # Recover before planning another main revision: a commit may exist
            # locally even though its journal HEAD and remote push were lost.
            if latest["head"] is None:
                self.commit(batch, latest)
            diff = self.verify(batch, latest)
            self.push(batch)
            return self.pull_request(batch, diff)
        return dict(pr)

    def note(
        self,
        batch: dict[str, Any],
        status: str,
        *,
        error: str | None = None,
        commit: str | None = None,
    ) -> None:
        current = {r["id"]: r for r in self.journal.status()}
        facts = {}
        for payload in batch["payloads"]:
            record = payload["record"]
            state = current[record["id"]]
            if state["publication_status"] == "published" or (
                state["publication_status"] == status
                and state["error"] == error
                and state.get("publication_actor") == self.publication_actor
            ):
                continue
            evidence = (
                []
                if commit is None
                else [
                    {
                        "kind": "public",
                        "url": f"https://github.com/{batch['repo']}/blob/{commit}/{event_path(record)}",
                        "revision": commit,
                        "content_sha256": sha(json_bytes(payload)),
                    }
                ]
            )
            facts[record["id"]] = ("publication:" + new_id(), evidence)
        self.journal.publication_many(
            facts,
            status=status,
            at=now(),
            error=error,
            publication_actor=self.publication_actor,
            owner_check=self.owner_check,
        )

    def confirm(self, batch: dict[str, Any], pr: dict[str, Any]) -> dict[str, Any]:
        self.publication_actor = self.batch_actor(batch)
        revision = batch["revisions"][-1]
        status = {r["id"]: r for r in self.journal.status()}
        # A completed publication already passed the full policy before its
        # merge fact and every per-record publication fact were persisted.
        # Its old README bytes may belong to an earlier renderer. Reconcile
        # that historical fact without pretending it is a new exception: the
        # exact PR/HEAD/merge, Git structure, ancestry and current envelopes are
        # still checked below. Every new or unconfirmed revision uses verify().
        # A repair resets merge_commit to None and gets the full current check.
        confirmed = (
            batch["stage"] in {"merged", "readme_refresh_required"}
            and batch["merge_commit"] is not None
            and batch["merge_commit"] == pr.get("merge_commit_sha")
            and all(
                status[p["record"]["id"]]["publication_status"] == "published"
                for p in batch["payloads"]
            )
        )
        diff = self.commit_diff(revision) if confirmed else self.verify(batch, revision)
        policy.identity(pr, batch, revision["head"], len(diff))
        require(
            pr.get("merged") is True
            and pr.get("state") == "closed"
            and digest(pr.get("merge_commit_sha"), 40),
            "merge_unconfirmed",
        )
        main = self.main()
        commit = pr["merge_commit_sha"]
        self.git("merge-base", "--is-ancestor", revision["head"], main)
        self.git("merge-base", "--is-ancestor", commit, main)
        mode = revision.get("navigation")
        scoped = mode in {"parent", "parents"}
        root_readme = f"{ROOT}/README.md"
        if not scoped:
            index = self.snapshot(main, paths=(root_readme,)).get(root_readme, b"")
            scoped = index.startswith(PARENT_INDEX_MARKER)
        selected = self.navigation_parents(
            revision["base"], batch["parent"], mode == "parents"
        )
        if mode == "parents":
            selected |= self.missing_navigation(main)
        saved, parents = self.publication_inputs(
            main, batch["parent"], scoped=scoped, selected=selected
        )
        require(
            all(saved.get(n) == raw for n, raw in self.expected(batch).items()),
            "main_content_changed",
        )
        # The current main may include worker files that arrived after the
        # decision batch merged. Their derived navigation must be current too;
        # the old merge tree being canonical is not proof about today's view.
        canonical = (
            self._verified is not None
            and saved == self._verified.after
            and parents == self._verified.parents
        ) or all(
            saved.get(n) == raw
            for n, raw in (
                generate(saved)
                if parents is None
                else navigation_snapshot(saved, parents).readmes
            ).items()
        )
        if not canonical:
            batch.update(
                state="blocked",
                stage="readme_refresh_required",
                error="prepared_content_changed",
                merge_commit=commit,
                merge_attempted=True,
            )
            self.save()
            self.note(batch, "blocked", error="prepared_content_changed")
            return self.view(batch)
        batch.update(
            state="merged",
            stage="merged",
            error=None,
            merge_commit=commit,
            merge_attempted=True,
        )
        self.save()
        self.note(batch, "published", commit=commit)
        return self.view(batch, retained_worktrees=self.cleanup(batch))

    def view(self, batch: dict[str, Any] | None = None, **extra: Any) -> dict[str, Any]:
        status = self.journal.status()
        result = {
            "state": batch["state"] if batch else "idle",
            "stage": batch["stage"] if batch else "idle",
            "saved_to_main": (
                bool(status) or bool(batch and batch.get("navigation_only"))
            )
            and (batch is None or batch["state"] == "merged")
            and not extra.get("error")
            and all(r["publication_status"] == "published" for r in status),
            "unpublished": sum(r["publication_status"] != "published" for r in status),
            "blocked": sum(r["publication_status"] == "blocked" for r in status),
            "error": batch["error"] if batch else None,
            **(
                {"merge_http_status": batch["merge_http_status"]}
                if batch and "merge_http_status" in batch
                else {}
            ),
            "pr": f"https://github.com/{batch['repo']}/pull/{batch['pr_number']}"
            if batch and batch["pr_number"]
            else None,
            "head": batch["revisions"][-1]["head"]
            if batch and batch["revisions"]
            else None,
            **extra,
            **(
                {"publication_actor": self.publication_actor}
                if self.publication_actor
                else {}
            ),
        }
        Guard().check(result)
        return result

    def owner_mismatch(self) -> dict[str, Any]:
        """Report durable progress, excluding any mutation refused by save()."""
        self.document = storage.read(self.path, self.journal.repo, self.journal.parent)
        active = next(
            (b for b in self.document["batches"] if b["state"] != "merged"), None
        )
        return self.view(active, error="log_owner_mismatch", saved_to_main=False)

    def _publish(self, *, retry: bool) -> dict[str, Any]:
        active = next(
            (b for b in self.document["batches"] if b["state"] != "merged"), None
        )
        if (
            active
            and active["state"] == "blocked"
            and not retry
            and not storage.automatic_merge_retry(active)
        ):
            return self.view(active)
        repository = self.github.repository()
        require(
            self.github.repo.casefold() == self.journal.repo.casefold(),
            "repository_changed",
        )
        origin = canonical_remote(
            self.git("remote", "get-url", "origin").decode().strip()
        )
        require(
            origin
            in {
                canonical_remote(u)
                for u in (repository.get("clone_url"), repository.get("ssh_url"))
                if isinstance(u, str)
            },
            "repository_changed",
        )
        main = self.main()
        require_owner(self.owner_check)
        status = {r["id"]: r for r in self.journal.status()}
        # Process death can fall between recording the observed merge and
        # appending all per-record publication facts. Reconcile that batch first.
        for batch in self.document["batches"]:
            if batch["state"] == "merged" and any(
                status[p["record"]["id"]]["publication_status"] != "published"
                for p in batch["payloads"]
            ):
                reconciled = self.confirm(batch, self.observed_pr(batch))
                if reconciled["state"] != "merged":
                    return reconciled
        self.publication_actor = self.batch_actor(active) if active else None
        if active and active["pr_number"] is not None:
            # A lost response can leave a merged PR in a pending batch. Check
            # that fixed publication before recording any fresh request too.
            observed = self.observed_pr(active, any_revision=True)
            if observed.get("merged") is True:
                reconciled = self.confirm(active, self.reconcile_pr(active))
                if (
                    reconciled["state"] == "merged"
                    or active["stage"] != "readme_refresh_required"
                ):
                    return reconciled
        # Reconcile completed work before deriving a new request from pending
        # records. Its actor may already be published while dependents are not.
        candidates = {"unprepared", "blocked"} if retry else {"unprepared"}
        self.journal.prepare_many(
            {
                state["id"]: "publication-prepare:" + new_id()
                for state in self.journal.status()
                if state["publication_status"] in candidates
                and (self.record_ids is None or state["id"] in self.record_ids)
            },
            at=now(),
            retry=retry,
            owner_check=self.owner_check,
        )
        if self.actor is not None and (
            self.publication_actor is None
            or self.request_actor(self.publication_actor) != self.actor
        ):
            self.publication_actor = self.journal.publication_request(
                self.actor,
                at=now(),
                boundary=active["key"] if active else None,
                owner_check=self.owner_check,
            )
        if self.publication_actor is not None:
            request_id = self.publication_actor["request_id"]
            if self.record_ids is not None:
                self.record_ids.add(request_id)
            if (
                next(s for s in self.journal.status() if s["id"] == request_id)[
                    "publication_status"
                ]
                == "unprepared"
            ):
                self.journal.prepare(
                    request_id,
                    key="publication-prepare:" + new_id(),
                    at=now(),
                    owner_check=self.owner_check,
                )
        payloads = self.journal.public_payloads()
        if active is not None and self.publication_actor is not None:
            published = {
                r["id"]
                for r in self.journal.status()
                if r["publication_status"] == "published"
            }
            if any(p["record"]["id"] in published for p in active["payloads"]):
                # A README repair preserves the original record publication.
                # A successor's own request waits for the following batch.
                self.publication_actor = self.batch_actor(active)
            elif active.get("publication_actor") != self.publication_actor:
                active["publication_actor"] = dict(self.publication_actor)
                self.save()
        status = {r["id"]: r for r in self.journal.status()}
        if active is None:
            pending = [
                p
                for p in payloads
                if status[p["record"]["id"]]["publication_status"] != "published"
                and (self.record_ids is None or p["record"]["id"] in self.record_ids)
            ]
            if not pending:
                last = (
                    self.document["batches"][-1] if self.document["batches"] else None
                )
                stale = self.journal.parent in self.missing_navigation(main)
                if not stale or last and not retry:
                    if last:
                        return self.confirm(last, self.observed_pr(last))
                    return self.view()
            key = new_id()
            require_owner(self.owner_check)
            active = {
                "repo": self.journal.repo,
                "parent": self.journal.parent,
                "key": key,
                "branch": storage.branch(self.journal.parent, key),
                "payloads": pending,
                "revisions": [],
                "pr_number": None,
                "pr_create_attempted": False,
                "merge_attempted": False,
                "state": "pending",
                "stage": "prepared",
                "error": None,
                "diagnostic": None,
                "merge_commit": None,
                "superseded_prs": [],
                "publication_actor": self.publication_actor,
            }
            if not pending:
                active["navigation_only"] = True
            self.document["batches"].append(active)
            self.save()
        current = {p["record"]["id"]: p for p in payloads}
        require(
            all(current.get(p["record"]["id"]) == p for p in active["payloads"]),
            "prepared_content_changed",
        )
        if active["stage"] == "readme_refresh_required":
            # The merge succeeded but a last-boundary main update changed the
            # deterministic view. Preserve that PR and fixed envelopes; only an
            # explicit retry can create a README repair under a distinct branch.
            pr = self.observed_pr(active)
            observed = self.confirm(active, pr)
            if observed["state"] == "merged":
                return observed
            active["superseded_prs"].append(
                {
                    "number": active["pr_number"],
                    "branch": active["branch"],
                    "head": active["revisions"][-1]["head"],
                    "merge_commit": active["merge_commit"],
                }
            )
            active.update(
                branch=storage.branch(
                    active["parent"], active["key"], len(active["superseded_prs"])
                ),
                pr_number=None,
                pr_create_attempted=False,
                merge_attempted=False,
                state="pending",
                stage="refreshing_readmes",
                error=None,
                merge_commit=None,
            )
            self.save()
        require_owner(self.owner_check)
        self.note(active, "pending")
        for _ in range(3):
            if active["pr_number"] is not None:
                pr = self.reconcile_pr(active)
                if pr.get("merged") is True:
                    return self.confirm(active, pr)
                require(pr.get("state") == "open", "closed_unmerged")
            require(not active["merge_attempted"], "merge_response_uncertain")
            revisions = active["revisions"]
            last = revisions[-1] if revisions else None
            mode = last.get("navigation") if last else None
            scope = active["parent"] if mode in {"parent", "parents"} else None
            reuse_base = bool(last) and self.compatible_base(
                last["base"],
                main,
                parent=scope,
                include_missing=mode == "parents",
            )
            if not reuse_base or active["stage"] == "refreshing_readmes":
                revisions.append({"base": main, "head": None, "navigation": "parents"})
                active.update(state="pending", error=None, stage="regenerating")
                self.save()
            revision = revisions[-1]
            if revision["head"] is None:
                if "navigation" not in revision:
                    tree = self.worktree(active)
                    if not tree.exists() and not tree.is_symlink():
                        revision["navigation"] = "parents"
                        self.save()
                self.commit(active, revision)
            mode = revision.get("navigation")
            scope = active["parent"] if mode in {"parent", "parents"} else None
            diff = self.verify(active, revision)
            self.push(active)
            pr = self.pull_request(active, diff)
            if pr.get("merged") is True:
                return self.confirm(active, pr)
            require(pr.get("state") == "open", "closed_unmerged")
            latest = self.main()
            if latest != main and not self.compatible_base(
                revision["base"],
                latest,
                parent=scope,
                include_missing=mode == "parents",
            ):
                main = latest
                continue
            main = latest
            require(pr.get("mergeable") is not False, "merge_conflict")
            self.verify(active, revision)
            policy.pr_changes(self.github.files(active["pr_number"]), diff)
            fresh = self.observed_pr(active)
            policy.identity(fresh, active, revision["head"], len(diff))
            if fresh.get("merged") is True:
                return self.confirm(active, fresh)
            require(fresh.get("state") == "open", "closed_unmerged")
            latest = self.main()
            if latest != main and not self.compatible_base(
                revision["base"],
                latest,
                parent=scope,
                include_missing=mode == "parents",
            ):
                main = latest
                continue
            require(fresh.get("mergeable") is not False, "merge_conflict")
            require_owner(self.owner_check)
            with publication_dispatch():
                active.update(merge_attempted=True, stage="merge_attempted", error=None)
                active.pop("merge_http_status", None)
                self.save()
                require_owner(self.owner_check)
                self.github.merge(active["pr_number"], revision["head"])
            active["merge_http_status"] = 200
            return self.confirm(active, self.observed_pr(active))
        active.update(stage="main_advanced", state="pending", error=None)
        self.save()
        return self.view(active)

    def publish(
        self,
        *,
        dry_run: bool = False,
        retry: bool = False,
        owner_check: Callable[[], bool] | None = None,
        actor: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.owner_check, self.actor = owner_check, actor
        self.publication_actor = None
        self._planned = None
        self._verified = None
        with metrics.timed("publication.decision_logs"):
            return self._publish_or_preview(dry_run=dry_run, retry=retry)

    def _publish_or_preview(self, *, dry_run: bool, retry: bool) -> dict[str, Any]:
        owner_check = self.owner_check
        require_owner(owner_check)
        # The read precedes lock creation to reject a symlinked private hierarchy.
        document = storage.read(self.path, self.journal.repo, self.journal.parent)
        if dry_run:
            preview = self.journal.preview_publication(retry=retry)
            payloads = preview["payloads"]
            base = self.git("rev-parse", "origin/main").decode().strip()
            files, parents = self.publication_inputs(
                base,
                self.journal.parent,
                scoped=True,
                selected=self.navigation_parents(base, self.journal.parent, True),
            )
            expected = {event_path(p["record"]): json_bytes(p) for p in payloads}
            require(
                all(n not in files or files[n] == raw for n, raw in expected.items()),
                "record_already_exists",
            )
            files.update(expected)
            batch = next(
                (b for b in document["batches"] if b["state"] != "merged"), None
            )
            assert parents is not None
            if expected:
                parents = parents | {self.journal.parent}
            generated = navigation_snapshot(files, parents).readmes
            # generate() checks escaped Markdown after removing its fixed HTML
            # scaffolding. Do not feed those closing tags to the path guard.
            return {
                **self.view(
                    batch,
                    dry_run=True,
                    generated_readmes=len(generated),
                    prepared_records=preview["prepared_records"],
                    preview_records=len(payloads),
                    preview_blocked=preview["blocked"],
                    blocked=len(preview["blocked"]),
                ),
                "preview_readmes": {
                    name: raw.decode("utf-8") for name, raw in generated.items()
                },
            }
        with storage.publication_lock(self.path):
            # Reload under the lock before any fallible preparation. An old
            # Publisher instance must never persist its cached batch history
            # over another publisher's completed work in an error handler.
            self.document = storage.read(
                self.path, self.journal.repo, self.journal.parent
            )
            try:
                require_owner(owner_check)
                return self._publish(retry=retry)
            except (
                ValueError,
                OSError,
                KeyError,
                TypeError,
                AttributeError,
                UnicodeError,
                subprocess.SubprocessError,
            ) as exc:
                code = (
                    str(exc)
                    if isinstance(exc, PublicationError)
                    else "git_failed"
                    if isinstance(exc, subprocess.SubprocessError)
                    else "publication_failed"
                )
                active = next(
                    (
                        b
                        for b in self.document.get("batches", [])
                        if b["state"] != "merged"
                    ),
                    None,
                )
                if code == "log_owner_mismatch":
                    # Ownership loss is not corrupt input. Preserve the last
                    # durable batch/journal for the next authorized publisher.
                    return self.owner_mismatch()
                try:
                    require_owner(owner_check)
                except PublicationError:
                    return self.owner_mismatch()
                if active:
                    if active.get("merge_attempted") and isinstance(
                        exc, subprocess.SubprocessError
                    ):
                        code = "merge_response_uncertain"
                    if isinstance(exc, GitHubHTTPError):
                        active["merge_http_status"] = exc.status
                    if isinstance(exc, MergeRejected):
                        active.update(
                            merge_attempted=False,
                            stage="merge_rejected",
                            merge_http_status=exc.status,
                        )
                    elif active.get("merge_attempted") and code in {
                        "github_failed",
                        "github_invalid_response",
                    }:
                        code = "merge_response_uncertain"
                    transient = not isinstance(exc, MergeRejected) and code in {
                        "github_failed",
                        "git_failed",
                        "github_invalid_response",
                        "pr_creation_uncertain",
                        "merge_response_uncertain",
                        "merge_unconfirmed",
                    }
                    active.update(
                        state="pending" if transient else "blocked",
                        error=code,
                        diagnostic=exc.detail
                        if isinstance(exc, PublicationError)
                        else str(exc),
                    )
                    try:
                        self.save()
                        self.note(
                            active,
                            "pending" if transient else "blocked",
                            error=None if transient else code,
                        )
                    except PublicationError as bookkeeping_error:
                        if str(bookkeeping_error) == "log_owner_mismatch":
                            return self.owner_mismatch()
                        raise
                return self.view(active, error=code)
