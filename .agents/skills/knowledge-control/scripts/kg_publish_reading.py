#!/usr/bin/env python
"""Publish one request's reading-library changes through a scoped PR."""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import subprocess
import sys
import unicodedata
from contextlib import redirect_stdout, suppress
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from time import monotonic, sleep
from typing import Any
from urllib.parse import parse_qsl, urlsplit
from uuid import UUID, uuid4, uuid5

# The entry point can run from the main checkout without writing bytecode to it.
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "ops"))

from kg_lib import parse_node  # noqa: E402
from kg_reading import JsonArgumentParser  # noqa: E402
from kg_reading import _parser as reading_parser  # noqa: E402
from kg_reading_library import RECORD_IDS  # noqa: E402
from lib.git_environment import git_environment  # noqa: E402
from worker_logs import journal  # noqa: E402
from worker_logs.journal import PublicationError  # noqa: E402
from worker_logs.publication import (  # noqa: E402
    GitHub,
    GitHubHTTPError,
    read_pr_at_head,
)
from worker_logs.safety import URL, Guard, decoded  # noqa: E402

SCRIPT_DIR = Path(".agents/skills/knowledge-control/scripts")
LIBRARY = "knowledge/reading_library/"
MAX_CHANGED_FILES = 20
MAIN_REF = "refs/reading-library-publication/main"
LOCK_REF = "refs/heads/reading-library/lock"
LOCK_WAIT_SECONDS = 120
PRIVATE_DIR = "reading-library-publication"
DISABLED = "reading-library-publication.disabled"
TITLE = "読書ライブラリの記録を登録"
PUBLISHER = "Reading Library <reading-library@users.noreply.github.com>"
REMOTE = re.compile(
    r"(?:git@github\.com:|ssh://git@github\.com/|https://github\.com/)"
    r"([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)",
    re.IGNORECASE,
)
REQUEST_ID = re.compile(r"[0-9a-f]{32}")
COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
SECRET_NAME = re.compile(r"TOKEN|PASSWORD|SECRET|API_?KEY", re.IGNORECASE)
EMAIL = re.compile(r"[\w.!#$%&'*+=?^\x60{|}~-]+@[\w-]+(?:\.[\w-]+)+")
SIGNED_URL_KEYS = {"sig", "signature", "x-amz-signature", "x-goog-signature"}
EXTRA_CREDENTIAL = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"
    r"|\b(?:glpat-|xox[baprs]-)[A-Za-z0-9_-]{12,}"
    r"|\bbearer\s+[A-Za-z0-9._~+/=-]{12,}"
    r"|\b(?:access_token|client_secret|x-amz-signature|signature)\s*=",
    re.IGNORECASE,
)
Operation = list[str | dict[str, int]]


class PublishError(ValueError):
    """A stable error code with optional details for the private request log."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code)
        self.detail = detail


def require(condition: bool, code: str) -> None:
    if not condition:
        raise PublishError(code)


def sha(value: Any) -> str:
    require(isinstance(value, str) and bool(COMMIT_SHA.fullmatch(value)), "invalid_sha")
    return str(value)


def record_path(relative: str) -> str:
    path = Path(relative)
    require(len(path.parts) == 4 and relative.startswith(LIBRARY), "unsafe_diff")
    kind = path.parent.name.removesuffix("s")
    pattern = RECORD_IDS.get(kind)
    require(
        pattern is not None
        and bool(pattern.fullmatch(path.stem))
        and relative == f"{LIBRARY}{kind}s/{path.stem}.md",
        "unsafe_diff",
    )
    return relative


def public_check(path: str, data: bytes) -> None:
    text = data.decode("utf-8")
    # Check the committed Markdown as well as the interpreted frontmatter, which
    # can contain characters represented as YAML escapes in the source.
    record = parse_node(Path(path), text=text)
    private = [v for k, v in os.environ.items() if SECRET_NAME.search(k) and v]
    guard = Guard(private)

    def check(value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                check(key)
                check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)
        elif isinstance(value, str):
            guard.check(value)
            view = unicodedata.normalize("NFKC", decoded(html.unescape(decoded(value))))
            guard.check(view)
            require(not EMAIL.search(view), "email_address")
            require(not EXTRA_CREDENTIAL.search(view), "credential")
            for text in (value, view):
                for match in URL.finditer(text):
                    query = urlsplit(match[0]).query
                    require(
                        not any(
                            key.casefold() in SIGNED_URL_KEYS and signature
                            for key, signature in parse_qsl(query)
                        ),
                        "credential",
                    )

    check(path)
    check(text)
    check(record.meta)


def parse_operations(value: Any) -> list[Operation]:
    if not isinstance(value, list) or not value:
        raise PublishError("invalid_operations")
    operations = []
    for position, args in enumerate(value, start=1):
        if not isinstance(args, list) or not args or not isinstance(args[0], str):
            raise PublishError("invalid_operation")
        operation: Operation = [args[0]]
        for arg in args[1:]:
            if isinstance(arg, str):
                operation.append(arg)
                continue
            if not isinstance(arg, dict) or len(arg) != 1:
                raise PublishError("invalid_operation_argument")
            reference, source = next(iter(arg.items()))
            if (
                reference not in {"id_from", "endpoint_from"}
                or type(source) is not int
                or not 1 <= source < position
            ):
                raise PublishError("invalid_operation_reference")
            operation.append({reference: source})
        operations.append(operation)
    return operations


def resolve_arguments(operation: Operation, recorded: list[str]) -> list[str]:
    args = []
    for arg in operation:
        if isinstance(arg, str):
            args.append(arg)
            continue
        reference, source = next(iter(arg.items()))
        path = Path(recorded[source - 1])
        if reference == "endpoint_from":
            kind = path.parent.name.removesuffix("s")
            require(kind in {"paper", "note"}, "invalid_endpoint_reference")
            args.append(f"{kind}:{path.stem}")
        else:
            args.append(path.stem)
    return args


def freeze_args(args: list[str], identity: str, recorded_at: str) -> list[str]:
    """Keep generated note/relation identities and timestamps on replay."""
    try:
        with redirect_stdout(StringIO()):
            parsed = reading_parser().parse_args(args)
    except ValueError as exc:
        raise PublishError("invalid_registration_arguments", str(exc)) from None
    except SystemExit:
        raise PublishError("invalid_registration_arguments") from None
    defaults = []
    if parsed.command in {"add-note", "add-relation"} and parsed.id is None:
        kind = parsed.command.removeprefix("add-")
        defaults.append(f"--id={kind}-{identity}")
    if parsed.command == "add-note" and parsed.recorded_at is None:
        defaults.append(f"--recorded-at={recorded_at}")
    return [args[0], *defaults, *args[1:]]


@dataclass(frozen=True)
class Candidate:
    base: str
    head: str
    paths: list[str]
    changes: dict[str, str]
    checkout: str


class Publisher:
    def __init__(self, request_id: str) -> None:
        self.request_id = request_id
        self.branch = f"reading-library/{request_id}"
        self.ref = f"refs/heads/{self.branch}"
        self.env = git_environment()
        self.env.pop("KNOWLEDGE_DIR", None)
        self.env.update(
            GIT_NO_REPLACE_OBJECTS="1",
            GIT_TERMINAL_PROMPT="0",
            PYTHONDONTWRITEBYTECODE="1",
        )
        self.stage = "repository"
        self.operation: int | None = None
        self.state: dict[str, Any] = {}
        self.common: Path | None = None
        self.journal: Path | None = None
        self.worktrees: Path | None = None

    def run(
        self,
        argv: list[str],
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
    ) -> bytes:
        result = subprocess.run(
            argv, cwd=cwd, env=env or self.env, capture_output=True, timeout=120
        )
        if result.returncode:
            details = (result.stdout + b"\n" + result.stderr).decode("utf-8", "replace")
            raise PublishError(f"{self.stage}_failed", details[-16000:])
        return result.stdout

    def git(self, *args: str, cwd: Path | None = None) -> bytes:
        return self.run(
            ["git", *args], cwd=cwd or (self.common.parent if self.common else None)
        )

    def setup(self) -> None:
        common = (
            self.git("rev-parse", "--path-format=absolute", "--git-common-dir")
            .decode()
            .strip()
        )
        self.common = Path(common).resolve()
        require(self.common.name == ".git" and self.common.is_dir(), "invalid_checkout")
        self.worktrees = self.common.parent / ".claude/worktrees"
        require(
            self.worktrees.resolve() == self.worktrees, "invalid_worktree_directory"
        )
        self.journal = self.common / PRIVATE_DIR / self.request_id / "request.json"

    def save(self) -> None:
        assert self.journal is not None
        journal.atomic(self.journal, self.state)

    def repository(self) -> str:
        fetch = self.git("remote", "get-url", "--all", "origin").decode().splitlines()
        push = (
            self.git("remote", "get-url", "--push", "--all", "origin")
            .decode()
            .splitlines()
        )
        repos = set()
        for urls in (fetch, push):
            match = REMOTE.fullmatch(urls[0].rstrip("/")) if len(urls) == 1 else None
            if match is None:
                raise PublishError("invalid_origin")
            repos.add(match[1].casefold().removesuffix(".git"))
        require(len(repos) == 1, "origin_mismatch")
        return repos.pop()

    def enabled(self) -> None:
        assert self.common is not None
        require(not os.path.lexists(self.common / DISABLED), "publication_disabled")

    def main_tip(self) -> str:
        self.git(
            "fetch",
            "--no-tags",
            "--no-write-fetch-head",
            "--refmap=",
            "--no-prune",
            "--no-prune-tags",
            "--no-recurse-submodules",
            "origin",
            f"+refs/heads/main:{MAIN_REF}",
        )
        return sha(self.git("rev-parse", MAIN_REF).decode().strip())

    def checkout(self, name: str) -> Path:
        assert self.worktrees is not None
        require(
            bool(
                re.fullmatch(rf"reading-library-{self.request_id}-[0-9a-f]{{12}}", name)
            ),
            "invalid_request_checkout",
        )
        tree = self.worktrees / name
        require(not tree.is_symlink(), "invalid_request_checkout")
        return tree

    def changes(self, *revisions: str, cwd: Path | None = None) -> bytes:
        return self.git(
            "diff",
            "--raw",
            "--no-abbrev",
            "--no-renames",
            "--ignore-submodules=none",
            "-z",
            *revisions,
            cwd=cwd,
        )

    def dirty(self, tree: Path) -> bytes:
        return self.git(
            "status",
            "--porcelain=v1",
            "-z",
            "--no-renames",
            "--untracked-files=all",
            "--ignore-submodules=none",
            cwd=tree,
        )

    @staticmethod
    def checked_changes(raw: bytes) -> dict[str, str]:
        *entries, tail = raw.split(b"\0")
        require(tail == b"" and len(entries) % 2 == 0, "unsafe_diff")
        require(len(entries) // 2 <= MAX_CHANGED_FILES, "too_many_changed_files")
        changes: dict[str, str] = {}
        for header, filename in zip(entries[::2], entries[1::2], strict=True):
            path = record_path(filename.decode())
            old_mode, new_mode, _before, _after, status = header.split()
            change = {b"A": "added", b"M": "modified"}.get(status)
            if (
                change is None
                or new_mode != b"100644"
                or old_mode != (b":000000" if change == "added" else b":100644")
            ):
                raise PublishError("unsafe_file_type")
            require(path not in changes, "unsafe_diff")
            changes[path] = change
        return changes

    def validate(self, tree: Path, base: str) -> None:
        self.stage = "validate"
        self.run(
            [
                sys.executable,
                str(SCRIPT_DIR / "kg_validate.py"),
                "--check-summary",
                "--base-ref",
                base,
            ],
            cwd=tree,
        )

    def register(self, tree: Path) -> tuple[list[str], dict[str, str]]:
        paths: list[str] = []
        changes: dict[str, str] = {}
        self.stage = "register"
        operations = parse_operations(self.state["operations"])
        for position, operation in enumerate(operations, start=1):
            self.stage = "register"
            self.operation = position
            identity = (
                self.request_id
                if position == 1
                else uuid5(UUID(self.request_id), str(position)).hex
            )
            args = freeze_args(
                resolve_arguments(operation, paths), identity, self.state["recorded_at"]
            )
            result = journal.decode(
                self.run(
                    [sys.executable, str(SCRIPT_DIR / "kg_reading.py"), *args],
                    cwd=tree,
                )
            )
            self.stage = "scope"
            path = record_path("knowledge/" + result["path"])
            require(
                result.get("ok") is True and result.get("id") == Path(path).stem,
                "registration_mismatch",
            )
            paths.append(path)
            action = result.get("action")
            if action == "unchanged":
                continue
            change = {"created": "added", "updated": "modified"}.get(action)
            if change is None:
                raise PublishError("registration_mismatch")
            # A later reading event can update a card added by an earlier operation.
            changes.setdefault(path, change)
            require(len(changes) <= MAX_CHANGED_FILES, "too_many_changed_files")
        self.operation = None
        prefixes = {"added": b"?? ", "modified": b" M "}
        expected = {
            prefixes[change] + path.encode() for path, change in changes.items()
        }
        *dirty, tail = self.dirty(tree).split(b"\0")
        require(
            tail == b"" and len(dirty) == len(expected) and set(dirty) == expected,
            "unsafe_diff",
        )
        return paths, changes

    @staticmethod
    def worktree_contents(tree: Path, paths: list[str]) -> dict[str, bytes]:
        contents = {}
        for path in dict.fromkeys(paths):
            target = tree / path
            require(target.is_file() and target.resolve() == target, "unsafe_file_type")
            contents[path] = target.read_bytes()
        return contents

    def commit(
        self, tree: str, parent: str, message: str, *, cwd: Path | None = None
    ) -> str:
        # Use a fixed identity so local Git metadata cannot disclose an address.
        result = self.run(
            ["git", "commit-tree", tree, "-p", parent, "-m", message],
            cwd=cwd,
            env={
                **self.env,
                "GIT_AUTHOR_NAME": "Reading Library",
                "GIT_AUTHOR_EMAIL": "reading-library@users.noreply.github.com",
                "GIT_COMMITTER_NAME": "Reading Library",
                "GIT_COMMITTER_EMAIL": "reading-library@users.noreply.github.com",
            },
        )
        return sha(result.decode().strip())

    def prepare(self, base: str) -> Candidate:
        self.stage = "worktree"
        name = f"reading-library-{self.request_id}-{uuid4().hex[:12]}"
        tree = self.checkout(name)
        self.state["worktree"] = name
        self.save()
        tree.parent.mkdir(parents=True, exist_ok=True)
        # Registration validates code relations whose targets can be anywhere
        # in the repository. Use a complete checkout of the pinned main.
        self.git(
            "-c",
            "core.sparseCheckout=false",
            "worktree",
            "add",
            "-b",
            name,
            str(tree),
            base,
        )
        tree.chmod(0o700)
        paths, changes = self.register(tree)
        contents = self.worktree_contents(tree, paths)
        self.validate(tree, base)
        self.stage = "privacy"
        for path, data in contents.items():
            public_check(path, data)
        head = base
        if changes:
            self.stage = "commit"
            self.git("add", "--", *changes, cwd=tree)
            require(
                self.checked_changes(self.changes("--cached", base, cwd=tree))
                == changes,
                "unsafe_diff",
            )
            require(
                all(
                    self.git("show", f":{path}", cwd=tree) == contents[path]
                    for path in changes
                ),
                "staged_content_changed",
            )
            index_tree = self.git("write-tree", cwd=tree).decode().strip()
            head = self.commit(index_tree, base, TITLE, cwd=tree)
            self.git("update-ref", "HEAD", head, base, cwd=tree)
        candidate = Candidate(base, head, paths, changes, name)
        self.state["candidate"] = asdict(candidate)
        self.save()
        return candidate

    def verify_candidate(
        self, candidate: Candidate, *, revalidate: bool = False
    ) -> None:
        self.stage = "scope"
        paths = [record_path(path) for path in candidate.paths]
        require(bool(paths) and set(candidate.changes) <= set(paths), "unsafe_diff")
        base, head = sha(candidate.base), sha(candidate.head)
        if not candidate.changes:
            require(base == head, "unexpected_commit_parent")
        else:
            parents = self.git("rev-list", "-1", "--parents", head).decode().split()
            require(parents == [head, base], "unexpected_commit_parent")
            require(
                self.checked_changes(self.changes(base, head)) == candidate.changes,
                "unsafe_diff",
            )
            identity = self.git("show", "-s", "--format=%an <%ae>%n%cn <%ce>%n%B", head)
            require(
                identity.decode().strip().splitlines() == [PUBLISHER, PUBLISHER, TITLE],
                "commit_identity_changed",
            )
        self.stage = "privacy"
        contents = {
            path: self.git("show", f"{head}:{path}") for path in dict.fromkeys(paths)
        }
        for path, data in contents.items():
            public_check(path, data)
        if revalidate:
            self.stage = "scope"
            tree = self.checkout(candidate.checkout)
            require(
                (tree / ".git").is_file()
                and self.git("rev-parse", "HEAD", cwd=tree).decode().strip() == head
                and not self.dirty(tree)
                and self.worktree_contents(tree, paths) == contents,
                "worktree_changed",
            )
            self.validate(tree, base)

    def remote_ref(self, ref: str) -> str:
        raw = self.git("ls-remote", "--refs", "origin", ref)
        if not raw:
            return ""
        head, observed_ref = raw.decode().split()
        require(observed_ref == ref, "remote_head_changed")
        return sha(head)

    def push_ref(self, ref: str, expected: str, head: str) -> None:
        self.git(
            "push",
            "--no-follow-tags",
            "--recurse-submodules=no",
            f"--force-with-lease={ref}:{expected}",
            "origin",
            f"{head}:{ref}",
        )

    def acquire_repository_lock(self, base: str) -> None:
        self.stage = "publication_lock"
        self.enabled()
        require(self.repository() == self.gh.repo, "origin_mismatch")
        lock_sha = self.state.get("lock_sha")
        if lock_sha is None:
            # The lock commit contains only an already-public main tree. Its
            # unique SHA distinguishes an acquired lock from an up-to-date push.
            tree = self.git("rev-parse", f"{base}^{{tree}}").decode().strip()
            lock_sha = self.commit(tree, base, f"Reading library lock {uuid4().hex}")
            self.state["lock_sha"] = lock_sha
            self.save()
        lock_sha = sha(lock_sha)
        deadline = monotonic() + LOCK_WAIT_SECONDS
        while True:
            self.enabled()
            observed = self.remote_ref(LOCK_REF)
            if not observed:
                try:
                    self.push_ref(LOCK_REF, "", lock_sha)
                except PublishError:
                    observed = self.remote_ref(LOCK_REF)
                    if not observed:
                        raise
                else:
                    return
            if observed == lock_sha:
                return
            if monotonic() >= deadline:
                raise PublishError("publication_lock_busy")
            sleep(1)

    def release_repository_lock(self) -> None:
        lock_sha = self.state.get("lock_sha")
        if lock_sha is None or self.merge_pending():
            return
        self.stage = "publication_lock"
        require(self.repository() == self.gh.repo, "origin_mismatch")
        if sha(lock_sha) == self.remote_ref(LOCK_REF):
            self.push_ref(LOCK_REF, lock_sha, "")
        del self.state["lock_sha"]
        self.save()

    def merge_pending(self) -> bool:
        return bool(
            self.state.get("merge_attempted") and not self.state.get("merge_commit")
        )

    def remote_head(self, candidate: Candidate | None) -> str:
        self.stage = "push"
        head = self.remote_ref(self.ref)
        known = {self.state.get("pushed_head"), candidate.head if candidate else None}
        require(not head or head in known, "remote_head_changed")
        return head

    @property
    def body(self) -> str:
        return f"読書ライブラリの登録 CLI で作成。\n\n<!-- reading-library-publication:{self.state['marker']} -->"

    def identify_pr(self, pr: dict[str, Any], heads: set[str]) -> int:
        number = pr.get("number")
        if type(number) is not int or number <= 0:
            raise PublishError("pr_identity_changed")
        require(
            pr.get("title") == TITLE
            and pr.get("body") == self.body
            and pr.get("draft") is False
            and pr["base"]["ref"] == "main"
            and pr["head"]["ref"] == self.branch
            and pr["head"]["sha"] in heads
            and all(
                pr[side]["repo"]["full_name"].casefold() == self.gh.repo
                for side in ("base", "head")
            )
            and (self.state.get("pr") is None or self.state["pr"] == number),
            "pr_identity_changed",
        )
        return number

    def check_open_pr(self, pr: dict[str, Any], candidate: Candidate) -> None:
        self.identify_pr(pr, {candidate.head})
        require(pr.get("state") == "open" and pr.get("merged") is False, "pr_not_open")

    def existing_pr(self, candidate: Candidate | None) -> dict[str, Any] | None:
        self.stage = "pr"
        number = self.state.get("pr")
        pr: dict[str, Any]
        if number is not None:
            pr = self.gh.get(number)
        elif self.state.get("creating_pr"):
            found = self.gh.find(self.branch)
            require(len(found) <= 1, "multiple_matching_prs")
            if not found:
                return None
            pr = self.gh.get(found[0]["number"])
        else:
            return None
        heads = {
            v
            for v in (
                self.state.get("pushed_head"),
                candidate.head if candidate else None,
            )
            if v
        }
        self.state["pr"] = self.identify_pr(pr, heads)
        self.save()
        return pr

    def put_pr(self, candidate: Candidate, remote: str) -> int:
        self.stage = "push"
        self.enabled()
        require(self.repository() == self.gh.repo, "origin_mismatch")
        if remote != candidate.head:
            self.push_ref(self.ref, remote, candidate.head)
        self.state["pushed_head"] = candidate.head
        self.save()
        self.stage = "pr"
        if self.state.get("pr") is None:
            require(not self.gh.find(self.branch), "unowned_pr")
            self.enabled()
            self.state["creating_pr"] = True
            self.save()
            pr = self.gh.create(self.branch, TITLE, self.body)
            self.state["pr"] = self.identify_pr(pr, {candidate.head})
            self.save()
        return int(self.state["pr"])

    def send_merge(self, number: int, candidate: Candidate) -> str:
        self.stage = "merge"
        self.check_open_pr(self.gh.get(number), candidate)
        require(
            self.remote_ref(LOCK_REF) == self.state["lock_sha"], "publication_lock_lost"
        )
        self.enabled()
        pending = self.merge_pending()
        self.state["merge_attempted"] = True
        self.save()
        try:
            reply = self.gh.request(
                f"repos/{self.gh.repo}/pulls/{number}/merge",
                "PUT",
                {"merge_method": "merge", "sha": candidate.head},
            )
        except GitHubHTTPError as exc:
            if 400 <= exc.status < 500 and not pending:
                self.state["merge_attempted"] = False
                self.save()
                raise PublishError("merge_rejected", exc.detail or "") from None
            raise
        require(
            isinstance(reply, dict) and reply.get("merged") is True,
            "merge_unconfirmed",
        )
        return sha(reply.get("sha"))

    def verify_merge(self, candidate: Candidate, commit: str, main: str) -> None:
        self.stage = "verify_merge"
        self.git("merge-base", "--is-ancestor", commit, main)
        parents = self.git("rev-list", "-1", "--parents", commit).decode().split()
        # GitHub's merge endpoint pins only the PR head. Surface an intervening
        # main update in the response if it raced the last main fetch.
        require(
            parents == [commit, candidate.base, candidate.head],
            "merge_base_or_head_changed",
        )
        require(
            self.changes(candidate.base, candidate.head)
            == self.changes(candidate.base, commit),
            "merged_content_changed",
        )

    def finish(
        self, candidate: Candidate, status: str, commit: str | None = None
    ) -> None:
        self.state["completed"] = status
        self.state["merge_commit"] = commit
        self.save()
        try:
            tree = self.checkout(candidate.checkout)
            if tree.exists():
                # Git refuses to remove a worktree with local changes.
                self.git("worktree", "remove", str(tree))
                self.git(
                    "update-ref",
                    "-d",
                    f"refs/heads/{candidate.checkout}",
                    candidate.head,
                )
        except (PublishError, OSError, subprocess.SubprocessError):
            self.state["cleanup_pending"] = True
            self.save()

    def publish(self, operations: list[Operation], *, retry: bool) -> None:
        assert self.journal is not None
        with journal.locked(self.journal.parent.parent / "publish.json"):
            self.stage = "request"
            if retry:
                require(
                    self.journal.is_file() and not self.journal.is_symlink(),
                    "unknown_request",
                )
                self.state = journal.decode(self.journal.read_bytes())
            else:
                require(not self.journal.exists(), "request_exists")
                self.state = {
                    "version": 1,
                    "repo": self.repository(),
                    "marker": uuid4().hex,
                    "operations": operations,
                    "recorded_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                self.save()
            repo = self.repository()
            require(self.state.get("version") == 1, "invalid_request_version")
            require(repo == self.state["repo"], "origin_mismatch")
            self.gh = GitHub(repo)
            candidate = (
                Candidate(**self.state["candidate"])
                if "candidate" in self.state
                else None
            )
            try:
                if not self.state.get("completed"):
                    self.apply_request(candidate)
            except BaseException:
                stage = self.stage
                with suppress(ValueError, OSError, subprocess.SubprocessError):
                    self.release_repository_lock()
                self.stage = stage
                raise
            self.release_repository_lock()

    def apply_request(self, candidate: Candidate | None) -> None:
        for _ in range(3):
            self.stage = "fetch"
            main = self.main_tip()
            pr = self.existing_pr(candidate)
            if pr is not None and pr.get("merged") is True:
                if candidate is None:
                    raise PublishError("missing_candidate")
                commit = sha(pr.get("merge_commit_sha"))
                self.state["merge_commit"] = commit
                self.save()
                self.verify_candidate(candidate)
                self.verify_merge(candidate, commit, main)
                self.finish(candidate, "merged", commit)
                return
            require(pr is None or pr.get("state") == "open", "pr_not_open")
            self.stage = "stopped"
            self.enabled()
            remote = self.remote_head(candidate)
            if remote:
                self.state["pushed_head"] = remote
                self.save()
            reused = (
                candidate is not None
                and candidate.base == main
                and self.checkout(candidate.checkout).is_dir()
            )
            if candidate is None or not reused:
                require(not self.merge_pending(), "merge_outcome_pending")
                candidate = self.prepare(main)
            self.verify_candidate(candidate, revalidate=reused)
            if not candidate.changes:
                self.finish(candidate, "unchanged")
                return
            self.acquire_repository_lock(main)
            self.stage = "fetch"
            if self.main_tip() != main:
                continue
            number = self.put_pr(candidate, remote)
            self.stage = "pr"
            self.check_open_pr(
                read_pr_at_head(self.gh.get, number, {candidate.head}), candidate
            )
            files = self.gh.files(number)
            observed = {
                file["filename"]: file["status"]
                for file in files
                if "previous_filename" not in file
            }
            require(
                len(observed) == len(files) and observed == candidate.changes,
                "pr_diff_mismatch",
            )
            self.stage = "fetch"
            if self.main_tip() != main:
                continue
            commit = self.send_merge(number, candidate)
            self.state["merge_commit"] = commit
            self.save()
            self.stage = "verify_merge"
            self.verify_merge(candidate, commit, self.main_tip())
            self.finish(candidate, "merged", commit)
            return
        raise PublishError("main_advanced")

    def result(self, error: str | None = None) -> dict[str, Any]:
        candidate = self.state.get("candidate")
        paths = candidate.get("paths") if isinstance(candidate, dict) else None
        record_ids = (
            list(
                dict.fromkeys(
                    Path(path).stem for path in paths if isinstance(path, str)
                )
            )
            if isinstance(paths, list)
            else []
        )
        worktree = self.state.get("worktree")
        saved = self.journal is not None and self.journal.is_file()
        merge_status = self.state.get("completed", "not_sent")
        if self.state.get("merge_attempted") and not self.state.get("completed"):
            merge_status = "unconfirmed"
        if error == "merge_rejected":
            merge_status = "rejected"
        return {
            "ok": error is None,
            "stage": self.stage if error else "complete",
            "operation": self.operation if error else None,
            "error": error,
            "pr": self.state.get("pr"),
            "merge_status": merge_status,
            "merge_commit": self.state.get("merge_commit"),
            "record_ids": record_ids,
            "request_id": self.request_id,
            "branch": self.branch,
            "worktree": str(self.worktrees / worktree)
            if self.worktrees
            and isinstance(worktree, str)
            and (self.worktrees / worktree).exists()
            else None,
            "request_file": str(self.journal) if saved else None,
            "retry": ["--retry", self.request_id] if saved and error else None,
            "cleanup_pending": self.state.get("cleanup_pending", False),
            "publication_lock_pending": "lock_sha" in self.state,
        }


def main() -> int:
    parser = JsonArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--retry", metavar="REQUEST_ID", help="resume a saved publication"
    )
    group.add_argument(
        "--request-id",
        help="reserve an ID before starting (32 lowercase hex characters)",
    )
    parser.add_argument(
        "--batch",
        metavar="FILE",
        help="read a JSON array of argument lists (use - for stdin)",
    )
    parser.add_argument(
        "registration",
        nargs=argparse.REMAINDER,
        help="kg_reading.py subcommand and arguments",
    )
    try:
        args = parser.parse_args()
        request_id = next(
            (value for value in (args.retry, args.request_id) if value is not None),
            uuid4().hex,
        )
        require(bool(REQUEST_ID.fullmatch(request_id)), "invalid_request_id")
        require(
            sum(
                (
                    bool(args.registration),
                    args.batch is not None,
                    args.retry is not None,
                )
            )
            == 1,
            "registration_batch_or_retry_required",
        )
        operations: list[Operation] = []
        if args.batch is not None:
            raw = (
                sys.stdin.read()
                if args.batch == "-"
                else Path(args.batch).read_text(encoding="utf-8")
            )
            operations = parse_operations(
                json.loads(raw, object_pairs_hook=journal.unique)
            )
        elif args.registration:
            operations = parse_operations([args.registration])
    except (OSError, ValueError) as exc:
        print(
            json.dumps(
                {"ok": False, "stage": "arguments", "error": str(exc)},
                ensure_ascii=False,
            )
        )
        return 2

    publisher = Publisher(request_id)
    try:
        publisher.setup()
        publisher.publish(operations, retry=args.retry is not None)
    except KeyboardInterrupt:
        print(json.dumps(publisher.result("interrupted"), ensure_ascii=False))
        return 130
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        subprocess.SubprocessError,
    ) as exc:
        code = (
            str(exc)
            if isinstance(exc, (PublishError, PublicationError))
            else f"{publisher.stage}_failed"
        )
        detail = getattr(exc, "detail", None)
        if detail and publisher.journal is not None and publisher.journal.is_file():
            path = publisher.journal.with_name("failure.json")
            with suppress(OSError, PublicationError):
                journal.atomic(
                    path, {"stage": publisher.stage, "error": code, "detail": detail}
                )
        print(json.dumps(publisher.result(code), ensure_ascii=False))
        return 2
    print(json.dumps(publisher.result(), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
