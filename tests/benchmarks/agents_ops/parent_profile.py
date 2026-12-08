"""Profile parent CLI commands on synthetic state; never touches real GitHub.

The code under test is a non-linked clone of ``--checkout`` at ``--revision``.
It is also the project repository and has a real bare origin, so the CLI takes
the same registry and operation flocks as on the host. Each command starts as
``python -P -m parent`` with the variables ``tl --dev <clone>`` sets, without a
launcher process of its own (so T0 comes from the process start); its ``tl``
children go through the test launcher of ``runtime_dev``. GitHub
is an in-process fake REST server with injected latency, ``systemd-run`` and
``systemctl`` are fakes that only record their calls, and the registry holds
the bench parents plus synthetic peers sized like the host (68 records, about
27 MB, the largest about 10 MB; ``--state-scale`` shrinks it for tests).

Every batch restores the seeded state and starts one process per bench parent
at once. Each process is reaped with ``wait4`` for its CPU time; metrics v2
rows (when the checkout writes them) supply the component breakdown. A separate
cProfile pass gives function-level time, with the main thread's CPU clock
(``cpu``, for component shares) and with wall time (``wall``). Results go to
``--output``: ``runs.jsonl`` (one full row per process), ``rows.jsonl`` (the
compact rows every summary value is computed from), ``summary.json`` and
``profile.json``. ``--summarize rows.jsonl...`` recomputes the conditions from
saved compact rows and ``--report summary.json`` prints their tables. Wall time
is Popen to ``wait4`` and CPU is the ``wait4`` user+system time; the overhead
check (metrics on and off) is summarized apart from the other conditions, with
each side's ``wait4`` minor faults (an excess there is CPython's frame-stack
chunk churn; see ``run_on_own_stack`` in ``parent/metrics.py``).

Example (baseline at main, then this branch):
    .venv/bin/python tests/benchmarks/agents_ops/parent_profile.py \
        --checkout . --revision origin/main --output /path/to/main
    .venv/bin/python tests/benchmarks/agents_ops/parent_profile.py \
        --checkout . --output /path/to/branch
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import os
import pstats
import random
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
SUPPORT = ROOT / "tests/support/agents_ops"
COMMANDS = (
    "status",
    "register",
    "delegate",
    "create-child",
    "review-request",
    "receive-worker",
    "merge-status",
)
EXPECTED_EXIT = {"receive-worker": 124}
BENCH_PARENTS = 10
REGISTER_OFFSET = 20
CHILD_START = 1000
PR_START = 2000
PEER_START = 5000
# Host record shape (KiB, status, tasks, reviews, runs, helpers, JSON nodes),
# measured as sizes only; contents are generated.
HOST_PROFILE = (
    (9711, "a", 8, 6, 22, 0, 2642), (2535, "e", 1, 1, 8, 0, 749),
    (2140, "e", 7, 7, 33, 0, 3566), (1778, "e", 1, 1, 6, 0, 557),
    (1391, "e", 5, 2, 24, 2, 2229), (1230, "e", 5, 1, 14, 2, 1566),
    (1230, "e", 1, 1, 6, 0, 651), (1066, "e", 2, 2, 10, 0, 860),
    (1000, "a", 13, 8, 120, 6, 9136), (516, "a", 18, 16, 74, 0, 5250),
    (472, "a", 9, 3, 67, 0, 5041), (452, "r", 9, 6, 59, 2, 4347),
    (411, "a", 10, 5, 51, 8, 3913), (268, "e", 10, 3, 31, 4, 3104),
    (225, "e", 6, 6, 17, 0, 1686), (194, "a", 1, 13, 22, 0, 1556),
    (192, "a", 8, 10, 23, 0, 1972), (181, "e", 8, 13, 22, 0, 1996),
    (175, "a", 4, 1, 22, 1, 1762), (162, "e", 12, 5, 18, 0, 1750),
    (154, "e", 4, 12, 16, 0, 1538), (139, "a", 6, 3, 10, 1, 1269),
    (133, "e", 3, 3, 7, 0, 864), (128, "e", 6, 6, 13, 0, 1252),
    (108, "e", 1, 1, 4, 0, 438), (108, "e", 1, 0, 4, 3, 497),
    (107, "e", 1, 1, 11, 1, 890), (102, "e", 3, 3, 10, 0, 920),
    (86, "e", 4, 6, 11, 0, 981), (81, "e", 3, 3, 9, 0, 995),
    (71, "a", 15, 6, 0, 0, 805), (68, "a", 8, 7, 0, 0, 621),
    (66, "e", 2, 2, 5, 0, 565), (60, "a", 1, 0, 9, 0, 439),
    (58, "a", 9, 8, 0, 0, 555), (55, "e", 1, 5, 4, 0, 496),
    (48, "e", 1, 3, 5, 0, 390), (47, "e", 1, 1, 3, 0, 375),
    (46, "a", 11, 2, 0, 0, 472), (44, "e", 3, 3, 3, 0, 631),
    (44, "e", 1, 1, 3, 0, 312), (39, "a", 10, 5, 0, 0, 452),
    (38, "e", 5, 10, 0, 0, 262), (38, "e", 1, 1, 3, 0, 352),
    (34, "e", 13, 11, 0, 0, 408), (33, "r", 8, 4, 0, 0, 403),
    (33, "e", 11, 8, 0, 0, 376), (28, "e", 5, 3, 0, 0, 266),
    (27, "a", 9, 1, 0, 0, 328), (24, "a", 6, 0, 2, 0, 270),
    (21, "e", 1, 1, 2, 0, 200), (18, "e", 2, 2, 1, 0, 211),
    (18, "e", 1, 0, 2, 0, 146), (15, "e", 1, 1, 1, 0, 163),
    (11, "e", 4, 1, 0, 0, 172), (10, "e", 7, 3, 0, 0, 167),
    (9, "r", 1, 0, 1, 0, 108), (8, "e", 1, 3, 0, 0, 96),
)  # fmt: skip
STATUS = {"a": "active", "e": "ended", "r": "released"}
# Component groups for the cProfile pass; the first matching rule wins.
# Builtins and comprehensions have no rule: their time goes to their callers'
# groups, so posix.lstat under Path.resolve counts as filesystem and the
# set comprehension inside the registry's object hook as JSON parsing.
PROFILE_GROUPS = (
    ("import", ("<frozen importlib", "importlib/", "builtins.exec>", "marshal.loads>", "zipimport")),
    ("json.parse", ("json/decoder.py", "json/scanner.py", "json/__init__.py:299(loads)", "(unique_object)")),
    ("json.serialize", ("json/encoder.py", "json/__init__.py:120(dump)", "json/__init__.py:183(dumps)")),
    ("deepcopy", ("/copy.py",)),
    ("filesystem", ("/pathlib.py", "posixpath", "genericpath", "/os.py", "/shutil.py", "/tempfile.py", "/fnmatch.py", "/stat.py")),
    ("github.transport", ("issues/transport.py", "/requests/", "/urllib3/", "/http/", "/socket.py", "/ssl.py", "/email/", "/idna/", "/charset_normalizer/", "/certifi/", "/urllib/", "/selectors.py")),
    ("github.client", ("issues/cli.py", "parent/github.py", "issues/polling.py")),
    ("subprocess", ("/subprocess.py", "_posixsubprocess", "posix.waitpid", "posix.read>")),
    ("argparse", ("/argparse.py", "/gettext.py")),
    ("regex.compile", ("/re/_parser.py", "/re/_compiler.py", "/re/_casefix.py", "/sre_")),
    ("regex", ("/re/__init__.py",)),
    ("sqlite", ("/sqlite3/", "sqlite3.")),
    ("registry.logic", ("parent/state.py", "lib/state_files.py")),
    ("contextlib", ("/contextlib.py",)),
)  # fmt: skip


def repository_module(name: str) -> ModuleType:
    """Import a module of this repository's tests/ (which has no __init__.py)."""
    package = sys.modules.get("tests")
    if str(ROOT / "tests") not in list(getattr(package, "__path__", [])):
        # Outside pytest's import mode an installed package named tests wins.
        package = ModuleType("tests")
        package.__path__ = [str(ROOT / "tests")]
        sys.modules["tests"] = package
    for path in (str(ROOT / ".agents/ops"), str(ROOT)):
        if path not in sys.path:
            sys.path.insert(0, path)
    return importlib.import_module(name)


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, text=True, capture_output=True
    ).stdout.strip()


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = q * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def pressure() -> dict[str, Any]:
    load = Path("/proc/loadavg").read_text().split()[:3]
    try:
        psi = Path("/proc/pressure/cpu").read_text().splitlines()[0]
    except OSError:
        psi = None
    return {"time": time.time(), "loadavg": [float(v) for v in load], "psi_cpu": psi}


def node_count(value: Any) -> int:
    if isinstance(value, dict):
        return 1 + sum(node_count(item) for item in value.values())
    if isinstance(value, list):
        return 1 + sum(node_count(item) for item in value)
    return 1


@dataclass
class Batch:
    command: str
    concurrency: int
    latency_ms: int
    cache: str
    repeat: int
    metrics: bool = True
    # The cProfile clock ("cpu" or "wall") of a function-profile batch.
    profile: str | None = None
    # The metrics on/off check has its own labels and summary groups: an
    # explicit c1/l0/warm condition would otherwise share both.
    overhead: bool = False

    @property
    def label(self) -> str:
        return "".join(
            (
                f"{self.command}-c{self.concurrency}-l{self.latency_ms}",
                f"-{self.cache}-{self.repeat}",
                f"-prof-{self.profile}" if self.profile else "",
                "-overhead" if self.overhead else "",
                "" if self.metrics else "-nometrics",
            )
        )


class Bench:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        # Only as many bench parents as the largest batch starts at once.
        self.parents: int = args.largest
        self.root: Path = args.output
        self.repo = self.root / "repo"
        self.state = self.root / "state"
        self.seed = self.root / "seed"
        self.bin = self.root / "bin"
        self.runtime = self.root / "runtime"
        self.github_state = self.root / "github.json"
        self.github_calls = self.root / "github-calls.jsonl"
        self.github_lock = self.root / "github.lock"
        self.inputs = self.root / "inputs"
        self.children: dict[int, dict[str, int]] = {}
        self.worktrees: dict[tuple[int, str], Path] = {}
        self.fixtures = repository_module("tests.e2e.agents_ops.test_parent_session")
        server = repository_module("tests.support.agents_ops.fake_github_server")
        self.FakeGitHub = server.FakeGitHub
        self.gh_wrapper = server.gh_wrapper
        self.github: Any = None
        self.revision = ""

    # ----- environment -------------------------------------------------
    def prepare(self) -> None:
        self.root.mkdir(parents=True, exist_ok=False)
        for path in (self.bin, self.inputs, self.state):
            path.mkdir()
        checkout = self.args.checkout
        self.revision = git(checkout, "rev-parse", f"{self.args.revision}^{{commit}}")
        # The bare origin borrows the checkout's objects, so nothing is copied;
        # it holds only main, at the measured revision.
        origin = self.root / "origin.git"
        git(self.root, "init", "--quiet", "--bare", str(origin))
        objects = (
            Path(
                git(checkout, "rev-parse", "--path-format=absolute", "--git-common-dir")
            )
            / "objects"
        )
        (origin / "objects/info/alternates").write_text(f"{objects}\n")
        git(origin, "update-ref", "refs/heads/main", self.revision)
        git(origin, "symbolic-ref", "HEAD", "refs/heads/main")
        git(
            self.root,
            "clone",
            "--quiet",
            "--shared",
            "--no-checkout",
            str(origin),
            "repo",
        )
        git(self.repo, "sparse-checkout", "set", "--cone", ".agents/ops", "src/utils")
        git(self.repo, "checkout", "--quiet", "main")
        git(self.repo, "config", "user.name", "Parent Profile")
        git(self.repo, "config", "user.email", "profile@example.invalid")
        git(self.repo, "config", "maintenance.autoDetach", "false")
        git(self.repo, "config", "gc.auto", "0")
        if self.args.registry_binary is not None:
            native = self.repo / ".native/bin/tl-registry"
            native.parent.mkdir(parents=True)
            shutil.copy2(self.args.registry_binary, native)
        (self.repo / ".venv").symlink_to(ROOT / ".venv", target_is_directory=True)
        # A runtime home configured for the clone; its bin/tl serves --dev.
        repository_module("tests.support.agents_ops.runtime_dev").create_home(
            self.runtime, self.repo
        )
        (self.bin / "gh").write_text(self.gh_wrapper(self.fixtures.FAKE_GH))
        recorder = (
            f"#!{sys.executable}\nimport json, os, sys\n"
            f"open({str(self.root / 'systemd-calls.jsonl')!r}, 'a')"
            ".write(json.dumps([os.path.basename(sys.argv[0]), *sys.argv[1:]]) + '\\n')\n"
        )
        for name in ("systemd-run", "systemctl"):
            (self.bin / name).write_text(recorder)
        for name in ("claude", "codex", "herdr"):
            (self.bin / name).write_text(
                f"#!/bin/sh\necho 'profile must not run {name}' >&2\nexit 97\n"
            )
        for path in self.bin.iterdir():
            path.chmod(0o755)
        formats = self._ops_module("issues")
        sections = {
            name: "計測用。"
            for name in formats.PARENT_REQUIRED
            if name != formats.TASKS_HEADING
        }
        sections["全体の完了条件"] = "- [ ] 各成果の受入と統合結果を確認する。"
        body = formats.render_parent_body(sections, [])
        numbers = [*range(1, BENCH_PARENTS + 1)]
        numbers += [REGISTER_OFFSET + k for k in numbers]
        # Every registered peer has its parent issue, as on the host.
        numbers += [PEER_START + i for i in range(len(HOST_PROFILE))]
        issues = {
            str(n): {
                "id": 10000 + n,
                "number": n,
                "repository_url": "https://api.github.com/repos/o/r",
                "title": f"[開発] 計測親{n}",
                "body": body,
                "labels": [{"name": "issue:parent"}],
                "state": "open",
                "state_reason": None,
                "created_at": "2026-10-31T00:00:00Z",
            }
            for n in numbers
        }
        for n in range(10000, 10000 + self.args.unrelated_issues):
            issues[str(n)] = {
                "id": 10000 + n,
                "number": n,
                "body": body,
                "labels": [],
                "state": "closed",
            }
        self.github_state.write_text(
            json.dumps(
                {
                    "issues": issues,
                    "parents": {},
                    "comments": {str(n): [] for n in numbers},
                    "prs": [],
                    "next": CHILD_START,
                    "default_branch": "main",
                }
            )
        )
        self.github_calls.touch()

    @staticmethod
    def _ops_module(name: str) -> Any:
        return importlib.import_module(name)

    def environment(
        self,
        k: int,
        *,
        metrics: Path | None,
        profile: Path | None,
        clock: str | None = None,
    ) -> dict[str, str]:
        dropped = (
            "CLAUDE_",
            "CODEX_",
            "HERDR_",
            "TL_",
            "PARENT_",
            "AGENTS_TEST_",
            "TENNIS_LAB_CHECKOUT",
        )
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(dropped)
            and key
            not in {
                "AGENT_AUTO_MERGE",
                "GH_TOKEN",
                "GITHUB_TOKEN",
                "XDG_STATE_HOME",
                "PYTHONPATH",
                "PYTHONDONTWRITEBYTECODE",
                "VIRTUAL_ENV",
            }
        }
        env.update(
            PATH=f"{self.bin}{os.pathsep}{env['PATH']}",
            PYTHONPATH=os.pathsep.join(
                [
                    str(SUPPORT / "profile_bootstrap"),
                    str(self.repo / ".agents/ops"),
                    str(self.repo),
                ]
            ),
            # What ``tl --dev <clone>`` sets; the commands run as that launch.
            TL_RUNTIME_ROOT=str(self.repo),
            TL_REPO_ROOT=str(self.repo),
            TL_RUNTIME_HOME=str(self.runtime),
            XDG_STATE_HOME=str(self.state),
            CLAUDE_CODE_SESSION_ID=(
                f"bench-session-{k}" if k <= BENCH_PARENTS else f"bench-new-{k}"
            ),
            PARENT_GH_STATE=str(self.github_state),
            PARENT_GH_CALLS=str(self.github_calls),
            PARENT_PROFILE_GH_LOCK=str(self.github_lock),
            PARENT_PROFILE_GITHUB_URL=self.github.url,
        )
        if metrics is not None:
            env["PARENT_METRICS_FILE"] = str(metrics)
        if (profile is None) != (clock is None):
            raise ValueError("a profile directory needs its clock")
        if profile is not None and clock is not None:
            env["PARENT_PROFILE_CPROFILE"] = str(profile)
            env["PARENT_PROFILE_CLOCK"] = clock
        return env

    def cli(
        self, k: int, *args: str, ok: bool = True
    ) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(
            [
                sys.executable,
                "-P",
                "-m",
                "parent",
                "--repo",
                "o/r",
                "--parent",
                str(k),
                *args,
            ],
            cwd=self.repo,
            env=self.environment(k, metrics=None, profile=None),
            text=True,
            capture_output=True,
            timeout=600,
            check=False,
        )
        if ok and result.returncode != 0:
            raise RuntimeError(
                f"setup {args[0]} for parent {k} failed: {result.stderr[-2000:]}"
            )
        return result

    def write_input(self, name: str, value: Any) -> str:
        path = self.inputs / name
        path.write_text(
            value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        )
        return str(path)

    # ----- seeded state ------------------------------------------------
    def setup_parents(self) -> None:
        formats = self._ops_module("issues")
        agreement = self.write_input(
            "agreement.json",
            {
                "purpose": "計測",
                "scope": "fake repo only",
                "behavior": "same inputs",
                "acceptance": "requests measured",
                "human_confirmation": "この条件で合意します。",
            },
        )
        self.write_input("instruction.md", "差分と受入テストを確認する。")
        self.write_input("evidence.md", "受入テストを実行した。")
        self.write_input("reason.md", "永続状態の境界を確認するためこのモデルを選ぶ。")
        for k in range(1, self.parents + 1):
            self.cli(k, "register", "--summary", f"計測親{k}")
            self.cli(k, "checking")
            self.cli(k, "agree", "--spec", agreement)
            self.children[k] = {}
            # wait: delegated without a run; delegate: undelegated with a
            # worktree; review: closed by the PR that review-request takes.
            for role in ("wait", "delegate", "review", "new"):
                sections = {
                    name: name + "を計測する。" for name in formats.CHILD_REQUIRED
                }
                sections["依存関係"] = "なし。"
                sections["Acceptance checklist"] = (
                    "- [ ] 動作する\n  文脈: 計測。\n  下流への影響: なし。\n  検証方法・証拠: fake。"
                )
                manifest = {
                    "key": f"bench-{k}-{role}",
                    "spec": {
                        "role": "child",
                        "summary": f"計測子{k}{role}",
                        "parent": {"identifier": "開発", "number": k},
                        "sections": sections,
                        "labels": ["enhancement", "ci", "tests"],
                    },
                    "dependencies": [],
                }
                path = self.write_input(f"child-{k}-{role}.json", manifest)
                if role == "new":
                    continue
                before = set(json.loads(self.github_state.read_text())["issues"])
                self.cli(k, "create-child", "--spec", path)
                created = (
                    set(json.loads(self.github_state.read_text())["issues"]) - before
                )
                (number,) = (int(n) for n in created if int(n) >= CHILD_START)
                self.children[k][role] = number
                if role == "review":
                    continue
                worktree = self.repo / ".claude/worktrees" / f"bench-{k}-{role}"
                git(
                    self.repo,
                    "worktree",
                    "add",
                    "--quiet",
                    "-b",
                    f"codex/bench-{k}-{role}",
                    str(worktree),
                )
                self.worktrees[k, role] = worktree
            self.cli(k, *self.delegate_args(k, "wait"))
            # A committed PR for review-request.
            worktree = self.repo / ".claude/worktrees" / f"bench-{k}-pr"
            git(
                self.repo,
                "worktree",
                "add",
                "--quiet",
                "-b",
                f"codex/bench-{k}-pr",
                str(worktree),
            )
            (worktree / f"change-{k}.txt").write_text(f"bench {k}\n")
            git(worktree, "add", f"change-{k}.txt")
            git(worktree, "commit", "--quiet", "-m", f"bench child {k}")
            state = json.loads(self.github_state.read_text())
            state["prs"].append(
                {
                    "number": PR_START + k,
                    "title": f"子issue #{self.children[k]['review']} の実装",
                    "state": "open",
                    "draft": False,
                    "body": f"Closes #{self.children[k]['review']}",
                    "merged_at": None,
                    "labels": [],
                    "mergeable": True,
                    "statusCheckRollup": [
                        {
                            "__typename": "CheckRun",
                            "name": "Python",
                            "status": "COMPLETED",
                            "conclusion": "SUCCESS",
                        }
                    ],
                    "head": {
                        "sha": git(worktree, "rev-parse", "HEAD"),
                        "ref": f"codex/bench-{k}-pr",
                        "repo": {"full_name": "o/r"},
                    },
                    "base": {
                        "sha": git(self.repo, "rev-parse", "main"),
                        "ref": "main",
                        "repo": {"full_name": "o/r", "default_branch": "main"},
                    },
                }
            )
            self.github_state.write_text(json.dumps(state))
        reviewer = self.root / "reviewer"
        reviewer.write_text(
            f"#!{sys.executable}\n" + self.fixtures.FAKE_PARENT_REVIEWER
        )
        reviewer.chmod(0o755)

    def delegate_args(self, k: int, role: str) -> tuple[str, ...]:
        worktree = self.worktrees[k, role]
        return (
            "delegate",
            "--reserve-only",
            "--child",
            str(self.children[k][role]),
            "--agent",
            "codex",
            "--branch",
            f"codex/{worktree.name}",
            "--worktree",
            str(worktree),
        )

    def add_peers(self) -> dict[str, Any]:
        """Insert synthetic peers through the checkout's own Store."""
        scale = self.args.state_scale
        rng = random.Random(2931)
        template = self._bench_task()
        peers = {}
        for index, (kib, status, tasks, reviews, runs, helpers, nodes) in enumerate(
            HOST_PROFILE
        ):
            key = f"o/r#{PEER_START + index}"
            peers[key] = self._peer(
                index,
                int(kib * 1024 * scale),
                STATUS[status],
                tasks,
                reviews,
                runs,
                helpers,
                max(1, int(nodes * scale)),
                template,
                rng,
            )
        payload = self.root / "peers.json"
        payload.write_text(json.dumps(peers, ensure_ascii=False))
        script = (
            "import json, sys\nfrom pathlib import Path\n"
            "from parent.state import Store, state_directory\n"
            "store = Store(state_directory())\n"
            "peers = json.loads(Path(sys.argv[1]).read_text())\n"
            "with store.locked():\n"
            "    store.parents.update(peers)\n"
            "    store.save()\n"
            # The host registry is split into one file per parent (v2).
            "    store.migrate()\n"
        )
        env = self.environment(1, metrics=None, profile=None)
        subprocess.run(
            [sys.executable, "-c", script, str(payload)],
            cwd=self.repo,
            env=env,
            check=True,
        )
        payload.unlink()
        sizes = sorted(
            (
                p.stat().st_size
                for p in (
                    self.state / "tennis-lab-agents/parent-sessions/parents"
                ).iterdir()
            ),
            reverse=True,
        )
        return {"records": len(sizes), "total_bytes": sum(sizes), "max_bytes": sizes[0]}

    def _bench_task(self) -> dict[str, Any]:
        registry = json.loads(
            (self.state / "tennis-lab-agents/parent-sessions/registry.json").read_text()
        )
        task = registry["parents"]["o/r#1"]["tasks"][str(self.children[1]["wait"])]
        return {k: v for k, v in task.items() if k not in {"worktree", "branch"}}

    @staticmethod
    def _peer(
        index: int,
        size: int,
        status: str,
        tasks: int,
        reviews: int,
        runs: int,
        helpers: int,
        nodes: int,
        template: dict[str, Any],
        rng: random.Random,
    ) -> dict[str, Any]:
        lines = (
            "差分と受入テストの結果を確認し、次の操作を記録する。\n",
            "- [ ] `parent/state.py` の registry を読む前に lock を取る。\n",
            "worker の結果と PR の head を照合した。\n",
            "    python -m pytest tests/e2e/agents_ops -q  # 受入\n",
        )

        def text(size: int) -> str:
            """Instruction-like text whose JSON string body is about ``size`` bytes."""
            parts: list[str] = []
            used = 0
            while used < size:
                part = rng.choice(lines)
                parts.append(part)
                used += len(json.dumps(part, ensure_ascii=False).encode()) - 2
            return "".join(parts)

        tasks = max(tasks, 1)
        row: dict[str, Any] = {
            "session": f"bench-peer-{index}",
            "status": status,
            "generation": 1 + index % 4,
            "tasks": {},
            "reviews": [],
            "display_summary": text(60),
        }
        for t in range(tasks):
            child = str(6000 + index * 100 + t)
            task = copy.deepcopy(template)
            delegation = hashlib.md5(f"{index}-{t}".encode()).hexdigest()
            task.update(
                worktree=f"/bench/worktrees/peer-{index}-{t}",
                branch=f"codex/peer-{index}-{t}",
                delegation_id=delegation,
                title=text(40),
                worker_runs=[],
                worker_ended={
                    "delegation_id": delegation,
                    "result": "completed",
                    "recorded_at": "2026-11-01T00:00:00Z",
                },
                preflight_history=[],
            )
            if helpers and t == 0:
                task["helpers"] = {
                    f"helper-{h}": {
                        "delegation_id": delegation,
                        "worktree": f"/bench/worktrees/peer-{index}-h{h}",
                        "branch": f"codex/peer-{index}-h{h}",
                        "worker_runs": [],
                    }
                    for h in range(helpers)
                }
            row["tasks"][child] = task
        names = list(row["tasks"])
        for r in range(runs):
            task = row["tasks"][names[r % len(names)]]
            task["worker_runs"].append(
                {
                    "delegation_id": task["delegation_id"],
                    "run_dir": f"manual-runs/peer-{index}/{r}",
                    "kind": "initial" if r < len(names) else "resume",
                    "recorded_at": "2026-11-01T00:00:00Z",
                }
            )
        for r in range(reviews):
            row["reviews"].append(
                {
                    "request": {
                        "schema_version": 1,
                        "prs": [7000 + index * 20 + r],
                        "instruction": text(200),
                    },
                    "status": "completed",
                    "recorded_at": "2026-11-01T00:00:00Z",
                }
            )
        # Small history entries carry the JSON node count; one long text per
        # task carries the bytes, like saved preflight instructions do.
        histories = [row["tasks"][name]["preflight_history"] for name in names]
        position = 0
        while node_count(row) < nodes:
            histories[position % len(histories)].append(
                {
                    "turn": position,
                    "phase": "planning",
                    "accepted": True,
                    "note": text(24),
                }
            )
            position += 1
        current = len(
            json.dumps(row, ensure_ascii=False, indent=2, sort_keys=True).encode()
        )
        if size > current:
            per_task = (size - current) // len(names)
            for name in names:
                row["tasks"][name]["instruction_archive"] = text(per_task)
        return row

    def snapshot(self, name: str) -> None:
        shutil.copytree(self.state, self.seed / name / "state", symlinks=True)
        shutil.copy2(self.github_state, self.seed / name / "github.json")

    def restore(self, name: str) -> None:
        shutil.rmtree(self.state)
        shutil.copytree(self.seed / name / "state", self.state, symlinks=True)
        shutil.copy2(self.seed / name / "github.json", self.github_state)
        self.github_calls.write_text("")

    def clear_bytecode(self) -> None:
        for directory in [
            *(self.repo / ".agents/ops").rglob("__pycache__"),
            *(self.repo / "src").rglob("__pycache__"),
        ]:
            shutil.rmtree(directory)

    # ----- measured commands -------------------------------------------
    def argv(self, command: str, k: int) -> tuple[int, list[str]]:
        if command == "register":
            target = REGISTER_OFFSET + k
            return target, ["register", "--summary", f"計測親{target}"]
        if command == "delegate":
            return k, list(self.delegate_args(k, "delegate"))
        if command == "create-child":
            return k, [
                "create-child",
                "--spec",
                str(self.inputs / f"child-{k}-new.json"),
            ]
        if command == "receive-worker":
            return k, [
                "receive-worker",
                "--child",
                str(self.children[k]["wait"]),
                "--timeout",
                "0.5",
            ]
        if command == "review-request":
            return k, [
                "review-request", "--prs", str(PR_START + k),
                "--review-model", self.fixtures.REVIEW_FIXED_MODEL, "--review-effort", "xhigh",
                "--model-reason-file", str(self.inputs / "reason.md"),
                "--instruction-file", str(self.inputs / "instruction.md"),
                "--evidence-file", str(self.inputs / "evidence.md"),
                "--agent-exec", str(self.root / "reviewer"),
            ]  # fmt: skip
        if command == "merge-status":
            return k, ["merge-status"]
        return k, [command]

    def request_reviews(self) -> None:
        """Give every bench parent one requested progression for merge-status."""
        for k in range(1, self.parents + 1):
            target, args = self.argv("review-request", k)
            self.cli(target, *args)

    def batch(self, spec: Batch, runs: Path) -> list[dict[str, Any]]:
        # merge-status reads the progression that review-request leaves.
        self.restore("reviewed" if spec.command == "merge-status" else "base")
        if spec.cache == "cold":
            self.clear_bytecode()
        self.github.latency = spec.latency_ms / 1000
        self.github.take_counts()
        directory = self.root / "batches" / spec.label
        directory.mkdir(parents=True)
        profile = directory / "prof" if spec.profile else None
        if profile:
            profile.mkdir()
        before = pressure()
        processes = []
        for k in range(1, spec.concurrency + 1):
            target, args = self.argv(spec.command, k)
            metrics = directory / f"metrics-{k}.jsonl" if spec.metrics else None
            out = (directory / f"{k}.out").open("w")
            err = (directory / f"{k}.err").open("w")
            started = time.monotonic()
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-P",
                    "-m",
                    "parent",
                    "--repo",
                    "o/r",
                    "--parent",
                    str(target),
                    *args,
                ],
                cwd=self.repo,
                env=self.environment(
                    target, metrics=metrics, profile=profile, clock=spec.profile
                ),
                stdout=out,
                stderr=err,
                stdin=subprocess.DEVNULL,
            )
            processes.append((k, target, process, started, metrics, out, err))
        # One reaper per process records its own exit time; reaping in launch
        # order would charge an early finisher with a slower peer's wall time.
        # os.wait4(-1) is not used: it could reap the fake server's git children.
        reaped: dict[int, tuple[int, Any, float]] = {}

        def reap(pid: int) -> None:
            _, status, usage = os.wait4(pid, 0)
            reaped[pid] = (status, usage, time.monotonic())

        reapers = [
            threading.Thread(target=reap, args=(process.pid,))
            for _k, _target, process, *_ in processes
        ]
        for reaper in reapers:
            reaper.start()
        for reaper in reapers:
            reaper.join()
        rows = []
        for k, _target, process, started, metrics, out, err in processes:
            status, usage, ended = reaped[process.pid]
            wall = ended - started
            process.returncode = os.waitstatus_to_exitcode(status)
            out.close()
            err.close()
            metric = None
            if metrics is not None and metrics.exists():
                lines = [json.loads(line) for line in metrics.read_text().splitlines()]
                matching = [row for row in lines if row.get("command") == spec.command]
                metric = matching[-1] if matching else None
            expected = EXPECTED_EXIT.get(spec.command, 0)
            rows.append(
                {
                    "revision": self.revision,
                    "command": spec.command,
                    "concurrency": spec.concurrency,
                    "latency_ms": spec.latency_ms,
                    "cache": spec.cache,
                    "repeat": spec.repeat,
                    "metrics_enabled": spec.metrics,
                    "overhead": spec.overhead,
                    "profiled": spec.profile is not None,
                    "profile_clock": spec.profile,
                    "parent_slot": k,
                    "pid": process.pid,
                    "exit_code": process.returncode,
                    "error": process.returncode != expected,
                    "stderr_tail": (directory / f"{k}.err").read_text()[-600:]
                    if process.returncode != expected
                    else "",
                    "wall_seconds": wall,
                    "user_seconds": usage.ru_utime,
                    "system_seconds": usage.ru_stime,
                    "cpu_seconds": usage.ru_utime + usage.ru_stime,
                    "wait4_maxrss_kib": usage.ru_maxrss,
                    "wait4_minflt": usage.ru_minflt,
                    "metrics": metric,
                }
            )
        after = pressure()
        counts = self.github.take_counts()
        for row in rows:
            row["batch_github_responses"] = dict(counts)
            row["pressure_start"], row["pressure_end"] = before, after
        with runs.open("a") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        if profile:
            pids = {row["pid"] for row in rows}
            for path in profile.iterdir():
                if int(path.stem) not in pids:
                    path.unlink()
        return rows


def condition(value: str) -> tuple[int, int, str, int]:
    """CONCURRENCY:LATENCY_MS:CACHE:REPEATS, e.g. 5:50:warm:3."""
    concurrency, latency, cache, repeats = value.split(":")
    if cache not in {"cold", "warm"}:
        raise argparse.ArgumentTypeError(f"unknown cache mode {cache!r}")
    return int(concurrency), int(latency), cache, int(repeats)


def conditions(args: argparse.Namespace) -> list[tuple[int, int, str, int]]:
    """Explicit --condition entries, else the full cross product."""
    if args.condition:
        return list(args.condition)
    return [
        (concurrency, latency, cache, 1 if cache == "cold" else args.repeats)
        for latency in args.latency_ms
        for concurrency in args.concurrency
        for cache in args.cache
    ]


def batches(args: argparse.Namespace) -> Iterable[Batch]:
    for concurrency, latency, cache, repeats in conditions(args):
        for command in args.commands:
            for repeat in range(repeats):
                yield Batch(command, concurrency, latency, cache, repeat)
    if args.no_metrics_repeats:
        for command in args.commands:
            for repeat in range(args.no_metrics_repeats):
                for metrics in (True, False):
                    yield Batch(
                        command, 1, 0, "warm", repeat, metrics=metrics, overhead=True
                    )
    if args.profile_concurrency:
        for clock in args.profile_clocks:
            for command in args.profile_commands or args.commands:
                yield Batch(
                    command,
                    args.profile_concurrency,
                    args.profile_latency_ms,
                    "warm",
                    0,
                    profile=clock,
                )


ROW_KEYS = (
    "revision",
    "command",
    "concurrency",
    "latency_ms",
    "cache",
    "repeat",
    "metrics_enabled",
    "overhead",
    "profile_clock",
    "parent_slot",
    "exit_code",
    "error",
    "wall_seconds",
    "cpu_seconds",
    "wait4_maxrss_kib",
    "wait4_minflt",
)


def _round(value: Any) -> Any:
    return round(value, 6) if isinstance(value, float) else value


def compact(row: dict[str, Any]) -> dict[str, Any]:
    """The fields every summary is computed from; saved as rows.jsonl.

    ``wall_seconds`` (Popen to wait4) and ``cpu_seconds`` (wait4: the process
    and the children it reaped) are the only process clocks the tables use.
    """
    result = {key: _round(row[key]) for key in ROW_KEYS}
    metric = row["metrics"]
    if metric is None:
        result["metrics"] = None
        return result
    compacted: dict[str, Any] = {
        "schema_version": metric.get("schema_version", 1),
        "github_requests": metric.get("github_requests", 0),
        "github_get_304": metric.get("github_get_304", 0),
        "lock_wait_seconds": _round(metric.get("lock_wait_seconds", 0.0)),
    }
    if compacted["schema_version"] >= 2:
        own = metric["resources"]["self"]
        files = metric["files"]
        compacted.update(
            self_cpu_seconds=_round(own["user_seconds"] + own["system_seconds"]),
            startup_cpu_seconds=_round(metric["startup_cpu_seconds"] or 0.0),
            unattributed_cpu_seconds=_round(metric["unattributed_cpu_seconds"]),
            components_cpu={
                name: _round(value["cpu_seconds"])
                for name, value in sorted(metric["components"].items())
            },
            registry_child_cpu_seconds=_round(
                metric.get("subprocesses", {})
                .get("tl-registry", {})
                .get("children_cpu_seconds", 0.0)
            ),
            registry_reads=metric["components"]
            .get("registry.read", {})
            .get("count", 0),
            registry_bytes=sum(
                f["bytes"] for k, f in files.items() if k.startswith("registry")
            ),
            progression_reads=files.get("progression_state", {}).get("count", 0),
            locks={
                kind: [
                    value["acquisitions"],
                    _round(value["wait_seconds"]),
                    _round(value["hold_seconds"]),
                ]
                for kind, value in sorted(metric["locks"].items())
            },
        )
    result["metrics"] = compacted
    return result


def summarize_wall_metrics(path: Path) -> dict[str, Any]:
    """Summarize one raw PARENT_METRICS_FILE or one benchmark condition."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    conditions = set()
    commands = {"create-child", "review-preflight", "review-request"}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        command = row["command"]
        if command not in commands:
            continue
        metrics = row.get("metrics", row)
        if metrics is None or "wall_breakdown_seconds" not in metrics:
            raise ValueError(f"{path.name}: {command} is missing the wall breakdown")
        if "metrics" in row:
            conditions.add(
                (
                    row["revision"],
                    row["concurrency"],
                    row["latency_ms"],
                    row["cache"],
                    row["overhead"],
                    row["profile_clock"],
                )
            )
        grouped[command].append(metrics)
    if len(conditions) > 1:
        raise ValueError(f"{path.name}: provide one benchmark condition per file")
    if not grouped:
        raise ValueError(f"{path.name}: no create-child or review measurements")
    summary = {}
    for command, rows in sorted(grouped.items()):
        successful = [row for row in rows if row["exit_code"] == 0]
        summary[command] = {
            "successes": len(successful),
            "other_exits": len(rows) - len(successful),
            "elapsed_p50": _round(
                percentile([row["elapsed_seconds"] for row in successful], 0.5)
            ),
            "github_requests_p50": percentile(
                [row["github_requests"] for row in successful], 0.5
            ),
            "wall_breakdown_p50": {
                section: _round(
                    percentile(
                        [row["wall_breakdown_seconds"][section] for row in successful],
                        0.5,
                    )
                )
                for section in ("github", "lock_wait", "publication", "local")
            },
        }
    return summary


# Component groups of the CPU tables; a process's groups sum to its wait4 CPU.
GROUPS = (
    "registry",
    "github",
    "import",
    "subprocess",
    "other_sections",
    "interpreter_startup",
    "unattributed",
    "children_and_exit",
)


def component_group(name: str) -> str:
    if name.startswith("registry.") or name == "state.serialize":
        return "registry"
    if name.startswith("github."):
        return "github"
    if name == "import":
        return "import"
    if name.startswith("subprocess."):
        return "subprocess"
    return "other_sections"


def groups_of(row: dict[str, Any]) -> dict[str, float]:
    """wait4 CPU of one v2 row split into GROUPS.

    ``unattributed`` is the process's own CPU (when it wrote the row) outside
    named sections and startup; ``children_and_exit`` is the rest of the wait4
    CPU: reaped children and the interpreter's exit after the row.
    """
    metric = row["metrics"]
    groups = dict.fromkeys(GROUPS, 0.0)
    for name, cpu in metric["components_cpu"].items():
        groups[component_group(name)] += cpu
    groups["interpreter_startup"] = metric["startup_cpu_seconds"]
    groups["unattributed"] = metric["unattributed_cpu_seconds"]
    native = metric.get("registry_child_cpu_seconds", 0.0)
    groups["registry"] += native
    groups["children_and_exit"] = (
        row["cpu_seconds"] - metric["self_cpu_seconds"] - native
    )
    return {name: _round(value) for name, value in groups.items()}


def at_rank(rows: list[dict[str, Any]], q: float) -> dict[str, Any]:
    """The row at the nearest rank of ``q`` by wait4 CPU."""
    ranked = sorted(rows, key=lambda r: r["cpu_seconds"])
    return ranked[round(q * (len(ranked) - 1))]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-condition summary of compact rows; profiled batches are excluded.

    Percentiles interpolate linearly. The overhead check (metrics on and off)
    is its own group even where an explicit condition has the same settings.
    """
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["profile_clock"] is not None:
            continue
        key = (
            row["revision"],
            row["command"],
            row["concurrency"],
            row["latency_ms"],
            row["cache"],
            row["overhead"],
            row["metrics_enabled"],
        )
        groups[key].append(row)
    result = []
    for key, members in sorted(groups.items()):
        revision, command, concurrency, latency, cache, overhead, enabled = key
        ok = [r for r in members if not r["error"]]
        entry: dict[str, Any] = {
            "revision": revision,
            "command": command,
            "concurrency": concurrency,
            "latency_ms": latency,
            "cache": cache,
            "overhead": overhead,
            "metrics_enabled": enabled,
            "processes": len(members),
            "errors": len(members) - len(ok),
            "wall_p50": percentile([r["wall_seconds"] for r in ok], 0.5),
            "wall_p95": percentile([r["wall_seconds"] for r in ok], 0.95),
            "cpu_p50": percentile([r["cpu_seconds"] for r in ok], 0.5),
            "cpu_p95": percentile([r["cpu_seconds"] for r in ok], 0.95),
            "rss_mib_p95": percentile([r["wait4_maxrss_kib"] / 1024 for r in ok], 0.95),
            "minflt_p50": percentile([r["wait4_minflt"] for r in ok], 0.5),
        }
        metrics = [r["metrics"] for r in ok if r["metrics"]]
        if metrics:
            entry["github_requests_p50"] = percentile(
                [m["github_requests"] for m in metrics], 0.5
            )
            entry["github_get_304_p50"] = percentile(
                [m["github_get_304"] for m in metrics], 0.5
            )
            entry["lock_wait_p95"] = percentile(
                [m["lock_wait_seconds"] for m in metrics], 0.95
            )
        v2 = [r for r in ok if r["metrics"] and r["metrics"]["schema_version"] >= 2]
        if v2:
            for field in ("registry_reads", "registry_bytes", "progression_reads"):
                entry[f"{field}_p50"] = percentile(
                    [r["metrics"][field] for r in v2], 0.5
                )
            kinds = sorted({kind for r in v2 for kind in r["metrics"]["locks"]})
            entry["locks"] = {
                kind: {
                    name: percentile(
                        [r["metrics"]["locks"].get(kind, [0, 0.0, 0.0])[i] for r in v2],
                        q,
                    )
                    for name, i, q in (
                        ("acquisitions_p50", 0, 0.5),
                        ("wait_p95", 1, 0.95),
                        ("hold_p95", 2, 0.95),
                    )
                }
                for kind in kinds
            }
            p95 = at_rank(v2, 0.95)
            entry["at_cpu_p95"] = {
                "cpu_seconds": p95["cpu_seconds"],
                "wall_seconds": p95["wall_seconds"],
                "groups": groups_of(p95),
            }
            mean: Counter[str] = Counter()
            for r in v2:
                mean.update(groups_of(r))
            entry["groups_mean"] = {k: _round(mean[k] / len(v2)) for k in GROUPS}
        result.append(entry)
    return {"conditions": result}


def driver_info() -> dict[str, Any]:
    """This driver file's hash and whether it is the one committed at ROOT HEAD."""
    path = Path(__file__).resolve()
    relative = path.relative_to(ROOT).as_posix()
    content = path.read_bytes()
    committed = subprocess.run(
        ["git", "show", f"HEAD:{relative}"], cwd=ROOT, capture_output=True, check=False
    )
    return {
        "path": relative,
        "sha256": hashlib.sha256(content).hexdigest(),
        "revision": git(ROOT, "rev-parse", "HEAD"),
        "committed": committed.returncode == 0 and committed.stdout == content,
    }


def _cells(values: Iterable[Any]) -> str:
    return "| " + " | ".join(str(v) for v in values) + " |"


def _seconds(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}"


def report(summary: dict[str, Any]) -> str:
    """Markdown tables of one summary, as quoted in the knowledge node."""
    lines = []
    measured = [c for c in summary["conditions"] if not c["overhead"]]
    keys = sorted(
        {
            (c["revision"], c["concurrency"], c["latency_ms"], c["cache"])
            for c in measured
        },
        key=lambda k: (k[0], k[3] != "warm", k[1], k[2]),
    )
    for revision, concurrency, latency, cache in keys:
        rows = [
            c
            for c in measured
            if (c["revision"], c["concurrency"], c["latency_ms"], c["cache"])
            == (revision, concurrency, latency, cache)
        ]
        lines += [
            f"### {revision[:9]} c{concurrency} l{latency} {cache}",
            "",
            _cells(
                (
                    "command",
                    "processes",
                    "errors",
                    "CPU p50 / p95 (s)",
                    "wall p50 / p95 (s)",
                    "GitHub requests p50",
                    "registry reads p50",
                    "lock wait p95 (s)",
                )
            ),
            _cells(["---"] * 8),
        ]
        for c in sorted(rows, key=lambda c: COMMANDS.index(c["command"])):
            lines.append(
                _cells(
                    (
                        c["command"],
                        c["processes"],
                        c["errors"],
                        f"{_seconds(c['cpu_p50'])} / {_seconds(c['cpu_p95'])}",
                        f"{_seconds(c['wall_p50'])} / {_seconds(c['wall_p95'])}",
                        _seconds(c.get("github_requests_p50")).removesuffix(".00"),
                        _seconds(c.get("registry_reads_p50")).removesuffix(".00"),
                        _seconds(c.get("lock_wait_p95")),
                    )
                )
            )
        with_groups = [c for c in rows if "at_cpu_p95" in c]
        if with_groups:
            ordered = sorted(with_groups, key=lambda c: COMMANDS.index(c["command"]))
            lines += [
                "",
                "CPU of the process at the p95 rank, by component (s, share):",
                "",
                _cells(("component", *(c["command"] for c in ordered))),
                _cells(["---"] * (len(ordered) + 1)),
            ]
            for group in (*GROUPS, "total"):
                cells = []
                for c in ordered:
                    total = c["at_cpu_p95"]["cpu_seconds"]
                    value = (
                        total if group == "total" else c["at_cpu_p95"]["groups"][group]
                    )
                    cells.append(
                        f"{value:.2f}"
                        if group == "total"
                        else f"{value:.2f} ({value / total:.0%})"
                    )
                lines.append(_cells((group, *cells)))
        lines.append("")
    for revision in sorted({c["revision"] for c in summary["conditions"]}):
        overhead = [
            c
            for c in summary["conditions"]
            if c["overhead"] and c["revision"] == revision
        ]
        if not overhead:
            continue
        lines += [
            f"### {revision[:9]} metrics on/off (c1 l0 warm)",
            "",
            _cells(
                (
                    "command",
                    "off CPU p50",
                    "on CPU p50",
                    "difference",
                    "ratio",
                    "minor faults p50 off / on",
                )
            ),
            _cells(["---"] * 6),
        ]
        for command in COMMANDS:
            pair = {
                c["metrics_enabled"]: c for c in overhead if c["command"] == command
            }
            if set(pair) != {True, False}:
                continue
            off, on = pair[False]["cpu_p50"], pair[True]["cpu_p50"]
            faults = pair[False]["minflt_p50"], pair[True]["minflt_p50"]
            lines.append(
                _cells(
                    (
                        command,
                        f"{off:.3f}",
                        f"{on:.3f}",
                        f"{on - off:+.3f}",
                        f"{on / off - 1:+.1%}",
                        f"{faults[0]:.0f} / {faults[1]:.0f}",
                    )
                )
            )
        lines.append("")
    return "\n".join(lines)


def short_label(label: str) -> str:
    """Function label relative to .agents/ops or the standard library."""
    for marker in ("/.agents/ops/", "/lib/python3.11/"):
        if marker in label:
            return (
                marker.strip("/").removeprefix("lib/") + "/" + label.split(marker, 1)[1]
            )
    return label


def _own_group(label: str) -> str | None:
    name = label.rpartition("(")[2]
    if (
        label.startswith("~:0(")
        or name.startswith("<")
        and "comp>" in name
        or name in {"<genexpr>)", "<lambda>)"}
    ):
        group = next(
            (g for g, needles in PROFILE_GROUPS if any(n in label for n in needles)),
            None,
        )
        return group if group in {"import", "sqlite", "subprocess"} else None
    group = next(
        (g for g, needles in PROFILE_GROUPS if any(n in label for n in needles)), None
    )
    if group:
        return group
    if "/.agents/ops/" in label:
        package = (
            label.split("/.agents/ops/", 1)[1].split("/", 1)[0].removesuffix(".py")
        )
        return f"ops.{package}"
    return "python.other"


def profile_groups(
    stats: pstats.Stats,
) -> tuple[dict[str, float], list[dict[str, Any]], list[dict[str, Any]]]:
    table = stats.stats  # type: ignore[attr-defined]
    labels = {key: f"{key[0]}:{key[1]}({key[2]})" for key in table}
    resolved: dict[Any, str] = {}

    def group_of(key: Any, depth: int = 0) -> str:
        """A function's own group, or that of the caller that spent the most in it."""
        if key in resolved:
            return resolved[key]
        own = _own_group(labels.get(key, f"{key[0]}:{key[1]}({key[2]})"))
        if own is None:
            callers = table.get(key, (0, 0, 0, 0, {}))[4]
            if not callers or depth > 20:
                own = "python.other"
            else:
                top = max(callers, key=lambda c: callers[c][3])
                own = group_of(top, depth + 1)
        resolved[key] = own
        return own

    groups: Counter[str] = Counter()
    rows = []
    for key, (_, calls, tottime, cumtime, callers) in table.items():
        label = labels[key]
        if _own_group(label) is None and callers:
            # Split a builtin's or comprehension's own time over its callers.
            for caller, (_, _, spent, _) in callers.items():
                groups[group_of(caller)] += spent
            group = group_of(key)
        else:
            group = group_of(key)
            groups[group] += tottime
        rows.append(
            {
                "function": short_label(label),
                "calls": calls,
                "tottime": tottime,
                "cumtime": cumtime,
                "group": group,
            }
        )
    top_self = sorted(rows, key=lambda r: -r["tottime"])[:40]
    top_ops = sorted(
        (r for r in rows if r["function"].startswith("agents/ops/")),
        key=lambda r: -r["cumtime"],
    )[:40]
    return dict(groups), top_self, top_ops


def summarize_profiles(root: Path) -> dict[str, Any]:
    result = {}
    for directory in sorted((root / "batches").glob("*-prof-*")):
        files = sorted((directory / "prof").glob("*.prof"))
        if not files:
            continue
        stats = pstats.Stats(*map(str, files))
        groups, top, top_ops = profile_groups(stats)
        total = sum(groups.values())
        result[directory.name] = {
            # cpu: main-thread CPU (time.thread_time); wall: time.perf_counter.
            "clock": directory.name.split("-prof-", 1)[1].split("-", 1)[0],
            "processes": len(files),
            "total_tottime": total,
            "groups": {
                k: {"seconds": v, "share": v / total}
                for k, v in sorted(groups.items(), key=lambda i: -i[1])
            },
            "top_functions": top,
            "top_ops_cumulative": top_ops,
        }
    return result


def primitives(bench: Bench) -> dict[str, Any]:
    """Pure-stdlib cost of the registry primitives on the seeded state."""
    directory = bench.seed / "base/state/tennis-lab-agents/parent-sessions/parents"
    paths = sorted(directory.iterdir())

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        if len(pairs) != len({key for key, _ in pairs}):
            raise ValueError("duplicate keys in parent-session state")
        return dict(pairs)

    def best(operation: Callable[[], Any]) -> tuple[float, Any]:
        minimum = float("inf")
        result = None
        for _ in range(5):
            started = time.process_time()
            value = operation()
            minimum = min(minimum, time.process_time() - started)
            result = value
        return minimum, result

    read, buffers = best(lambda: [path.read_bytes() for path in paths])
    utf8, texts = best(lambda: [data.decode() for data in buffers])
    parse, values = best(
        lambda: [json.loads(text, object_pairs_hook=unique) for text in texts]
    )
    clone, copied = best(lambda: copy.deepcopy(values))
    compare, equal = best(lambda: copied == values)
    assert equal
    largest = values[max(range(len(buffers)), key=lambda i: len(buffers[i]))]
    serialize, encoded = best(
        lambda: json.dumps(largest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    return {
        "read_all_seconds": read,
        "utf8_all_seconds": utf8,
        "parse_all_seconds": parse,
        "clone_all_seconds": clone,
        "compare_all_seconds": compare,
        "serialize_largest_seconds": serialize,
        "largest_bytes": len(encoded.encode()),
        "total_bytes": sum(map(len, buffers)),
        "records": len(values),
    }


def registry_ipc(bench: Bench) -> dict[str, Any]:
    """Measure the same pipe framing and JSON decoding as the adapter."""
    binary = str(bench.args.registry_binary.resolve())

    def request(child: subprocess.Popen[bytes], op: str, **fields: str) -> int:
        assert child.stdin is not None and child.stdout is not None
        child.stdin.write(
            json.dumps({"op": op, **fields}, separators=(",", ":")).encode() + b"\n"
        )
        child.stdin.flush()
        line = child.stdout.readline()
        assert "result" in json.loads(line)
        return len(line)

    wall, cpu = [], []
    for _ in range(15):
        started, started_cpu = time.perf_counter(), time.process_time()
        with subprocess.Popen(
            [binary],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            start_new_session=True,
        ) as child:
            request(child, "load")
        assert child.returncode == 0
        wall.append(time.perf_counter() - started)
        cpu.append(time.process_time() - started_cpu)
    result: dict[str, Any] = {
        "start_empty_load_exit": {
            "wall_p50": percentile(wall, 0.5),
            "python_cpu_p50": percentile(cpu, 0.5),
        }
    }

    directory = bench.seed / "base/state/tennis-lab-agents/parent-sessions"
    index = json.loads((directory / "registry.json").read_bytes())
    paths = {
        key: directory
        / "parents"
        / (
            hashlib.sha256(json.dumps(key, ensure_ascii=False).encode()).hexdigest()
            + ".json"
        )
        for key in index["parents"]
    }
    largest = max(paths, key=lambda key: paths[key].stat().st_size)
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with subprocess.Popen(
            [binary, "--root-fd", str(fd)],
            pass_fds=(fd,),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            start_new_session=True,
        ) as child:
            request(child, "load")
            for name, key in (("typical", "o/r#1"), ("largest", largest)):
                size = request(child, "get", key=key)  # Warm the parsed cache.
                wall, cpu = [], []
                for _ in range(15):
                    started, started_cpu = time.perf_counter(), time.process_time()
                    request(child, "get", key=key)
                    wall.append(time.perf_counter() - started)
                    cpu.append(time.process_time() - started_cpu)
                result[name] = {
                    "response_bytes": size,
                    "wall_p50": percentile(wall, 0.5),
                    "python_cpu_p50": percentile(cpu, 0.5),
                }
        assert child.returncode == 0
    finally:
        os.close(fd)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkout", type=Path)
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--registry-binary",
        type=Path,
        help="release tl-registry built from the measured revision",
    )
    parser.add_argument(
        "--commands", type=lambda v: v.split(","), default=list(COMMANDS)
    )
    parser.add_argument(
        "--concurrency",
        type=lambda v: [int(x) for x in v.split(",")],
        default=[1, 5, 10],
    )
    parser.add_argument(
        "--latency-ms",
        type=lambda v: [int(x) for x in v.split(",")],
        default=[0, 50, 200],
    )
    parser.add_argument(
        "--cache", type=lambda v: v.split(","), default=["cold", "warm"]
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--state-scale", type=float, default=1.0)
    parser.add_argument(
        "--unrelated-issues",
        type=int,
        default=0,
        help="extra closed GitHub issues, to exercise create-child pagination",
    )
    parser.add_argument(
        "--no-metrics-repeats",
        type=int,
        default=0,
        help="overhead check: concurrency 1, latency 0, with and without PARENT_METRICS_FILE",
    )
    parser.add_argument(
        "--condition",
        action="append",
        type=condition,
        help="CONCURRENCY:LATENCY_MS:cold|warm:REPEATS; replaces the cross product",
    )
    parser.add_argument("--profile-concurrency", type=int, default=0)
    parser.add_argument("--profile-latency-ms", type=int, default=50)
    parser.add_argument(
        "--profile-commands",
        type=lambda v: v.split(","),
        default=[],
        help="commands of the cProfile batches (default: --commands)",
    )
    parser.add_argument(
        "--profile-clocks",
        type=lambda v: v.split(","),
        default=["cpu", "wall"],
        help="cpu (main-thread CPU, for component shares) and/or wall",
    )
    parser.add_argument(
        "--summarize",
        type=Path,
        nargs="+",
        metavar="ROWS",
        help="print the conditions of saved rows.jsonl files and exit",
    )
    parser.add_argument(
        "--report",
        type=Path,
        metavar="SUMMARY",
        help="print the markdown tables of a summary.json and exit",
    )
    parser.add_argument(
        "--wall-metrics",
        type=Path,
        nargs="+",
        metavar="JSONL",
        help="summarize command wall times from raw parent metrics or benchmark runs",
    )
    args = parser.parse_args()
    if args.wall_metrics:
        try:
            summaries = [
                {"file": path.name, "commands": summarize_wall_metrics(path)}
                for path in args.wall_metrics
            ]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(str(exc))
        print(json.dumps(summaries, ensure_ascii=False, indent=2))
        return
    if args.summarize or args.report:
        if args.summarize:
            rows = [
                json.loads(line)
                for path in args.summarize
                for line in path.read_text().splitlines()
            ]
            print(json.dumps(summarize(rows), ensure_ascii=False, indent=2))
        else:
            print(report(json.loads(args.report.read_text())))
        return
    if args.checkout is None or args.output is None:
        parser.error("measuring needs --checkout and --output")
    if args.unrelated_issues < 0:
        parser.error("--unrelated-issues must be nonnegative")
    unknown = set(args.commands + args.profile_commands) - set(COMMANDS)
    if unknown or not set(args.cache) <= {"cold", "warm"}:
        parser.error(f"unknown commands or cache modes: {sorted(unknown)} {args.cache}")
    if not set(args.profile_clocks) <= {"cpu", "wall"} or not args.profile_clocks:
        parser.error(f"profile clocks are cpu and/or wall: {args.profile_clocks}")
    args.largest = max([c[0] for c in conditions(args)] + [args.profile_concurrency, 1])
    if args.largest > BENCH_PARENTS:
        parser.error(f"concurrency is at most {BENCH_PARENTS}")
    args.checkout = args.checkout.resolve()
    args.output = args.output.resolve()
    driver = driver_info()
    bench = Bench(args)
    bench.prepare()
    started = pressure()
    with bench.FakeGitHub(
        bench.fixtures.FAKE_GH,
        state=bench.github_state,
        calls=bench.github_calls,
        lock=bench.github_lock,
        repository=bench.repo,
    ) as github:
        bench.github = github
        bench.setup_parents()
        state = bench.add_peers()
        bench.snapshot("base")
        if "merge-status" in args.commands:
            bench.request_reviews()
            bench.snapshot("reviewed")
        runs = bench.root / "runs.jsonl"
        for spec in batches(args):
            bench.batch(spec, runs)
    rows = [json.loads(line) for line in runs.read_text().splitlines()]
    compacted = bench.root / "rows.jsonl"
    compacted.write_text(
        "".join(
            json.dumps(compact(r), ensure_ascii=False, separators=(",", ":")) + "\n"
            for r in rows
        )
    )
    summary = {
        "revision": bench.revision,
        "driver": driver,
        "state": state,
        "pressure_start": started,
        "pressure_end": pressure(),
        "cpus": os.cpu_count(),
        "python": sys.version.split()[0],
        "primitives": primitives(bench),
        # Recomputed from rows.jsonl as saved: --summarize gives the same.
        **summarize([json.loads(line) for line in compacted.read_text().splitlines()]),
    }
    if args.registry_binary is not None:
        summary["registry_ipc"] = registry_ipc(bench)
    (bench.root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    (bench.root / "profile.json").write_text(
        json.dumps(summarize_profiles(bench.root), ensure_ascii=False, indent=2)
    )
    errors = [r for r in rows if r["error"]]
    print(
        json.dumps(
            {
                "output": str(bench.root),
                "processes": len(rows),
                "errors": len(errors),
                "state": state,
            }
        )
    )


if __name__ == "__main__":
    main()
