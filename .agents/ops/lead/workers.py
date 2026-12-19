"""tl lead worker: start, continue, read and stop the Codex workers of one issue.

A worker is one common-runner session (``lib/agent_exec.sh``) with a name. Its
turns are runner run directories under the issue's local records, and
``worker.json`` lists them. ``start`` and ``send`` wait for the runner to end;
the lead runs them in the background and reads the printed summary. Nothing
here publishes: no pull request, log upload or registry entry.

A write worker gets its own worktree and branch from a base commit. ``start``
records the worker before it creates the worktree, so an interrupted start is
retried by running the same ``start`` again: a worker whose turns never
returned a session (refused, capacity-blocked, failed at startup) keeps its
worktree and starts a fresh session in the next turn directory.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

RUNNER_ENTRY = "agent-runtime"
PREVIEW_CHARS = 2000
# Checking out the whole repository is proportional to its file count (see
# parent/snapshot.py CHECKOUT_TIMEOUT for the measured case).
CHECKOUT_TIMEOUT = 900
PREAMBLE = Path(__file__).with_name("worker_preamble.md")
# Where a worker runs: its own worktree (write), or the lead's worktree.
PLACES = ("isolated", "in-place", "read-only")


def register(subparsers: argparse._SubParsersAction) -> None:
    worker = subparsers.add_parser(
        "worker",
        help="Codex ワーカーの起動・継続・結果・停止・一覧",
        description="Codex ワーカーを共通ランナーで動かす。start/send は終了まで待つ"
        "（Bash の run_in_background で呼ぶ）。",
    )
    actions = worker.add_subparsers(
        dest="worker_command", required=True, metavar="ACTION"
    )

    start = actions.add_parser(
        "start",
        help="新しいワーカーの最初のターン",
        description="既定は専用 worktree（<main>/.claude/worktrees/lead-<N>-<NAME>、"
        "branch lead/<N>/<NAME>）で書き込む。",
    )
    _identity(start)
    start.add_argument("--prompt-file", type=Path, required=True)
    start.add_argument("--model", help="ランナーへそのまま渡す（検査はランナー）")
    start.add_argument("--effort", help="ランナーへそのまま渡す（検査はランナー）")
    place = start.add_mutually_exclusive_group()
    place.add_argument(
        "--read-only", action="store_true", help="リードの worktree で読み取りだけ"
    )
    place.add_argument(
        "--in-place", action="store_true", help="リードの worktree でそのまま書き込む"
    )
    start.add_argument("--base", help="専用 worktree の起点（既定: リードの HEAD）")
    start.add_argument("--timeout", type=float, help="ターンの上限秒数")
    start.set_defaults(handler=start_worker)

    send = actions.add_parser("send", help="直前のターンから同じ session を継続する")
    _identity(send)
    send.add_argument("--prompt-file", type=Path, required=True)
    send.add_argument("--timeout", type=float, help="ターンの上限秒数")
    send.set_defaults(handler=send_worker)

    result = actions.add_parser("result", help="最後のターンの要約（読み取りだけ）")
    _identity(result)
    result.set_defaults(handler=worker_result)

    stop = actions.add_parser("stop", help="実行中のターンを止める")
    _identity(stop)
    stop.set_defaults(handler=stop_worker)

    listing = actions.add_parser(
        "list", help="この Issue のワーカー一覧（読み取りだけ）"
    )
    listing.add_argument("--issue", type=int, required=True)
    listing.set_defaults(handler=list_workers)


def _identity(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--issue", type=int, required=True)
    parser.add_argument("--name", required=True, help="[a-z0-9][a-z0-9-]{0,39}")


# --- storage-tier initialization (the one step tests replace) ---------------


def prepare_worktree(main: Path, tree: Path) -> None:
    """Apply the repository's worktree initialization (AGENTS.md, storage tier).

    The same entry and arguments as the parent's worker setup
    (``parent/manual_workers.py``), pinned to the code that launched this CLI.
    """
    from runtime.context import child_command

    from .records import LeadError

    done = child_command(
        "storage-tier", "--repo", str(main), "prepare-worktree", str(tree)
    ).run(check=False, capture_output=True, text=True)
    if done.returncode:
        raise LeadError(
            "prepare_failed",
            f"storage-tier prepare-worktree exited {done.returncode}: "
            f"{(done.stderr or done.stdout).strip()[-2000:]}",
            "原因を直してから同じ `tl lead worker start` を再実行する"
            "（作成済みの worktree をそのまま使い、初期化からやり直す）。",
        )


# --- handlers ----------------------------------------------------------------


def start_worker(args: argparse.Namespace) -> dict[str, Any]:
    context = _context(args)
    with _turn_lock(context, args):
        return _start(args, context)


def _start(args: argparse.Namespace, context: dict[str, Any]) -> dict[str, Any]:
    from . import records
    from .records import LeadError

    prompt = _prompt(args.prompt_file)
    place = (
        "read-only" if args.read_only else "in-place" if args.in_place else "isolated"
    )
    if place != "isolated" and args.base is not None:
        raise LeadError(
            "base_requires_isolated",
            "--base applies only to a worker in its own worktree",
            "--read-only / --in-place ではリードの worktree をそのまま使う。--base を外す。",
        )
    path = context["dir"] / "worker.json"
    if path.exists():
        worker = records.read_json(path)
        _check_restart(worker, place, args, context)
    else:
        worker = _new_worker(args, context, place)
        records.write_json(path, worker)
    if place == "isolated":
        _materialize(worker, path, context)
    number = len(worker["turns"]) + 1
    text = _start_prompt(worker, prompt)
    runner_args = [
        *_session_args(worker, context),
        "--prompt-file",
        "-",
        "--run-dir",
        str(_turn_dir(context, number)),
    ]
    if args.model is not None:
        runner_args += ["--model", args.model]
    if args.effort is not None:
        runner_args += ["--effort", args.effort]
    return _run_turn(worker, path, context, number, "start", runner_args, text, args)


def send_worker(args: argparse.Namespace) -> dict[str, Any]:
    context = _context(args)
    with _turn_lock(context, args):
        return _send(args, context)


def _send(args: argparse.Namespace, context: dict[str, Any]) -> dict[str, Any]:
    from .records import LeadError

    prompt = _prompt(args.prompt_file)
    path = context["dir"] / "worker.json"
    worker = _load(path, args)
    _require_same_branch(worker, args)
    if not _has_session(worker):
        raise LeadError(
            "no_session",
            f"worker {args.name!r} has no turn that returned a resumable session",
            f"同じ `tl lead worker start --issue {args.issue} --name {args.name} ...` "
            "を再実行して新しい session を始める。",
        )
    previous = _latest_run(worker)
    number = len(worker["turns"]) + 1
    runner_args = [
        "resume",
        "--resume-from",
        str(previous),
        *_session_args(worker, context),
        "--prompt-file",
        "-",
        "--run-dir",
        str(_turn_dir(context, number)),
    ]
    return _run_turn(worker, path, context, number, "send", runner_args, prompt, args)


def worker_result(args: argparse.Namespace) -> dict[str, Any]:
    context = _context(args)
    worker = _load(context["dir"] / "worker.json", args)
    if not worker["turns"]:
        return {
            "status": "not_started",
            "worker": worker["name"],
            "turn": None,
            "worktree": worker["worktree"],
            "branch": worker["branch"],
            "next": f"`tl lead worker start --issue {args.issue} --name {args.name} ...`"
            " を再実行して最初のターンを始める。",
        }
    turn = worker["turns"][-1]
    return _summary(worker, turn, _runner_record(Path(turn["run_dir"])), args)


def stop_worker(args: argparse.Namespace) -> dict[str, Any]:
    from runtime.context import child_command

    from .records import LeadError

    context = _context(args)
    worker = _load(context["dir"] / "worker.json", args)
    if not worker["turns"]:
        raise LeadError("not_started", f"worker {args.name!r} has no turn to stop")
    turn = worker["turns"][-1]
    done = child_command(RUNNER_ENTRY, "stop", "--run-dir", turn["run_dir"]).run(
        check=False, capture_output=True, text=True
    )
    if done.returncode:
        raise LeadError(
            "stop_failed",
            _runner_message(done),
            f"`tl agent-runtime status --run-dir {turn['run_dir']}` で runner と CLI の"
            "生存を確かめ、残っているプロセスを照合する。",
        )
    summary = _summary(worker, turn, _runner_record(Path(turn["run_dir"])), args)
    summary["stop"] = _json_object(done.stdout, "runner stop output")
    return summary


def list_workers(args: argparse.Namespace) -> dict[str, Any]:
    from . import records

    context = _context(args, named=False)
    root = context["dir"]
    rows = []
    if root.is_dir():
        for entry in sorted(root.iterdir()):
            path = entry / "worker.json"
            if not path.exists():
                continue
            worker = records.read_json(path)
            last = None
            if worker["turns"]:
                turn = worker["turns"][-1]
                record = _runner_record(Path(turn["run_dir"]))
                last = {
                    "turn": turn["turn"],
                    "kind": turn["kind"],
                    "status": _status(record),
                    "started_at": turn["started_at"],
                }
            rows.append(
                {
                    "name": worker["name"],
                    "mode": worker["mode"],
                    "in_place": worker["in_place"],
                    "turns": len(worker["turns"]),
                    "last": last,
                    "worktree": worker["worktree"],
                    "branch": worker["branch"],
                }
            )
    return {"status": "ok", "issue": args.issue, "workers": rows}


# --- worker records ------------------------------------------------------------


def _turn_lock(
    context: dict[str, Any], args: argparse.Namespace
) -> AbstractContextManager[None]:
    """One ``start``/``send`` of a worker at a time; a second one is refused."""
    from .records import LeadError, held

    return held(
        Path(context["dir"]) / "turn.lock",
        LeadError(
            "worker_busy",
            f"another start/send of worker {args.name!r} is running",
            "実行中のターンの終了を待つ。止めるなら "
            f"`tl lead worker stop --issue {args.issue} --name {args.name}`。",
        ),
    )


def _require_same_branch(worker: dict[str, Any], args: argparse.Namespace) -> None:
    """A worker in the lead's worktree continues only on the branch it began on."""
    from .records import LeadError

    if _place(worker) == "isolated":
        return
    current = _current_branch(Path(worker["worktree"]))
    if current != worker["branch"]:
        raise LeadError(
            "worker_branch_changed",
            f"worker {args.name!r} began on branch {worker['branch']}; "
            f"the worktree is now on {current}",
            f"{worker['branch']} に戻して再実行するか、別の --name で worker start する。",
        )


def _context(args: argparse.Namespace, *, named: bool = True) -> dict[str, Any]:
    from . import records
    from .records import LeadError

    if named and not records.NAME.fullmatch(args.name):
        raise LeadError(
            "invalid_name",
            f"worker name {args.name!r} does not match {records.NAME.pattern}",
            "英小文字・数字・ハイフンの40文字以内で指定する。",
        )
    lead = records.worktree_root(Path.cwd())
    repo = records.repo_slug(lead)
    base = records.issue_dir(repo, args.issue) / "workers"
    return {
        "lead": lead,
        "repo": repo,
        "dir": base / args.name if named else base,
        "issue": args.issue,
        "name": args.name if named else None,
    }


def _load(path: Path, args: argparse.Namespace) -> dict[str, Any]:
    from . import records
    from .records import LeadError

    if not path.exists():
        raise LeadError(
            "worker_missing",
            f"issue {args.issue} has no worker named {args.name!r}",
            f"`tl lead worker list --issue {args.issue}` で名前を確かめるか、"
            "`tl lead worker start` で始める。",
        )
    return records.read_json(path)


def _new_worker(
    args: argparse.Namespace, context: dict[str, Any], place: str
) -> dict[str, Any]:
    from . import records
    from .records import LeadError

    lead: Path = context["lead"]
    task = f"lead-{args.issue}-{args.name}"
    if place == "isolated":
        main = records.main_root(lead)
        tree = main / ".claude" / "worktrees" / task
        own = f"lead/{args.issue}/{args.name}"
        base = _commit(lead, "HEAD" if args.base is None else args.base)
        if tree.exists() or _branch_exists(lead, own):
            raise LeadError(
                "worktree_exists",
                f"{tree} or branch {own} already exists without a worker record",
                "別の --name を使うか、不要なら `git worktree remove` と "
                "`git branch -D` で消してから再実行する。",
            )
        branch: str | None = own
    else:
        tree = lead
        branch = _current_branch(lead)
        base = _commit(lead, "HEAD")
    return {
        "version": 1,
        "name": args.name,
        "issue": args.issue,
        "repo": context["repo"],
        "agent": "codex",
        "mode": "read-only" if place == "read-only" else "write",
        "task_id": task,
        "worktree": str(tree),
        "branch": branch,
        "base_commit": base,
        "in_place": place == "in-place",
        "prepared": place != "isolated",
        "created_at": records.utc_now(),
        "turns": [],
    }


def _place(worker: dict[str, Any]) -> str:
    if worker["mode"] == "read-only":
        return "read-only"
    return "in-place" if worker["in_place"] else "isolated"


def _check_restart(
    worker: dict[str, Any],
    place: str,
    args: argparse.Namespace,
    context: dict[str, Any],
) -> None:
    """Allow ``start`` again only for a worker that never returned a session."""
    from .records import LeadError

    send = (
        f"`tl lead worker send --issue {args.issue} --name {args.name} --prompt-file F`"
    )
    if _has_session(worker):
        raise LeadError(
            "worker_exists",
            f"worker {args.name!r} already has a session",
            f"続きは {send} で送る。別の作業なら別の --name で start する。",
        )
    if worker["turns"]:
        record = _runner_record(Path(worker["turns"][-1]["run_dir"]))
        if record is not None and record.get("result") == "running":
            raise LeadError(
                "turn_running",
                f"worker {args.name!r} turn {worker['turns'][-1]['turn']} is still recorded as running",
                f"`tl lead worker stop --issue {args.issue} --name {args.name}` で照合してから再実行する。",
            )
    if _place(worker) != place:
        raise LeadError(
            "mode_differs",
            f"worker {args.name!r} was created as {_place(worker)}, not {place}",
            "最初と同じ --read-only / --in-place の指定で再実行するか、別の --name を使う。",
        )
    if place != "isolated":
        if (
            Path(worker["worktree"]).resolve() != context["lead"]
            or _commit(context["lead"], "HEAD") != worker["base_commit"]
        ):
            raise LeadError(
                "worktree_differs", "worker checkout or starting commit changed"
            )
        _require_same_branch(worker, args)
    if (
        args.base is not None
        and _commit(context["lead"], args.base) != worker["base_commit"]
    ):
        raise LeadError(
            "base_differs",
            f"worker {args.name!r} was created from {worker['base_commit']}",
            "--base を外すか同じ commit を指定する。別の起点なら別の --name を使う。",
        )


def _materialize(worker: dict[str, Any], path: Path, context: dict[str, Any]) -> None:
    """Create and initialize the worker's own worktree once; resumable."""
    from . import records
    from .records import LeadError

    lead: Path = context["lead"]
    tree = Path(worker["worktree"])
    branch = worker["branch"]
    main = records.main_root(lead)
    expected = main / ".claude" / "worktrees" / worker["task_id"]
    if (
        tree != expected
        or tree.is_symlink()
        or (worker["prepared"] and not tree.is_dir())
    ):
        raise LeadError(
            "worktree_differs", "saved worker checkout is missing or changed"
        )
    if not tree.exists():
        if _branch_exists(lead, branch):
            raise LeadError(
                "branch_exists",
                f"branch {branch} exists but its worktree {tree} does not",
                f"不要なら `git branch -D {branch}` で消してから同じ start を再実行する。",
            )
        records.run_git(
            lead,
            "worktree",
            "add",
            "-b",
            branch,
            str(tree),
            worker["base_commit"],
            timeout=CHECKOUT_TIMEOUT,
        )
    if (
        records.main_root(tree) != main
        or records.worktree_root(tree) != tree
        or _current_branch(tree) != branch
        or records.run_git(tree, "rev-parse", "HEAD") != worker["base_commit"]
        or records.run_git(tree, "status", "--porcelain")
    ):
        raise LeadError(
            "worktree_differs",
            f"{tree} is not a clean checkout of {branch} at {worker['base_commit']}",
            f"中身を確かめ、不要なら `git worktree remove --force {tree}` してから"
            "同じ start を再実行する。",
        )
    if worker["prepared"]:
        return
    prepare_worktree(main, tree)
    worker["prepared"] = True
    records.write_json(path, worker)


def _commit(lead: Path, ref: str) -> str:
    from . import records
    from .records import LeadError

    if not ref.strip():
        raise LeadError("base_unknown", "--base を明示した場合は空にできません。")
    try:
        return records.run_git(
            lead, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"
        )
    except LeadError as exc:
        raise LeadError(
            "base_unknown",
            f"{ref!r} does not name a commit: {exc.detail}",
            "--base に commit・branch・tag を指定する（既定はリードの HEAD）。",
        ) from exc


def _branch_exists(lead: Path, branch: str) -> bool:
    done = subprocess.run(
        ["git", "-C", str(lead), "rev-parse", "--verify", "-q", f"refs/heads/{branch}"],
        capture_output=True,
        text=True,
        check=False,
    )
    return done.returncode == 0


def _current_branch(tree: Path) -> str | None:
    """The checked-out branch, or None for a detached HEAD."""
    done = subprocess.run(
        ["git", "-C", str(tree), "symbolic-ref", "--short", "-q", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode not in (0, 1):
        from .records import LeadError

        raise LeadError("git_failed", f"git symbolic-ref HEAD: {done.stderr.strip()}")
    return done.stdout.strip() or None


def _session_args(worker: dict[str, Any], context: dict[str, Any]) -> list[str]:
    args = [
        "--role",
        "implementation",
        "--mode",
        worker["mode"],
        "--task-id",
        worker["task_id"],
        "--cwd",
        worker["worktree"],
    ]
    if worker["branch"] is not None:
        args += ["--branch", worker["branch"]]
    return args


def _turn_dir(context: dict[str, Any], number: int) -> Path:
    from .records import require_private_path

    path = Path(context["dir"]) / f"turn-{number:03d}"
    require_private_path(path)
    return path


def _start_prompt(worker: dict[str, Any], prompt: str) -> str:
    place = {
        "isolated": "書き込み（このワーカー専用の worktree）",
        "in-place": "書き込み（リードの worktree を共有。コミットはしない）",
        "read-only": "読み取りだけ（ファイルを変えない）",
    }[_place(worker)]
    conditions = "\n".join(
        [
            "## このターンの条件",
            "",
            f"- 作業場所: `{worker['worktree']}`",
            f"- branch: `{worker['branch'] or '(detached)'}`",
            f"- モード: {place}",
        ]
    )
    preamble = PREAMBLE.read_text(encoding="utf-8").rstrip()
    return f"{preamble}\n\n{conditions}\n\n---\n\n{prompt}"


def _prompt(path: Path) -> str:
    from .records import LeadError

    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise LeadError("prompt_unreadable", f"{path}: {exc}") from exc
    if not text.strip():
        raise LeadError("prompt_empty", f"{path} is empty")
    return text


# --- running one turn ----------------------------------------------------------


def _run_turn(
    worker: dict[str, Any],
    path: Path,
    context: dict[str, Any],
    number: int,
    kind: str,
    runner_args: list[str],
    text: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    from runtime.context import child_command

    from . import records
    from .records import LeadError

    run_dir = _turn_dir(context, number)
    if run_dir.exists():
        raise LeadError(
            "turn_dir_exists",
            f"{run_dir} exists but worker.json does not list it",
            "そのディレクトリの result.json を確かめる。不要なら別名へ移してから再実行する。",
        )
    if args.timeout is not None:
        runner_args = [*runner_args, "--timeout", str(args.timeout)]
    turn = {
        "turn": number,
        "run_dir": str(run_dir),
        "started_at": records.utc_now(),
        "kind": kind,
    }
    worker["turns"].append(turn)
    records.write_json(path, worker)
    done = child_command(RUNNER_ENTRY, *runner_args).run(
        input=text, check=False, capture_output=True, text=True
    )
    record = _runner_record(run_dir)
    if record is None:
        if not run_dir.exists():
            # Refused before the runner created the turn: nothing ran.
            worker["turns"].pop()
            records.write_json(path, worker)
        raise LeadError(
            "runner_refused",
            _runner_message(done),
            _refusal_next(done, kind, args),
        )
    summary = _summary(worker, turn, record, args)
    if done.returncode:
        summary["exit_code"] = done.returncode
    return summary


def _runner_message(done: subprocess.CompletedProcess[str]) -> str:
    message = (done.stderr or "").strip() or (done.stdout or "").strip()
    return f"runner exited {done.returncode}: {message[-2000:] or '(no output)'}"


def _refusal_next(
    done: subprocess.CompletedProcess[str], kind: str, args: argparse.Namespace
) -> str:
    stderr = done.stderr or ""
    if "session already has a live runner" in stderr:
        return (
            "前のターンがまだ実行中。終了を待つか、"
            f"`tl lead worker stop --issue {args.issue} --name {args.name}` で止めてから再実行する。"
        )
    if "still running or unreconciled" in stderr or "cleanup is unconfirmed" in stderr:
        return (
            f"`tl lead worker stop --issue {args.issue} --name {args.name}` で前のターンを"
            "照合・回収してから send を再実行する。"
        )
    if "model" in stderr or "effort" in stderr:
        return "--model/--effort を許可された組に直して再実行する（許可組は lib/agents.conf）。"
    if kind == "start":
        return "理由を直して同じ `tl lead worker start` を再実行する（作成済みの worktree は再利用する）。"
    return "理由を直して同じ `tl lead worker send` を再実行する。"


def _runner_record(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / "result.json"
    if not path.exists():
        return None
    return _json_object(path.read_text(encoding="utf-8"), str(path))


def _json_object(text: str, label: str) -> dict[str, Any]:
    from .records import LeadError

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"duplicate key {key!r}")
            value[key] = item
        return value

    try:
        value = json.loads(text, object_pairs_hook=unique)
    except ValueError as exc:
        raise LeadError("runner_record_unreadable", f"{label}: {exc}") from exc
    if not isinstance(value, dict):
        raise LeadError("runner_record_unreadable", f"{label}: not a JSON object")
    return value


def _latest_run(worker: dict[str, Any]) -> Path:
    """The run the runner will resume from, as its session record names it.

    A capacity-blocked turn does not advance the session, so this is not
    always the last listed turn.
    """
    from .records import LeadError

    root = next(t for t in reversed(worker["turns"]) if t["kind"] == "start")
    path = Path(root["run_dir"]) / "session.json"
    latest = _json_object(path.read_text(encoding="utf-8"), str(path)).get("latest_run")
    for turn in worker["turns"]:
        if isinstance(latest, str) and Path(turn["run_dir"]).resolve() == Path(latest):
            return Path(turn["run_dir"])
    raise LeadError(
        "session_unknown",
        f"{path} names {latest!r}, which worker.json does not list",
        "run dir と worker.json を確かめる（別経路でこの session を継続していないか）。",
    )


def _has_session(worker: dict[str, Any]) -> bool:
    """Whether any start turn's session root recorded a runtime session ID."""
    for turn in worker["turns"]:
        if turn["kind"] != "start":
            continue
        path = Path(turn["run_dir"]) / "session.json"
        if path.exists():
            state = _json_object(path.read_text(encoding="utf-8"), str(path))
            if state.get("session_id"):
                return True
    return False


# --- summaries -------------------------------------------------------------------


def _status(record: dict[str, Any] | None) -> str:
    if record is None:
        return "record_missing"
    if record.get("result") == "running":
        return "running"
    return str(record.get("turn_end_reason") or record.get("result"))


def _summary(
    worker: dict[str, Any],
    turn: dict[str, Any],
    record: dict[str, Any] | None,
    args: argparse.Namespace,
) -> dict[str, Any]:
    status = _status(record)
    summary: dict[str, Any] = {
        "status": status,
        "worker": worker["name"],
        "turn": turn["turn"],
        "kind": turn["kind"],
        "mode": worker["mode"],
        "in_place": worker["in_place"],
        "run_dir": turn["run_dir"],
        "runner": None,
        "selected": None,
        "effective": None,
        "final": None,
        "worktree": worker["worktree"],
        "branch": worker["branch"],
        "changes": _changes(worker),
    }
    if record is not None:
        summary["runner"] = {
            k: record.get(k) for k in ("result", "turn_end_reason", "exit_code")
        }
        selected = record.get("contract", {}).get("settings", {}).get("selected", {})
        summary["selected"] = {k: selected.get(k) for k in ("model", "effort")}
        summary["effective"] = _effective(record)
        if record.get("error"):
            summary["error"] = record["error"]
        summary["final"] = _final(Path(turn["run_dir"]) / "final.md")
    summary["next"] = _next(status, worker, args)
    return summary


def _effective(record: dict[str, Any]) -> dict[str, Any]:
    observed = (record.get("runtime") or {}).get("effective") or {}
    value: dict[str, Any] = {}
    reasons: dict[str, Any] = {}
    for key in ("model", "effort"):
        item = observed.get(key) or {}
        if item.get("status") == "observed":
            value[key] = item.get("value")
        else:
            value[key] = None
            reasons[key] = item.get("reason") or "not recorded"
    if reasons:
        value["unavailable"] = reasons
    return value


def _final(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "text": None, "truncated": False}
    text = path.read_text(encoding="utf-8", errors="replace")
    return {
        "path": str(path),
        "text": text[:PREVIEW_CHARS],
        "truncated": len(text) > PREVIEW_CHARS,
    }


def _changes(worker: dict[str, Any]) -> dict[str, Any] | None:
    """Commits, diff size and uncommitted files of the worktree since its base."""
    from . import records

    tree = Path(worker["worktree"])
    if not tree.is_dir():
        return None
    base = worker["base_commit"]
    status = records.run_git(tree, "status", "--porcelain")
    return {
        "base_commit": base,
        "head": records.run_git(tree, "rev-parse", "HEAD"),
        "commits": int(records.run_git(tree, "rev-list", "--count", f"{base}..HEAD")),
        "diff_stat": records.run_git(tree, "diff", "--shortstat", base) or None,
        "uncommitted": len(status.splitlines()) if status else 0,
        "shared_with_lead": _place(worker) != "isolated",
    }


def _next(status: str, worker: dict[str, Any], args: argparse.Namespace) -> str:
    send = f"`tl lead worker send --issue {args.issue} --name {worker['name']} --prompt-file F`"
    if status == "completed":
        if _place(worker) == "isolated":
            return (
                f"final を読み、`git -C {worker['worktree']} log/diff {worker['base_commit'][:12]}..` "
                f"で差分を確かめて統合する。追加の指示は {send}。"
            )
        return f"final を読んで統合する。追加の指示は {send}。"
    if status == "running":
        return (
            "記録上は実行中。終了を待つか、リードのセッションと一緒に止まったなら "
            f"`tl lead worker stop --issue {args.issue} --name {worker['name']}` で照合し、"
            f"{send} で続ける。"
        )
    if status == "capacity_blocked":
        return "D: の空きを確保してから、同じ start（session がないとき）か send を再実行する。"
    if status == "record_missing":
        return "run dir に result.json がない。run dir を確かめる。"
    return (
        f"失敗（{status}）。run dir の stderr.log と result.json を確かめ、"
        f"原因を直して {send} で続ける（session がなければ同じ start を再実行）。"
    )
