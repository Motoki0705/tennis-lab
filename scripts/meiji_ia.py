#!/usr/bin/env python3
"""Connect to meiji-ia, and submit, follow, collect and clean up its runs from WSL."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import secrets
import shlex
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from functools import cache
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
SKILL_SCRIPTS = REPO / ".agents/skills/tennis-meiji-ia/scripts"
REMOTE = SKILL_SCRIPTS / "remote"
sys.path.insert(0, str(REMOTE))
import submission  # noqa: E402
from environment_inputs import input_tree  # noqa: E402
from probes import (  # noqa: E402
    DRIVE_CONFIG,
    DRIVE_RECORDS,
    DRIVE_ROOT,
    LABEL,
    REMOTE_SCRIPTS,
    RUN_ID,
    STREAMS,
    TAIL_BYTES,
    TERMINAL,
    describe,
    run_text,
)

SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", "-o", "ConnectionAttempts=1",
       "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3"]
RECONNECT_SECONDS = 10
CLEANUP_BATCH = 16

# Runs on the host's Python 3.6 from stdin. The csh login shell sees one fixed command.
LAUNCHER = """
import base64, io, os, subprocess, sys, tarfile, tempfile
sys.dont_write_bytecode = True
with tempfile.TemporaryDirectory(prefix="meiji-ia-") as stage:
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE))) as bundle:
        bundle.extractall(stage)
    sys.path.insert(0, stage)
    import probes
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    if ROOT:
        env["TENNIS_MEIJI_IA_ROOT"] = str(probes.host_root(ROOT))
    # A lost connection must not interrupt the script, and LSF jobs inherit its directory.
    code = subprocess.call(
        (["bash"] if SCRIPT.endswith(".sh") else ["python3", "-Es"]) + [os.path.join(stage, SCRIPT)] + ARGUMENTS,
        cwd=os.path.expanduser("~"), env=env, stdin=subprocess.DEVNULL, start_new_session=True,
    )
sys.exit(code)
"""

NEXT_STEP = {
    # Connection
    "vpn_unavailable": "`vpn connect` で接続する",
    "ssh_unavailable": "SSH の別名 meiji-ia と鍵認証を確認する",
    "ssh_config_invalid": "SSH 設定の別名 meiji-ia を確認する",
    "vpn_busy": "先行する VPN 操作の完了を待つ",
    "vpn_button_not_found": "再試行しない。本人に FortiClient での接続を頼み、`vpn wait` で待つ",
    "vpn_profile_mismatch": "再試行しない。本人に FortiClient での接続を頼み、`vpn wait` で待つ",
    "vpn_login_required": "Chrome に大学のログイン画面が出ている。本人にログインを頼み、`vpn wait` で待つ",
    "vpn_connection_pending": "再試行しない。本人に FortiClient と Chrome の画面の確認を頼み、`vpn wait` で待つ",
    "vpn_adapter_state_conflict": "再試行しない。本人に FortiClient の状態の確認を頼む",
    "vpn_disconnect_unconfirmed": "再試行しない。本人に FortiClient の状態の確認を頼む",
    "vpn_helper_failed": "再試行しない。本人に FortiClient での操作を頼む。接続なら `vpn wait` で待つ",
    "windows_unavailable": "WSL から Windows のプログラムを起動できない。PC が混んでいれば、数分おいて再実行する",
    "vpn_route_unavailable": "VPN はつながっている。WSL の名前解決と経路を確認する",
    "drive_unavailable": "数分おいて再実行する。認証の失効は本人が直す",
    "lsf_unavailable": "LSF が応答していない。数分おいて再実行する",
    "gpu_queue_unavailable": "gpu キューが受け付けを止めている。開くまで待つ",
    # Environment and submission
    "uncommitted_changes": "commit するか、実行する版を --commit で指定する",
    "commit_unavailable": "commit を GitHub に push してから再実行する",
    "environment_missing": "`bootstrap --root <名前>` で環境を作る",
    "environment_incompatible": "`doctor` で usable_roots を選ぶか、`bootstrap --root <新しい名前>` で作る",
    "environment_damaged": "`bootstrap --root <新しい名前>` で作り直す",
    "no_usable_root": "`bootstrap --root <新しい名前>` でこの commit の環境を作る",
    "root_missing": "`bootstrap --root <名前>` で環境を作る",
    "root_in_use": "別の名前で `bootstrap` する",
    "environment_busy": "bootstrap が終わってから投入し直す",
    "bootstrap_failed": "log の原因を直し、同じ `bootstrap` を再実行する",
    "gpu_in_use": "空くまで待つか、--if-idle を外して順番待ちに入れる",
    "disk_low": "`doctor` の disks.system.mine_gb で自分の使用量を確かめ、/tmp と /var/tmp の要らないファイルを減らす",
    "share_low": "`doctor` の disks の /hpc_share で空きを確かめ、自分の要らないデータを減らすか、--input を小さくする",
    "space_unknown": "ディスクの空きを読めなかった。`doctor` の disks が読めるようになってから投入し直す",
    "submission_unconfirmed": "再投入しない。`status <RUN_ID>` で投入の成否を確かめる",
    "worktree_setup_failed": "ジョブは投入されていない。原因を直して投入し直す",
    # How a run ended
    "command_failed": "`logs <RUN_ID> --lines 200` で原因を確かめる。成果物は `fetch` で取得できる",
    "time_limit": "--wall-minutes の上限に達した。成果物は `fetch` で取得できる",
    "gpu_busy": "他の利用者が GPU を使っている。`doctor` で空きを確かめてから投入する",
    "dependency_failed": "--after に指定した run の結果を確かめる",
    "inputs_missing": "--input のパスが Drive にあるかを確かめる。始まった run は `logs <RUN_ID> --stream job` で原因が分かる",
    "outputs_missing": "成果物を $TENNIS_MEIJI_IA_OUTPUT_DIR に書いているか確かめる",
    "drive_save_failed": "サーバーに残った成果物を `fetch` で回収し、`doctor --root <名前>` で Drive を確かめる",
    "drive_unwritable": "`doctor --root <名前>` で Drive を確かめる。認証の失効は本人が直す",
    "drive_record_ambiguous": "Drive に同じ run の記録先が複数ある。tennis-drive で確かめる",
    "environment_invalid": "`doctor --root <名前>` で確かめ、`bootstrap --root <新しい名前>` で作り直す",
    "environment_timeout": "共有ストレージが混んでいて、環境を10分以内に読めなかった。空いてから同じコマンドを投入し直す",
    "cuda_unavailable": "`logs <RUN_ID> --stream job` で確かめ、`doctor --root <名前>` で環境を調べる",
    "lsf_gpu_not_assigned": "LSF が GPU を割り当てていない。`doctor` で gpu キューを確かめる",
    "gpu_query_failed": "`doctor` で GPU の状態を確かめる",
    "scratch_unavailable": "`doctor` の disks.system で /tmp の空きを確かめる",
    "run_storage_lost": "`doctor` の disks で /hpc_share の空きを確かめる",
    "run_storage_error": "`doctor` の disks で /hpc_share の空きを確かめる",
    "lost": "ジョブは終わり、記録だけが途中で残っている。`cancel <RUN_ID>` で閉じる",
    # A worktree or inputs that stayed on the server
    "unsaved_files": "要るファイルを `fetch <RUN_ID> checkout/<path> --to <dir>` で回収し、"
                     "`cleanup <RUN_ID> --apply --discard-files` で消す",
    "record_not_on_drive": "`doctor --root <名前>` で Drive を確かめ、`cleanup <RUN_ID> --apply` を再実行する",
    "check_failed": "`cleanup <RUN_ID> --apply` を再実行する。同じ `detail` で残るなら、サーバーで原因を直す",
    "inputs_left": "入力だけが残っている。`cleanup <RUN_ID> --apply` で消す",
    "cleanup_missing": "後片付けが動かなかった。`cleanup <RUN_ID> --apply` で消す。run_busy なら片付けの途中なので待つ",
    # Following a run
    "run_not_found": "`status` で run ID を確かめる",
    "run_busy": "投入や終了の処理が終わるのを待って再実行する",
    "not_on_drive": "`vpn connect` でつなぎ、サーバーから取得する",
    "timeout": "run は続いている。同じ `wait` を再実行する",
}


class Failure(Exception):
    """A command that did not reach its goal, with the reason shown to the caller."""

    def __init__(self, reason: str, detail: str | None = None, code: int = 1, **fields: Any) -> None:
        super().__init__(reason)
        self.code = code
        self.report = {"ok": False, "reason": reason, **({"detail": detail} if detail else {}), **fields}


class Unreachable(Exception):
    """The host did not answer over SSH. Its part of the work may still have run."""


def note(message: str) -> None:
    print(f"{datetime.now():%H:%M:%S} {_public(message)}", file=sys.stderr, flush=True)


@cache
def _ssh_fields() -> dict[str, str]:
    config = run_text(["ssh", "-G", "meiji-ia"], timeout=6)
    if config.returncode:
        raise ValueError("ssh_config_invalid")
    return dict(line.split(None, 1) for line in config.stdout.splitlines()
                if line.startswith(("hostname ", "port ", "user ")))


def _public(text: str) -> str:
    """Replace the server account by ``$USER``, which still works in a remote shell."""
    try:
        user = _ssh_fields().get("user")
    except (OSError, ValueError, subprocess.TimeoutExpired):
        user = None
    return text.replace(user, "$USER") if user else text


def _ssh_target() -> tuple[str, int]:
    fields = _ssh_fields()
    return fields.get("hostname", "meiji-ia"), int(fields.get("port", "22"))


def _network_checks(target: tuple[str, int] | None = None) -> tuple[bool, bool]:
    try:
        host, port = target or _ssh_target()
        socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return False, False
    try:
        with socket.create_connection((host, port), timeout=4):
            return True, True
    except OSError:
        return True, False


def _ssh_login() -> bool:
    try:
        return bool(run_text([*SSH, "-n", "meiji-ia", "true"], timeout=12).returncode == 0)
    except (OSError, subprocess.TimeoutExpired):
        return False


def _windows_vpn(action: str) -> str | None:
    # PowerShell 5.1 accepts the Unicode command directly from WSL. Never return
    # window contents, browser URLs or PowerShell's raw diagnostics to the caller.
    if action not in ("connect", "disconnect"):
        raise ValueError("invalid VPN action")
    script = (SKILL_SCRIPTS / "vpn.ps1").read_text(encoding="utf-8")
    command = "& {\n" + script + "\n} " + action
    for _ in range(3):
        try:
            result = run_text(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command], timeout=120)
        except OSError:
            return "windows_unavailable"
        except subprocess.TimeoutExpired:
            return "vpn_helper_failed"
        # WSL returns 1 when a busy PC did not start the program. The script never does once it looks at a window.
        if result.returncode != 1:
            break
    if result.returncode == 0:
        return None
    return {
        1: "windows_unavailable",
        10: "vpn_busy",
        11: "vpn_profile_mismatch",
        12: "vpn_adapter_state_conflict",
        13: "vpn_button_not_found",
        14: "vpn_connection_pending",
        15: "vpn_disconnect_unconfirmed",
        17: "vpn_login_required",
    }.get(result.returncode, "vpn_helper_failed")


def vpn(action: str, minutes: float = 60) -> dict[str, Any]:
    if action == "disconnect":
        reason = _windows_vpn(action)
        return {"ok": reason is None, "reason": reason}

    try:
        target = _ssh_target()
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return {"ok": False, "reason": "ssh_config_invalid"}
    if target[0] == "meiji-ia" or not 1 <= target[1] <= 65535:
        return {"ok": False, "reason": "ssh_config_invalid"}
    started = not _network_checks(target)[1]
    if started:
        if action == "connect":
            reason = _windows_vpn(action)
            if reason:
                return {"ok": False, "reason": reason}
        # Windows can report Up before WSL receives DNS and routes.
        deadline = time.monotonic() + (25 if action == "connect" else minutes * 60)
        while not _network_checks(target)[1]:
            if time.monotonic() >= deadline:
                reason = "vpn_route_unavailable" if action == "connect" else "vpn_unavailable"
                return {"ok": False, "started": action == "connect", "reason": reason}
            time.sleep(2)
    connected = _ssh_login()
    return {"ok": connected, "started": started and action == "connect",
            "reason": None if connected else "ssh_unavailable"}


def _on_host(script: str, *arguments: str, root: str | None = None, timeout: float = 45) -> dict[str, Any]:
    """Run this checkout's copy of a host script and return its JSON reply."""
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as bundle:
        for path in sorted(REMOTE.glob("*.*")):
            bundle.add(path, arcname=path.name)
    values = {"BUNDLE": base64.b64encode(archive.getvalue()).decode(), "ROOT": root,
              "SCRIPT": script, "ARGUMENTS": list(arguments)}
    payload = "".join(f"{name} = {value!r}\n" for name, value in values.items()) + LAUNCHER
    try:
        result = subprocess.run([*SSH, "meiji-ia", "python3 -Es -"], input=payload, text=True,
                                capture_output=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise Unreachable from exc
    if result.returncode == 255:
        raise Unreachable
    try:
        reply = json.loads(result.stdout)
    except ValueError as exc:
        last = result.stderr.strip().splitlines()[-1:]
        raise Failure("host_script_failed", last[0] if last else f"exit code {result.returncode}") from exc
    if not isinstance(reply, dict):
        raise Failure("host_script_failed", "unexpected reply")
    if result.returncode:
        raise Failure(reply.get("reason", "host_script_failed"), reply.get("detail"), code=result.returncode)
    return reply


def _drive_root() -> str:
    return os.environ.get("TENNIS_LAB_DRIVE_REMOTE", DRIVE_ROOT).rstrip("/")


def _drive(*args: str, timeout: float | None = 60) -> str:
    config = os.environ.get("RCLONE_CONFIG") or str(Path.home() / DRIVE_CONFIG)
    try:
        # A copy fails when a running job replaces its record meanwhile. rclone's default retries cover that.
        result = run_text(["rclone", "--config", config, *args], timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise Failure("drive_unavailable", type(exc).__name__) from exc
    if result.returncode:  # rclone reports a missing directory as 3 and a missing file as 4.
        raise Failure("not_on_drive" if result.returncode in {3, 4} else "drive_unavailable",
                      "".join(result.stderr.strip().splitlines()[-1:]))
    return str(result.stdout)


def _drive_survey(run_id: str | None, lines: int) -> dict[str, Any]:
    """Read what the runs last saved. Drive does not know roots, worktrees or LSF."""
    remote = f"{_drive_root()}/{DRIVE_RECORDS}"
    runs = []
    unreadable = []
    now = time.time()
    with tempfile.TemporaryDirectory() as temp:
        _drive("copy", remote, temp, "--include", f"/*/{run_id or '*'}/status.json", "--fast-list",
               "--transfers", "16", "--checkers", "16", timeout=120)
        for path in Path(temp).glob("*/*/status.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                view = describe(record, now)
            except (OSError, ValueError, KeyError, TypeError):
                unreadable.append(path.parent.name)
                continue
            if run_id:
                view["record"] = record
            if run_id and lines:
                view["logs"] = _drive_logs(f"{remote}/{path.parent.relative_to(temp)}", record, lines)
            runs.append(view)
    return {"runs": runs, "unreadable": unreadable}


def _drive_logs(directory: str, record: dict[str, Any], lines: int) -> dict[str, list[str] | None]:
    def read(stream: str) -> list[str] | None:
        # A cancelled run has no time to send whole logs; it saves their ends separately.
        names = [f"{stream}.tail.log"] if record["state"] == "cancelled" else []
        for name in [*names, f"{stream}.log"]:
            try:
                return _drive("cat", "--tail", str(TAIL_BYTES), f"{directory}/{name}").splitlines()[-lines:]
            except Failure:
                continue
        return None

    with ThreadPoolExecutor() as pool:
        return dict(zip(STREAMS, pool.map(read, STREAMS), strict=True))


def survey(via: str = "auto", run_id: str | None = None, lines: int = 20) -> dict[str, Any]:
    """Describe all runs, or one with the last ``lines`` of its logs, from the host or else from Drive."""
    data: dict[str, Any] | None = None
    ssh_error = None
    if via != "drive":
        try:
            data = {"source": "ssh", **_on_host("probes.py", "status", json.dumps({"run_id": run_id, "lines": lines}))}
        except Unreachable:
            if via == "ssh":
                raise
            ssh_error = "SSH に届かない"
        except Failure as exc:
            if via == "ssh":
                raise
            ssh_error = exc.report.get("detail", exc.report["reason"])
    if data is None:
        data = {"source": "drive", "ssh_error": ssh_error, **_drive_survey(run_id, lines)}
    if run_id and not data["runs"]:
        raise Failure("record_unreadable" if data["unreadable"] else "run_not_found", source=data["source"])
    data["runs"].sort(key=lambda run: run["run_id"], reverse=True)
    return data


def _overview(data: dict[str, Any], **fields: Any) -> dict[str, Any]:
    """Start a report on many runs, which is not ok when some of them could not be read."""
    report = {"ok": True, "source": data["source"], **fields}
    if data.get("ssh_error"):
        report["ssh_error"] = data["ssh_error"]
    if data["unreadable"]:
        report.update(ok=False, reason="record_unreadable", unreadable=data["unreadable"])
    elif not data.get("lsf_answered", True):
        report.update(ok=False, reason="lsf_unavailable")
    return report


def _brief(run: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in run.items() if value is not None and key not in {"record", "run_dir"}}


def status(args: argparse.Namespace) -> dict[str, Any]:
    data = survey(args.via, args.run_id)
    if args.run_id:
        run = data["runs"][0]
        reason = "lost" if run["state"] == "lost" else run["reason"]
        kept = run.get("worktree_kept")
        if kept:
            kept["next"] = NEXT_STEP.get(kept["reason"])
        return _overview(data, **{**run, "reason": reason})
    runs = [_brief(run) for run in data["runs"] if args.issue in (None, run["issue"])]
    states = Counter(run["state"] for run in runs)
    report = _overview(data, counts=states, active=[run for run in runs if run["state"] not in TERMINAL],
                       recent=[run for run in runs if run["state"] in TERMINAL][:args.limit])
    if states["lost"]:
        report["next"] = NEXT_STEP["lost"]
    return report


def logs(args: argparse.Namespace) -> None:
    data = survey(run_id=args.run_id, lines=args.lines)
    if data["source"] == "drive":
        note(f"{data['ssh_error']}ため、Drive に保存されたログを表示する")
    for name in args.stream or STREAMS:
        content = data["runs"][0]["logs"][name]
        print(f"==> {name}.log <==" + ("" if content else " （なし）" if content is None else " （空）"))
        if content:
            print(_public("\n".join(content)))


def wait(args: argparse.Namespace) -> dict[str, Any]:
    """Follow one run to its end. A lost VPN only moves the watch to Drive."""
    deadline = time.monotonic() + args.timeout * 60 if args.timeout else None
    shown = None
    lost = 0
    while True:
        try:
            data = survey(run_id=args.run_id)
        except Failure as exc:
            # Drive only learns of a run after its submission, and can fail for a while.
            if exc.report["reason"] != "drive_unavailable" and exc.report.get("source") != "drive":
                raise
            data = {"source": "none", "runs": [{"state": "unknown"}]}
        run = data["runs"][0]
        if (data["source"], run["state"]) != shown:
            shown = (data["source"], run["state"])
            place = {"ssh": "", "drive": f"（Drive の記録。{data.get('ssh_error')}）",
                     "none": "（SSH に届かず、Drive でも記録を確認できない）"}
            note(f"{args.run_id} {run['state']}{place[data['source']]}")
        lost = lost + 1 if run["state"] == "lost" else 0
        if run["state"] in TERMINAL or lost > 1:
            report = {"ok": run["state"] == "completed", "source": data["source"], **_brief(run)}
            if report["ok"]:
                report.pop("logs")
                report["next"] = f"成果物は `fetch {args.run_id} --to <dir>` で取得する。worktree は自動で消える"
            elif lost:
                report["reason"] = "lost"
            return report
        if deadline and time.monotonic() >= deadline:
            raise Failure("timeout", code=124, **_brief(run))
        time.sleep(args.interval)


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True, text=True).stdout.strip()


def _commit(requested: str | None) -> str:
    if requested:
        return requested
    if _git("status", "--porcelain", "--untracked-files=no"):
        raise Failure("uncommitted_changes")
    return _git("rev-parse", "HEAD")


def _requested(run_id: str) -> dict[str, Any] | None:
    """Return the record that a submission left on the host, or None if it never arrived."""
    runs = _on_host("probes.py", "status", json.dumps({"run_id": run_id, "lines": 0}))["runs"]
    if not runs:
        return None
    if not runs[0]["lsf_job_id"] and runs[0]["state"] in TERMINAL | {"lost"}:
        raise Failure(runs[0]["reason"] or "lost")
    record: dict[str, Any] = runs[0]["record"]
    return record


def submit(args: argparse.Namespace) -> dict[str, Any]:
    """Submit once, even if the connection fails before the host's answer arrives."""
    request = {key: value for key, value in vars(args).items() if key not in {"root", "action", "confirm_minutes"}}
    commit = request["commit"] = _commit(args.commit)
    # Fetching by branch name also lets the record name the branch.
    branches = _git("for-each-ref", "--points-at", commit, "--format=%(refname:lstrip=3)", "refs/remotes/origin")
    request["fetch"] = next((name for name in branches.splitlines() if name != "HEAD"), commit)
    run_id = request["run_id"] = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ-") + secrets.token_hex(2)
    if not _network_checks()[1]:
        raise Failure("vpn_unavailable")
    note(f"{run_id} を {args.root} へ投入（commit {commit[:9]}）")
    deadline = time.monotonic() + args.confirm_minutes * 60
    unanswered = False
    while True:
        try:
            # The host creates each run ID once, so a request that did arrive cannot run twice.
            record = _requested(run_id) if unanswered else None
            if record is None:
                record = _on_host("launch.sh", "submission.py", "--request", json.dumps(request),
                                  root=args.root, timeout=3600)
            if record["lsf_job_id"]:
                return {"ok": True, "root": args.root, **{key: record[key] for key in (
                    "run_id", "lsf_job_id", "drive_record", "record_synced_at")}}
        except Unreachable:
            if not unanswered:
                note("接続が切れた。つながり次第、投入の成否を確かめる")
            unanswered = True
        except Failure as exc:
            if exc.report["reason"] in {"worktree_setup_failed", "submission_unconfirmed", "lost"}:
                exc.report["run_id"] = run_id  # Other refusals come before the run is created.
            if exc.report["reason"] != "run_exists":
                raise
        if time.monotonic() >= deadline:
            raise Failure("submission_unconfirmed", run_id=run_id)
        time.sleep(RECONNECT_SECONDS)


def _drive_source(record: dict[str, Any], path: str) -> str:
    """Return where a path of a run directory is kept on Drive."""
    name, _, rest = path.partition("/")
    outputs = record["outputs"]
    kept = {"record": record["drive_record"], "result-files": outputs["last_saved_at"] and outputs["drive_path"]}
    if not kept.get(name):
        raise Failure("not_on_drive", f"{path} はサーバーにだけある")
    return "/".join(part for part in (_drive_root(), kept[name], rest) if part)


def fetch(args: argparse.Namespace) -> dict[str, Any]:
    data = survey(args.via, args.run_id, lines=0)
    run = data["runs"][0]
    target = args.to.expanduser().resolve() / args.run_id
    paths = args.paths or ["record", "result-files"]
    if data["source"] == "drive":
        copies = [("copyto", _drive_source(run["record"], path), str(target / path)) for path in paths]
        with ThreadPoolExecutor() as pool:
            list(pool.map(lambda copy: _drive(*copy, timeout=None), copies))
    else:
        target.mkdir(parents=True, exist_ok=True)
        # rsync recreates the part of each path that follows "/./".
        sources = [f"meiji-ia:{run['run_dir']}/./{path}" for path in paths]
        copied = subprocess.run(["rsync", "-a", "--relative", "--partial", "-e", shlex.join(SSH), *sources, f"{target}/"],
                                capture_output=True, text=True, check=False)
        if copied.returncode:
            raise Failure("fetch_failed", copied.stderr.strip().partition("\n")[0], to=str(target))
    files = [path for path in target.rglob("*") if path.is_file()]
    return _overview(data, to=str(target), files=len(files), bytes=sum(path.stat().st_size for path in files))


def cancel(args: argparse.Namespace) -> dict[str, Any]:
    return {"ok": True, "run_id": args.run_id,
            **_on_host("control.py", "cancel", json.dumps({"run_id": args.run_id}), timeout=120)}


def cleanup(args: argparse.Namespace) -> dict[str, Any]:
    if bool(args.run_ids) + bool(args.issue) + args.all != 1:
        raise Failure("selection_required", "RUN_ID、--issue、--all のどれか1つを指定する", code=2)
    if args.discard_files and not args.run_ids:
        raise Failure("selection_required", "--discard-files は RUN_ID を指定したときだけ使える", code=2)
    selected = args.run_ids or [
        run["run_id"] for run in survey("ssh")["runs"]
        if (run["worktree"] or run["inputs"]) and run["state"] in TERMINAL and args.issue in (None, run["issue"])
    ]
    results: list[dict[str, Any]] = []
    for start in range(0, len(selected), CLEANUP_BATCH):
        batch = {"run_ids": selected[start:start + CLEANUP_BATCH], "apply": args.apply, "discard": args.discard_files}
        results += _on_host("control.py", "cleanup", json.dumps(batch), timeout=3600)["runs"]
        note(f"{len(results)}/{len(selected)} 件を確認")
    counts = Counter(result["action"] for result in results)
    kept = [result for result in results if result["action"] == "keep"]
    failed = any(result["reason"] == "check_failed" for result in kept)
    report = {"ok": not (failed or args.run_ids and kept), "counts": counts, "kept": kept,
              **{action: [result["run_id"] for result in results if result["action"] == action]
                 for action in ("removable", "removed") if counts[action]}}
    steps = []
    if counts["removable"]:
        steps.append("`--apply` を付けると removable の worktree と入力を消す。run の記録と成果物は残る")
    steps += [f"{reason} は、{NEXT_STEP[reason]}" for reason in sorted({result["reason"] for result in kept})
              if reason in NEXT_STEP]
    if steps:
        report["next"] = "。".join(steps)
    return report


def usage(args: argparse.Namespace) -> dict[str, Any]:
    data = survey(args.via)
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for run in data["runs"]:
        if args.issue not in (None, run["issue"]) or args.since and run["submitted_at"][:10] < args.since.isoformat():
            continue
        group = groups.setdefault((str(run["issue"]), run["session"]), {
            "issue": run["issue"], "session": run["session"], "runs": 0, "gpu_seconds": 0, "unsuccessful_gpu_seconds": 0,
        })
        seconds = run["seconds"] if run["queue"] == "gpu" else 0
        group["runs"] += 1
        group["gpu_seconds"] += seconds
        group["unsuccessful_gpu_seconds"] += seconds if run["state"] in TERMINAL - {"completed"} else 0
    rows = sorted(groups.values(), key=lambda group: -group["gpu_seconds"])
    for row in rows:
        for name in ("gpu", "unsuccessful_gpu"):
            row[name + "_hours"] = round(row.pop(name + "_seconds") / 3600, 2)
    return _overview(data, gpu_hours=round(sum(row["gpu_hours"] for row in rows), 2), groups=rows)


def doctor(args: argparse.Namespace) -> dict[str, Any]:
    dns, tcp = _network_checks()
    network = {"dns_resolved": dns, "tcp_reachable": tcp, "ssh_connected": False}
    if not tcp:
        raise Failure("vpn_unavailable", network=network)
    try:
        host = _on_host("probes.py", "doctor", json.dumps({"root": args.root}), timeout=90)
    except Unreachable:
        raise Failure("ssh_unavailable", network=network) from None
    network["ssh_connected"] = True
    expected = hashlib.sha256(input_tree(REPO, args.commit or _git("rev-parse", "HEAD"))).hexdigest()
    roots = {root["name"]: root for root in host["roots"]}
    usable = [name for name, root in roots.items() if root["inputs_sha256"] == expected]
    gpu, queue = host["gpu"], host["gpu_queue"]
    issues = []
    if args.root:
        if host["root_mode"] is None:
            issues.append("root_missing")
        elif host["root_mode"] != "0700":
            issues.append("root_mode_invalid")
        elif args.root not in roots or not roots[args.root]["inputs_sha256"]:
            issues.append("environment_missing")
        elif args.root not in usable:
            issues.append("environment_incompatible")
        elif not host["artifacts_match"]:
            issues.append("environment_damaged")
    elif not usable:
        issues.append("no_usable_root")
    if not host["drive"]:
        issues.append("drive_unavailable")
    if queue is None or (host["queues"] or {}).get("gpu") != "Open:Active":
        issues.append("gpu_queue_unavailable")
    if gpu is None:
        issues.append("gpu_query_failed")
    elif gpu["foreign_pids"]:
        issues.append("gpu_busy")
    if host["disks"] and host["disks"]["system"]["low"]:
        issues.append("disk_low")
    return {
        "ok": not issues, "reason": issues[0] if issues else None, "issues": issues, "network": network, "gpu": gpu,
        "gpu_queue": None if queue is None else {
            "mine": [f"{job['name']} {job['state']}" for job in queue if job["mine"]],
            "others": Counter(job["state"] for job in queue if not job["mine"]),
        },
        "disks": host["disks"], "drive": host["drive"], "usable_roots": usable,
        "other_roots": [name for name, root in roots.items() if name not in usable and (root["commit"] or root["runs"])],
        "worktrees": {name: root["worktrees"] for name, root in roots.items() if root["worktrees"]},
    }


def bootstrap(args: argparse.Namespace) -> dict[str, Any]:
    """Build a root's environment and return when it is ready. Repeating resumes the wait."""
    commit = _commit(args.commit)
    script: str | None = _git("show", f"{commit}:{REMOTE_SCRIPTS / 'bootstrap.sh'}") + "\n"
    shown = None
    while True:
        try:
            state = _on_host("control.py", "bootstrap", json.dumps({"root": args.root, "commit": commit, "script": script}))
        except Unreachable:
            if script and shown is None and not _network_checks()[1]:
                raise Failure("vpn_unavailable") from None
            state = {"state": "unreachable", "progress": "SSH に届かない。つながるまで待つ"}
        else:
            script = None
        if state["state"] == "ready":
            return {"ok": True, "root": args.root, "commit": commit}
        if state["state"] == "failed":
            raise Failure("bootstrap_failed", log=state["log"])
        if state["progress"] != shown:
            shown = state["progress"]
            note(f"{args.root}: {shown}")
        time.sleep(20)


def _run_id(value: str) -> str:
    if not RUN_ID.fullmatch(value):
        raise argparse.ArgumentTypeError("run ID は YYYYMMDDTHHMMSSZ-xxxx の形式")
    return value


def _root_name(value: str) -> str:
    if not LABEL.fullmatch(value) or value in {".", ".."}:
        raise argparse.ArgumentTypeError("作業ルートは /hpc_share/$USER 直下の名前で指定する")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)

    def add(name: str, summary: str) -> argparse.ArgumentParser:
        return commands.add_parser(name, help=summary, description=summary)

    def add_root(command: argparse.ArgumentParser, required: bool) -> None:
        command.add_argument("--root", required=required, type=_root_name,
                             help="work root name under /hpc_share/$USER; doctor lists them")
        command.add_argument("--commit", type=submission.matching(submission.SHA),
                             help="full SHA (default: this checkout's clean HEAD)")

    tunnel = add("vpn", "operate or wait for the Windows FortiClient connection")
    tunnel.add_argument("mode", choices=("connect", "disconnect", "wait"))
    tunnel.add_argument("--minutes", type=float, default=60, help="limit for wait (default: 60)")

    add_root(add("doctor", "show usable roots, GPU use and free space; --root also verifies that root"), False)
    add_root(add("bootstrap", "build a root's environment on the cpu queue and wait until it is ready"), True)

    send = add("submit", "submit a command from a pushed commit and return its run ID")
    send.add_argument("--root", required=True, type=_root_name, help="work root name; doctor lists usable ones")
    send.add_argument("--confirm-minutes", type=float, default=30,
                      help="how long to seek an answer after losing the connection (default: 30)")
    submission.add_arguments(send)

    show = add("status", "list the runs of every root, or show one run with its record and last log lines")
    show.add_argument("run_id", nargs="?", type=_run_id)
    show.add_argument("--limit", type=int, default=10, help="finished runs to list (default: 10)")
    follow = add("wait", "return when a run ends: exit code 0 completed, 1 otherwise, 124 timeout")
    follow.add_argument("run_id", type=_run_id)
    follow.add_argument("--timeout", type=float, help="limit in minutes (default: none)")
    follow.add_argument("--interval", type=float, default=30, help="seconds between checks (default: 30)")
    read = add("logs", "print the last log lines of a run")
    read.add_argument("run_id", type=_run_id)
    read.add_argument("--lines", type=submission.positive, default=50)
    read.add_argument("--stream", action="append", choices=STREAMS, help="only this log (repeatable)")
    collect = add("fetch", "copy a run's record and result files to <dir>/<run ID>")
    collect.add_argument("run_id", type=_run_id)
    collect.add_argument("paths", nargs="*", help="paths in the run directory, such as result-files/summary.json")
    collect.add_argument("--to", required=True, type=Path)
    add("cancel", "stop a run, or close the record of a lost one").add_argument("run_id", type=_run_id)
    tidy = add("cleanup", "list finished worktrees that hold nothing unsaved; --apply removes them")
    tidy.add_argument("run_ids", nargs="*", type=_run_id)
    tidy.add_argument("--all", action="store_true", help="every finished run of every root")
    tidy.add_argument("--apply", action="store_true")
    tidy.add_argument("--discard-files", action="store_true", help="also remove worktrees with unsaved files")
    total = add("usage", "sum GPU hours by issue and session")
    total.add_argument("--since", type=date.fromisoformat, metavar="YYYY-MM-DD", help="submission date in UTC")
    for command in (show, tidy, total):
        command.add_argument("--issue", type=int)
    for command in (show, collect, total):
        command.add_argument("--via", choices=("auto", "ssh", "drive"), default="auto",
                             help="auto reads Drive when SSH does not answer")
    return parser


def run_command(args: argparse.Namespace) -> dict[str, Any] | None:
    if args.action == "vpn":
        return vpn(args.mode, args.minutes)
    handlers = {"doctor": doctor, "bootstrap": bootstrap, "submit": submit, "status": status, "wait": wait,
                "logs": logs, "fetch": fetch, "cancel": cancel, "cleanup": cleanup, "usage": usage}
    return handlers[args.action](args)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.action == "submit":
        submission.finish_arguments(parser, args)
    code = 0
    try:
        report = run_command(args)
    except Failure as exc:
        report, code = exc.report, exc.code
    except Unreachable:
        report = {"ok": False, "reason": "ssh_unavailable" if _network_checks()[1] else "vpn_unavailable"}
    except subprocess.CalledProcessError as exc:
        report = {"ok": False, "reason": "local_git_failed", "detail": exc.stderr.strip()}
    if report is None:
        return code
    if report.get("reason") in NEXT_STEP:
        report.setdefault("next", NEXT_STEP[report["reason"]])
    print(_public(json.dumps({"schema_version": 1, **report}, ensure_ascii=False,
                             indent=2 if sys.stdout.isatty() else None)))
    return code or (0 if report["ok"] else 1)


if __name__ == "__main__":
    sys.exit(main())
