#!/usr/bin/env python3
"""Check the meiji-ia connection and read run status from SSH or Drive."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROBE = (
    Path(__file__).resolve().parents[1]
    / ".agents/skills/tennis-meiji-ia/scripts/remote/probes.py"
)
sys.path.insert(0, str(PROBE.parent))
from probes import (  # noqa: E402
    ACTIVE,
    DRIVE_CONFIG,
    DRIVE_ROOT,
    LABEL,
    RUN_ID,
    TAIL_BYTES,
    TERMINAL,
    run_text,
)

SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", "-o", "ConnectionAttempts=1"]
STALE_SECONDS = 600


class SshUnavailable(Exception):
    """The remote probe could not be reached over SSH."""


def _ssh_probe(action: str, root: str, run_id: str = "") -> dict[str, Any]:
    # Arguments are embedded as Python literals so the csh login shell only sees
    # one fixed command. The source is sent on stdin even before bootstrap.
    payload = f"import sys\nsys.argv = {[str(PROBE.name), action, root, run_id]!r}\n"
    payload += PROBE.read_text(encoding="utf-8")
    try:
        result = subprocess.run(
            [*SSH, "meiji-ia", "python3 -Es -"],
            input=payload, text=True, capture_output=True, timeout=60 if action == "doctor" else 25,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SshUnavailable from exc
    if result.returncode == 255:
        raise SshUnavailable
    if result.returncode:
        raise ValueError("remote_probe_failed")
    value = json.loads(result.stdout)
    if not isinstance(value, dict):
        raise ValueError("invalid_ssh_response")
    return value


def _network_checks() -> tuple[bool, bool]:
    try:
        config = run_text(["ssh", "-G", "meiji-ia"], timeout=6)
        if config.returncode:
            return False, False
        fields = dict(line.split(None, 1) for line in config.stdout.splitlines()
                      if line.startswith(("hostname ", "port ")))
        host = fields.get("hostname", "meiji-ia")
        port = int(fields.get("port", "22"))
        socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return False, False
    try:
        with socket.create_connection((host, port), timeout=4):
            return True, True
    except OSError:
        return True, False


def doctor(root: str) -> dict[str, Any]:
    dns, tcp = _network_checks()
    network = {"dns_resolved": dns, "tcp_reachable": tcp, "ssh_connected": False}
    result: dict[str, Any] = {"network": network, "ok": False}
    if not tcp:
        return dict(result, reason="vpn_unavailable")
    try:
        host = _ssh_probe("doctor", root)
    except SshUnavailable:
        return dict(result, reason="ssh_unavailable")
    network["ssh_connected"] = True
    issues = []
    if not host["root"]["exists"]:
        issues.append("root_missing")
    elif host["root"]["mode"] != "0700":
        issues.append("root_mode_invalid")
    if not all(host["environment"][key] for key in ("artifacts_match", "commit", "inputs_recorded")):
        issues.append("environment_invalid")
    if host["lsf_gpu_queue"] != "Open:Active":
        issues.append("gpu_queue_unavailable")
    if host["gpu"] is None:
        issues.append("gpu_query_failed")
    elif host["gpu"]["foreign_pids"]:
        issues.append("gpu_busy")
    if not host["drive_writable"]:
        issues.append("drive_unwritable")
    return dict(result, host=host, ok=not issues, reason=issues[0] if issues else None, issues=issues)


def _drive_status(run_id: str | None, config: Path) -> dict[str, Any]:
    remote = os.environ.get("TENNIS_LAB_DRIVE_REMOTE", DRIVE_ROOT).rstrip("/") + "/operations/meiji-ia"

    def rclone(*args: str) -> subprocess.CompletedProcess[str]:
        return run_text(["rclone", "--config", str(config), "--retries", "1", *args], timeout=20)

    listing = rclone(
        "lsf", remote, "--recursive", "--files-only", "--max-depth", "3",
        "--include", f"*/{run_id or '*'}/status.json",
    )
    if listing.returncode:
        raise ValueError("drive_list_failed")
    runs = []
    errors = []
    for item in sorted(set(listing.stdout.splitlines())):
        fields = item.split("/")
        if len(fields) != 3 or not LABEL.fullmatch(fields[0]) or not RUN_ID.fullmatch(fields[1]):
            continue
        session, run, name = fields
        if name != "status.json" or (run_id and run != run_id):
            continue
        directory = f"{remote}/{session}/{run}"
        record = rclone("cat", f"{directory}/status.json")
        try:
            value = json.loads(record.stdout)
            if record.returncode or value["session"] != session:
                raise ValueError
        except (ValueError, KeyError, TypeError):
            errors.append(f"record_unreadable:{session}/{run}")
            continue
        logs = {}
        if run_id:
            for name in ("stdout.log", "stderr.log", "job.log"):
                candidates = (name.replace(".log", ".tail.log"), name) if value.get("state") == "cancelled" else (name,)
                for candidate in candidates:
                    log = rclone("cat", "--tail", str(TAIL_BYTES), f"{directory}/{candidate}")
                    if log.returncode == 0:
                        logs[name] = log.stdout.splitlines()[-20:]
                        break
        runs.append({"run_id": run, "status": value, "logs": logs})
    runs.sort(key=lambda run: run["run_id"], reverse=True)
    return {"runs": runs, "lsf_jobs": None, "errors": errors}


def _display_status(data: dict[str, Any], source: str, run_id: str | None) -> dict[str, Any]:
    now = datetime.now(UTC)
    runs = []
    errors = data["errors"]
    for run in data["runs"]:
        value = run["status"]
        try:
            state = value["state"]
            if value["schema_version"] != 1 or value["run_id"] != run["run_id"] or state not in ACTIVE | TERMINAL:
                raise ValueError
            heartbeat = datetime.fromisoformat(value["heartbeat_at"].replace("Z", "+00:00"))
            age = max(0, int((now - heartbeat).total_seconds()))
        except (ValueError, KeyError, TypeError, AttributeError):
            errors.append(f"invalid_record:{run['run_id']}")
            continue
        runs.append(dict(
            run, recorded_state=state, heartbeat_age_seconds=age,
            state="unknown" if state in ACTIVE and age >= STALE_SECONDS else state,
        ))
    if data.get("root_exists") is False:
        errors.append("root_missing")
    if run_id and not runs:
        errors.append("run_not_found")
    return dict(data, ok=not errors, source=source, runs=runs)


def status(args: argparse.Namespace) -> dict[str, Any]:
    if args.via != "drive":
        try:
            data = _ssh_probe("status", args.root, args.run_id or "")
        except SshUnavailable:
            if args.via == "ssh":
                return {"ok": False, "source": "ssh", "reason": "ssh_unavailable"}
        else:
            return _display_status(data, "ssh", args.run_id)
    return _display_status(_drive_status(args.run_id, args.rclone_config), "drive", args.run_id)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("doctor")
    show = commands.add_parser("status")
    for command in (check, show):
        command.add_argument(
            "--root", default=os.environ.get("TENNIS_MEIJI_IA_ROOT", ""),
            help="absolute meiji-ia work root (default: server's /hpc_share/<user>)",
        )
    show.add_argument("--via", choices=("auto", "ssh", "drive"), default="auto")
    show.add_argument("--run-id")
    show.add_argument(
        "--rclone-config", type=lambda value: Path(value).expanduser(),
        default=os.environ.get("RCLONE_CONFIG") or Path.home() / DRIVE_CONFIG,
    )
    args = parser.parse_args()
    if args.root and not Path(args.root).is_absolute():
        parser.error("--root must be an absolute server path")
    if args.command == "status" and args.run_id and not RUN_ID.fullmatch(args.run_id):
        parser.error("invalid --run-id")
    try:
        result = doctor(args.root) if args.command == "doctor" else status(args)
    except (OSError, subprocess.TimeoutExpired):
        result = {"ok": False, "reason": "command_unavailable_or_timed_out"}
    except (ValueError, KeyError, TypeError) as exc:
        reason = str(exc) if str(exc) in {"remote_probe_failed", "invalid_ssh_response", "drive_list_failed"} else "invalid_response"
        result = {"ok": False, "reason": reason}
    print(json.dumps({"schema_version": 1, **result}, ensure_ascii=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
