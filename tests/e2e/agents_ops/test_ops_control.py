"""Public spin ops contracts using a disposable repo and fake user services."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
CLEANUP_TIMER = "tennis-lab-cleanup.timer"
CLEANUP = "tennis-lab-cleanup.service"
GIT_SYNC_TIMER = "tennis-lab-git-sync.timer"
STORAGE_TIMER = "tennis-lab-storage-tier.timer"
STORAGE = "tennis-lab-storage-tier.service"
STORAGE_NOTIFY = "tennis-lab-failure-notify@tennis-lab-storage-tier.service.service"
FAILURE_NOTIFY_TEMPLATE = "tennis-lab-failure-notify@.service"
D_CAPACITY = "tennis-lab-d-capacity.service"


@dataclass
class ControlEnv:
    repo: Path
    environment: dict[str, str]
    state_file: Path
    calls_file: Path

    def read(self) -> dict[str, Any]:
        data: dict[str, Any] = json.loads(self.state_file.read_text())
        return data

    def write(self, state: dict[str, Any]) -> None:
        self.state_file.write_text(json.dumps(state))

    def calls(self) -> list[list[str]]:
        if not self.calls_file.exists():
            return []
        return [json.loads(line) for line in self.calls_file.read_text().splitlines()]

    def run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "spin", "ops", *args],
            cwd=self.repo,
            env=self.environment,
            capture_output=True,
            text=True,
            check=False,
            timeout=20,
        )


@pytest.fixture
def control_factory(tmp_path: Path) -> Callable[[str], ControlEnv]:
    def make(name: str) -> ControlEnv:
        base = tmp_path / name
        repo = base / "repo"
        ops = repo / ".agents/ops"
        shutil.copytree(
            ROOT / ".agents/ops/ops_control",
            ops / "ops_control",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        (ops / "lib").mkdir()
        shutil.copy(ROOT / ".agents/ops/lib/git_environment.py", ops / "lib")
        shutil.copy(ROOT / ".agents/ops/lib/state_files.py", ops / "lib")
        shutil.copytree(
            ROOT / ".agents/ops/runtime",
            ops / "runtime",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        shutil.copy(ROOT / ".agents/ops/install_units.sh", ops)
        for job in (
            "cleanup",
            "board",
            "parent",
            "git_sync",
            "worktree_cleanup",
            "storage_tier",
            "d_capacity",
            "lib",
        ):
            shutil.copytree(ROOT / f".agents/ops/{job}/systemd", ops / job / "systemd")
        spin = repo / ".spin"
        spin.mkdir()
        shutil.copy(ROOT / ".spin/cmds.py", spin)
        (repo / "pyproject.toml").write_text(
            '[tool.spin]\npackage = "src"\n[tool.spin.commands]\n'
            'Ops = [".spin/cmds.py:ops", ".spin/cmds.py:worktrees"]\n'
        )
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        fake = Path(__file__).with_name("fake_ops_control.py").read_text()
        bin_dir = base / "bin"
        bin_dir.mkdir()
        for command in ("systemctl", "journalctl"):
            executable = bin_dir / command
            executable.write_text(f"#!{sys.executable}\n{fake}")
            executable.chmod(0o700)
        # The installed launcher, as a development launch of the copied checkout.
        launcher = bin_dir / "tl"
        launcher.write_text(
            f'#!/bin/sh\nexec "$TL_RUNTIME_HOME/bin/tl" --dev {shlex.quote(str(repo))} "$@"\n'
        )
        launcher.chmod(0o700)
        environment = {
            **os.environ,
            "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"],
            "XDG_CONFIG_HOME": str(base / "config"),
            "XDG_STATE_HOME": str(base / "state"),
            "FAKE_OPS_STATE": str(base / "fake-state.json"),
            "FAKE_OPS_CALLS": str(base / "calls.jsonl"),
        }
        control = ControlEnv(
            repo,
            environment,
            Path(environment["FAKE_OPS_STATE"]),
            Path(environment["FAKE_OPS_CALLS"]),
        )
        units = {}
        for path in ops.glob("*/systemd/*"):
            timer = path.suffix == ".timer"
            units[path.name] = {
                "FragmentPath": str(path),
                "ExecStart": next(
                    (
                        line.removeprefix("ExecStart=")
                        for line in path.read_text().splitlines()
                        if line.startswith("ExecStart=")
                    ),
                    "",
                ).replace("%h/projects/tennis-lab", str(repo)),
                "LoadState": "loaded",
                "UnitFileState": "disabled"
                if timer or path.name == D_CAPACITY
                else "static",
                "ActiveState": "inactive",
                "SubState": "dead",
                "Result": "" if timer else "success",
                "ExecMainStatus": "0",
                "NextElapseUSecRealtime": "Thu 2026-11-12 20:00:00 JST"
                if timer
                else "",
                "NextElapseUSecMonotonic": "0",
                "LastTriggerUSec": "",
            }
        units[STORAGE]["OnFailure"] = STORAGE_NOTIFY
        units[STORAGE_NOTIFY] = units[FAILURE_NOTIFY_TEMPLATE].copy()
        control.write({"units": units})
        return control

    return make


@pytest.fixture
def control(control_factory: Callable[[str], ControlEnv]) -> ControlEnv:
    return control_factory("control")


def checked(control: ControlEnv, *args: str) -> dict[str, Any]:
    result = control.run(*args)
    assert result.returncode == 0, result.stdout + result.stderr
    data: dict[str, Any] = json.loads(result.stdout)
    return data


def test_on_is_persistent_and_off_stops_only_the_target(control: ControlEnv) -> None:
    checked(control, "on", "cleanup")
    enabled = {
        unit
        for unit, data in control.read()["units"].items()
        if data["UnitFileState"] == "enabled"
    }
    assert enabled == {CLEANUP_TIMER}
    state = control.read()
    for unit in (CLEANUP_TIMER, CLEANUP, GIT_SYNC_TIMER):
        state["units"][unit]["ActiveState"] = "active"
    control.write(state)
    checked(control, "off", "cleanup")
    state = control.read()
    for unit in (CLEANUP_TIMER, CLEANUP):
        assert state["units"][unit]["ActiveState"] == "inactive"
    assert state["units"][GIT_SYNC_TIMER]["ActiveState"] == "active"
    mutations = [
        [Path(arg).name if arg.startswith(str(control.repo)) else arg for arg in call]
        for call in control.calls()
        if call[2] != "show"
    ]
    assert ["systemctl", "--user", "link", CLEANUP_TIMER] in mutations
    # Re-enabling works after disable has removed and relinked the unit source.
    checked(control, "on", "cleanup")


def test_status_distinguishes_enablement_activity_result_and_schedule(
    control: ControlEnv,
) -> None:
    state = control.read()
    state["units"][CLEANUP_TIMER].update(UnitFileState="enabled", ActiveState="active")
    state["units"][CLEANUP].update(Result="exit-code", ExecMainStatus="17")
    control.write(state)
    data = checked(control, "status")
    assert {row["target"] for row in data["targets"]} == {
        "cleanup",
        "parent-publications",
        "git-sync",
        "worktree-cleanup",
        "storage-tier",
        "d-capacity",
    }
    cleanup = next(row for row in data["targets"] if row["target"] == "cleanup")
    units = {unit["unit"]: unit for unit in cleanup["units"]}
    assert units[CLEANUP_TIMER]["unit_file_state"] == "enabled"
    assert units[CLEANUP_TIMER]["active_state"] == "active"
    assert units[CLEANUP_TIMER]["next_elapse_realtime"] == "Thu 2026-11-12 20:00:00 JST"
    assert units[CLEANUP]["active_state"] == "inactive"
    assert units[CLEANUP]["last_result"] == "exit-code"
    assert units[CLEANUP]["exec_main_status"] == "17"
    assert units[CLEANUP]["next_elapse_realtime"] is None


@pytest.mark.parametrize(
    "exit_status,result,expected",
    [
        (75, "exit-code", "skipped"),
        (75, "success", "skipped"),
        (2, "exit-code", "failed"),
        (75, "signal", "failed"),
    ],
)
def test_git_sync_status_distinguishes_skip_from_failure(
    control: ControlEnv, exit_status: int, result: str, expected: str
) -> None:
    service = "tennis-lab-git-sync.service"
    state = control.read()
    state["units"][service].update(
        ActiveState="failed",
        SubState="failed",
        Result=result,
        ExecMainStatus=str(exit_status),
    )
    control.write(state)
    data = checked(control, "status", "git-sync")
    unit = next(u for u in data["targets"][0]["units"] if u["unit"] == service)
    assert unit["last_outcome"] == expected
    assert unit["active_state"] == "failed"  # Keep the manager's raw evidence.
    source = control.repo / ".agents/ops/git_sync/systemd" / service
    assert "75" in next(
        line.partition("=")[2].split()
        for line in source.read_text().splitlines()
        if line.startswith("SuccessExitStatus=")
    )


@pytest.mark.parametrize("mode", ["bus_unreachable", "manager_missing"])
@pytest.mark.parametrize("action", ["status", "on", "off", "install", "run"])
def test_unavailable_manager_is_an_error_before_mutations(
    control: ControlEnv,
    mode: str,
    action: str,
) -> None:
    state = control.read()
    state["manager"] = mode
    control.write(state)
    result = control.run(action, "cleanup")
    assert result.returncode != 0
    data = json.loads(result.stdout)
    assert data["manager"] == "unavailable"
    assert "loginctl enable-linger" in data["error"]
    assert data["targets"] == []
    assert control.calls() == [
        ["systemctl", "--user", "show", "--property=Version", "--value"]
    ]
    assert not Path(control.environment["XDG_CONFIG_HOME"]).exists()


@pytest.mark.parametrize("residue", ["timer-active", "timer-enabled", "service-active"])
def test_off_reports_residual_units(control: ControlEnv, residue: str) -> None:
    state = control.read()
    for unit in (CLEANUP_TIMER, CLEANUP):
        state["units"][unit]["ActiveState"] = "active"
    unit = CLEANUP if residue == "service-active" else CLEANUP_TIMER
    if residue == "timer-enabled":
        state["sticky_enabled"] = [unit]
        state["units"][unit]["UnitFileState"] = "enabled"
    else:
        state["sticky_active"] = [unit]
    control.write(state)
    result = control.run("off", "cleanup")
    assert result.returncode != 0
    data = json.loads(result.stdout)
    assert data["outcome"] == "partial_failure"
    assert any(unit in error for error in data["targets"][0]["errors"])


def test_failed_disable_still_stops_the_service(control: ControlEnv) -> None:
    state = control.read()
    state["units"][CLEANUP]["ActiveState"] = "active"
    state["fail_commands"] = [f"disable:{CLEANUP_TIMER}"]
    control.write(state)
    result = control.run("off", "cleanup")
    assert result.returncode != 0
    assert "fake unit operation failed" in result.stdout
    calls = control.calls()
    disable = calls.index(["systemctl", "--user", "disable", "--now", CLEANUP_TIMER])
    assert calls.index(["systemctl", "--user", "stop", CLEANUP]) > disable
    assert control.read()["units"][CLEANUP]["ActiveState"] == "inactive"


def test_manager_loss_during_mutation_stays_unavailable(control: ControlEnv) -> None:
    state = control.read()
    state["lose_bus_after_mutation"] = True
    control.write(state)
    result = control.run("on", "cleanup")
    assert result.returncode != 0
    data = json.loads(result.stdout)
    assert data["manager"] == data["outcome"] == "unavailable"
    assert "loginctl enable-linger" in data["error"]
    assert control.read()["units"][CLEANUP_TIMER]["UnitFileState"] == "enabled"


@pytest.mark.parametrize("reconnect", [True, False], ids=["transient", "persistent"])
def test_off_manager_loss_keeps_the_report_and_attempts_all_stops(
    control: ControlEnv, reconnect: bool
) -> None:
    state = control.read()
    for unit in (CLEANUP_TIMER, CLEANUP):
        state["units"][unit]["ActiveState"] = "active"
    state["units"][CLEANUP_TIMER]["UnitFileState"] = "enabled"
    trigger = ["systemctl", "--user", "disable", "--now", CLEANUP_TIMER]
    state["lose_bus_after_call"] = trigger
    if reconnect:
        # Fail the next unit operation and its manager probe, then reconnect.
        state["bus_failures_remaining"] = 2
    control.write(state)
    result = control.run("off", "cleanup")
    calls = control.calls()
    assert calls.index(["systemctl", "--user", "stop", CLEANUP]) > calls.index(trigger)
    assert result.returncode != 0, result.stdout + result.stderr
    data = json.loads(result.stdout)
    assert data["manager"] == data["outcome"] == "unavailable"
    assert "loginctl enable-linger" in data["error"]
    (report,) = data["targets"]
    assert report["target"] == "cleanup"
    assert report["outcome"] == "unavailable"
    assert any("loginctl enable-linger" in error for error in report["errors"])
    if reconnect:
        assert report["units"]  # Keep the evidence obtained after reconnection.
    else:
        assert control.read()["units"][CLEANUP]["ActiveState"] == "active"


def test_incomplete_unit_properties_never_imply_inactive(control: ControlEnv) -> None:
    state = control.read()
    state["omit_properties"] = ["ActiveState"]
    control.write(state)
    result = control.run("status", "cleanup")
    assert result.returncode != 0
    assert "missing systemd properties: ActiveState" in result.stdout
    assert json.loads(result.stdout)["targets"][0]["units"] == []


@pytest.mark.parametrize(
    "target",
    [
        "cleanup",
        "parent-publications",
        "git-sync",
        "worktree-cleanup",
        "storage-tier",
    ],
)
def test_run_starts_only_oneshot_without_enabling_timer(
    control: ControlEnv, target: str
) -> None:
    checked(control, "run", target)
    prefix = {
        "cleanup": "tennis-lab-cleanup",
        "parent-publications": "tennis-lab-parent-publications",
        "git-sync": "tennis-lab-git-sync",
        "worktree-cleanup": "tennis-lab-worktree-cleanup",
        "storage-tier": "tennis-lab-storage-tier",
    }[target]
    assert ["systemctl", "--user", "start", prefix + ".service"] in control.calls()
    assert control.read()["units"][prefix + ".timer"]["UnitFileState"] == "disabled"
    assert not any("enable" in call for call in control.calls())


@pytest.mark.parametrize(
    "args",
    [
        ("run", "d-capacity"),
        ("on",),
        ("on", "unknown"),
        ("off", "cleanup", "--dry-run"),
    ],
)
def test_invalid_actions_have_no_side_effects(
    control: ControlEnv, args: tuple[str, ...]
) -> None:
    assert control.run(*args).returncode == 2
    assert control.calls() == []


def test_git_sync_controls_real_registered_timer_and_stops_running_service(
    control: ControlEnv,
) -> None:
    timer, service = "tennis-lab-git-sync.timer", "tennis-lab-git-sync.service"
    checked(control, "on", "git-sync")
    state = control.read()
    assert state["units"][timer]["UnitFileState"] == "enabled"
    assert state["units"][timer]["ActiveState"] == "active"
    state["units"][service]["ActiveState"] = "active"
    control.write(state)
    checked(control, "off", "git-sync")
    state = control.read()
    assert state["units"][timer]["UnitFileState"] == "linked"
    assert state["units"][service]["ActiveState"] == "inactive"
    assert all(
        state["units"][name]["UnitFileState"] != "enabled"
        for name in (CLEANUP_TIMER, CLEANUP, STORAGE_TIMER)
    )
    source = control.repo / ".agents/ops/git_sync/systemd" / timer
    assert "OnCalendar=*-*-* *:00,30:00 Asia/Tokyo" in source.read_text()
    assert "Persistent=true" in source.read_text()


def test_install_preview_and_update_never_enable_or_start(control: ControlEnv) -> None:
    preview = control.run("install", "--dry-run")
    assert preview.returncode == 0, preview.stderr
    assert control.calls() == []
    config = Path(control.environment["XDG_CONFIG_HOME"]) / "systemd/user"
    assert not config.exists()
    result = control.run("install")
    assert result.returncode == 0, result.stderr
    for source in (control.repo / ".agents/ops").glob("*/systemd/*"):
        assert (config / source.name).resolve() == source
    unit = config / CLEANUP_TIMER
    unit.unlink()
    unit.symlink_to(control.repo / "obsolete-source")
    assert control.run("install").returncode == 0
    assert (
        unit.resolve() == control.repo / ".agents/ops/cleanup/systemd" / CLEANUP_TIMER
    )
    mutations = [call for call in control.calls() if call[2] != "show"]
    assert mutations == [["systemctl", "--user", "daemon-reload"]] * 2


def test_targeted_install_links_only_the_target_units(control: ControlEnv) -> None:
    result = control.run("install", "cleanup")
    assert result.returncode == 0, result.stderr
    config = Path(control.environment["XDG_CONFIG_HOME"]) / "systemd/user"
    assert {path.name for path in config.iterdir()} == {CLEANUP_TIMER, CLEANUP}


def test_status_file_is_reported_as_last_run_and_never_read_leniently(
    control: ControlEnv,
) -> None:
    target = "git-sync"
    assert checked(control, "status", target)["targets"][0]["last_run"] is None
    state = (
        Path(control.environment["XDG_STATE_HOME"])
        / "tennis-lab-agents/git-sync/status.json"
    )
    state.parent.mkdir(parents=True)
    record = {"schema_version": 1, "outcome": "updated"}
    state.write_text(json.dumps(record))
    assert checked(control, "status", target)["targets"][0]["last_run"] == record
    state.write_text('{"schema_version":1,')
    result = control.run("status", target)
    assert result.returncode != 0
    failed = json.loads(result.stdout)["targets"][0]
    assert any("job status" in error for error in failed["errors"])
    assert "last_run" not in failed


@pytest.mark.parametrize(
    "target,expected",
    [
        ("cleanup", {CLEANUP_TIMER, CLEANUP}),
        ("git-sync", {"tennis-lab-git-sync.timer", "tennis-lab-git-sync.service"}),
        (
            "storage-tier",
            {STORAGE_TIMER, STORAGE, STORAGE_NOTIFY},
        ),
    ],
)
def test_logs_selects_exact_user_units_even_without_manager(
    control: ControlEnv,
    target: str,
    expected: set[str],
) -> None:
    state = control.read()
    state.update(manager="bus_unreachable", journal_exit=9)
    control.write(state)
    result = control.run("logs", target, "--lines", "17", "--follow")
    assert result.returncode == 9
    (call,) = control.calls()
    assert call[:5] == ["journalctl", "--user", "--lines", "17", "--follow"]
    assert set(call[6::2]) == expected


@pytest.mark.parametrize("kind", ["timer", "service"])
def test_new_target_only_needs_registry_entry_and_unit_files(
    control: ControlEnv, kind: str
) -> None:
    ops = control.repo / ".agents/ops"
    registry = ops / "ops_control/targets.py"
    with registry.open("a") as stream:
        stream.write(
            f'\nTARGETS["future"] = {kind}_target("future", "tennis-lab-future")\n'
        )
    state = control.read()
    for suffix in ("timer", "service") if kind == "timer" else ("service",):
        source = ops / f"future/systemd/tennis-lab-future.{suffix}"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("[Unit]\n")
        state["units"][source.name] = {
            **state["units"][CLEANUP_TIMER if suffix == "timer" else CLEANUP],
            "FragmentPath": str(source),
            "UnitFileState": "disabled",
        }
    control.write(state)
    assert control.run("install", "future").returncode == 0
    checked(control, "on", "future")
    assert checked(control, "status", "future")["targets"][0]["kind"] == kind
    if kind == "timer":
        checked(control, "run", "future")
    else:
        assert control.run("run", "future").returncode == 2
    assert control.run("logs", "future").returncode == 0
    checked(control, "off", "future")
    config = Path(control.environment["XDG_CONFIG_HOME"]) / "systemd/user"
    for source in (ops / "future/systemd").iterdir():
        assert (config / source.name).is_symlink()
        assert (config / source.name).resolve() == source


def test_parent_publications_timer_installs_without_starting(
    control: ControlEnv,
) -> None:
    target, unit = "parent-publications", "tennis-lab-parent-publications"
    calendar, command = "*:0/5", "maintain-publications"
    result = control.run("install", target)
    assert result.returncode == 0, result.stderr
    config = Path(control.environment["XDG_CONFIG_HOME"]) / "systemd/user"
    assert {p.name for p in config.iterdir()} == {
        f"{unit}.service",
        f"{unit}.timer",
    }
    timer = (config / f"{unit}.timer").read_text()
    service = (config / f"{unit}.service").read_text()
    assert f"OnCalendar={calendar}" in timer and "Persistent=true" in timer
    assert "Type=oneshot" in service and command in service
    assert "ExecStart=%h/.local/bin/tl parent " in service
    assert "TimeoutStartSec=130s" in service
    assert "TimeoutStopSec=10s" in service
    assert any(
        line.startswith("ExecStopPost=%h/.local/bin/tl parent ")
        and line.endswith("maintain-publications --service-exit")
        for line in service.splitlines()
    )
    assert "PYTHONPATH" not in service
    assert [call for call in control.calls() if call[2] != "show"] == [
        ["systemctl", "--user", "daemon-reload"]
    ]


def test_parent_publications_run_reports_a_failed_service(control: ControlEnv) -> None:
    state = control.read()
    state["fail_commands"] = ["start:tennis-lab-parent-publications.service"]
    control.write(state)
    result = control.run("run", "parent-publications")
    assert result.returncode == 1
    output = json.loads(result.stdout)
    target = output["targets"][0]
    assert target["outcome"] == "partial_failure"
    assert target["errors"]


def test_worktree_cleanup_timer_public_controls_and_tokyo_schedule(
    control: ControlEnv,
) -> None:
    target = "worktree-cleanup"
    stem = "tennis-lab-worktree-cleanup"
    assert control.run("install", target).returncode == 0
    checked(control, "on", target)
    data = checked(control, "status", target)
    assert {unit["unit"] for unit in data["targets"][0]["units"]} == {
        stem + ".timer",
        stem + ".service",
    }
    assert control.run("logs", target).returncode == 0
    checked(control, "off", target)
    assert ["systemctl", "--user", "stop", stem + ".service"] in control.calls()
    source = control.repo / ".agents/ops/worktree_cleanup/systemd"
    timer = (source / (stem + ".timer")).read_text()
    assert "OnCalendar=*-*-* 04:30:00 Asia/Tokyo" in timer
    assert "RandomizedDelaySec" not in timer
    assert "Persistent=true" in timer
    service = (source / (stem + ".service")).read_text()
    assert "ExecStart=%h/.local/bin/tl worktree-cleanup cleanup" in service
    assert "KillMode=control-group" in service


def test_storage_timer_installs_failure_notification_and_enables_only_timer(
    control: ControlEnv,
) -> None:
    assert control.run("install", "storage-tier").returncode == 0
    config = Path(control.environment["XDG_CONFIG_HOME"]) / "systemd/user"
    assert {path.name for path in config.iterdir()} == {
        STORAGE_TIMER,
        STORAGE,
        FAILURE_NOTIFY_TEMPLATE,
    }
    service_body = (config / STORAGE).read_text()
    assert "OnFailure=tennis-lab-failure-notify@%n.service" in service_body.splitlines()
    assert "ExecStart=%h/.local/bin/tl storage-tier cycle" in service_body
    assert (
        "ExecStart=%h/.local/bin/tl notify-unit-failure -- %i"
        in (config / FAILURE_NOTIFY_TEMPLATE).read_text()
    )
    timer_body = (config / STORAGE_TIMER).read_text()
    assert "OnCalendar=*-*-* 05:30:00 Asia/Tokyo" in timer_body
    assert "Persistent=true" in timer_body
    checked(control, "status", "storage-tier")
    checked(control, "on", "storage-tier")
    assert [call for call in control.calls() if call[2] == "enable"] == [
        ["systemctl", "--user", "enable", "--now", STORAGE_TIMER]
    ]
    checked(control, "off", "storage-tier")


@pytest.mark.parametrize(
    ("on_failure", "load_state", "reason"),
    [
        (STORAGE_NOTIFY, "not-found", "load_state=not-found"),
        (STORAGE_NOTIFY, "masked", "load_state=masked"),
        (f"{STORAGE_NOTIFY}-old", "loaded", "OnFailure"),
    ],
    ids=["missing-template", "masked-instance", "wrong-on-failure"],
)
def test_storage_timer_refuses_unavailable_failure_notification(
    control: ControlEnv, on_failure: str, load_state: str, reason: str
) -> None:
    state = control.read()
    state["units"][STORAGE]["OnFailure"] = on_failure
    state["units"][STORAGE_NOTIFY]["LoadState"] = load_state
    control.write(state)
    for action in ("on", "status"):
        result = control.run(action, "storage-tier")
        assert result.returncode == 1, result.stdout + result.stderr
        data = json.loads(result.stdout)
        assert data["outcome"] == "partial_failure"
        assert any(
            STORAGE_NOTIFY in error and reason in error
            for error in data["targets"][0]["errors"]
        )
    assert all(call[2] == "show" for call in control.calls())
    timer = control.read()["units"][STORAGE_TIMER]
    assert (timer["UnitFileState"], timer["ActiveState"]) == ("disabled", "inactive")


def test_other_registered_timers_require_their_failure_notification(
    control: ControlEnv,
) -> None:
    registry = control.repo / ".agents/ops/ops_control/targets.py"
    with registry.open("a") as stream:
        stream.write(
            '\nTARGETS["cleanup"] = timer_target("cleanup", "tennis-lab-cleanup", '
            "notify_on_failure=True)\n"
        )
    state = control.read()
    handler = "tennis-lab-failure-notify@tennis-lab-cleanup.service.service"
    state["units"][CLEANUP]["OnFailure"] = handler
    state["units"][handler] = {
        **state["units"][FAILURE_NOTIFY_TEMPLATE],
        "LoadState": "not-found",
    }
    control.write(state)
    result = control.run("on", "cleanup")
    assert result.returncode == 1, result.stdout + result.stderr
    assert f"{handler}: load_state=not-found" in result.stdout
    assert all(call[2] == "show" for call in control.calls())


def test_d_capacity_installs_and_controls_the_watchdog(
    control: ControlEnv,
) -> None:
    target, unit = "d-capacity", "tennis-lab-d-capacity.service"
    result = control.run("install", target)
    assert result.returncode == 0, result.stderr
    linked = Path(control.environment["XDG_CONFIG_HOME"]) / "systemd/user" / unit
    assert linked.is_symlink()
    assert "ExecStart=%h/.local/bin/tl d-capacity-watchdog\n" in linked.read_text()
    checked(control, "on", target)
    assert control.read()["units"][unit]["ActiveState"] == "active"
    assert control.run("logs", target).returncode == 0
    checked(control, "off", target)
