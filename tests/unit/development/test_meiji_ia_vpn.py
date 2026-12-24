"""Exercise the WSL VPN command without touching a real desktop or network."""

from __future__ import annotations

import importlib
import subprocess
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "scripts"))
    module = importlib.import_module("meiji_ia")
    monkeypatch.setattr(module, "_ssh_target", Mock(return_value=("example.invalid", 22)))
    monkeypatch.setattr(module, "_network_checks", Mock(return_value=(False, False)))
    monkeypatch.setattr(module, "run_text", Mock())
    monkeypatch.setattr(module, "time", Mock())
    return module


def test_connect_verifies_ssh_after_windows_and_wsl_route_recovery(cli: ModuleType) -> None:
    cli._network_checks.side_effect = [(False, False), (True, False), (True, True)]
    cli.time.monotonic.return_value = 0
    cli.run_text.return_value.returncode = 0
    assert cli.vpn("connect") == {"ok": True, "started": True, "reason": None}
    windows, ssh = cli.run_text.call_args_list
    assert windows.args[0][0] == "powershell.exe"
    assert windows.args[0][-1].endswith("} connect")
    assert ssh.args[0][-2:] == ["meiji-ia", "true"]
    assert "BatchMode=yes" in ssh.args[0]


def test_no_second_click_when_adapter_is_up_but_wsl_has_no_route(cli: ModuleType) -> None:
    cli.time.monotonic.side_effect = [0, 26]
    cli.run_text.return_value.returncode = 0
    assert cli.vpn("connect") == {"ok": False, "started": True, "reason": "vpn_route_unavailable"}
    cli.run_text.assert_called_once()


@pytest.mark.parametrize(
    ("code", "reason"),
    [(11, "vpn_profile_mismatch"), (12, "vpn_adapter_state_conflict"),
     (13, "vpn_button_not_found"), (14, "vpn_connection_pending"), (17, "vpn_login_required")],
)
def test_windows_failure_stops_before_ssh_and_hides_diagnostics(cli: ModuleType, code: int, reason: str) -> None:
    cli.run_text.return_value = subprocess.CompletedProcess([], code, stdout="private", stderr="private")
    assert cli.vpn("connect") == {"ok": False, "reason": reason}
    cli.run_text.assert_called_once()


def test_existing_route_with_failed_auth_does_not_start_vpn(cli: ModuleType) -> None:
    cli._network_checks.return_value = (True, True)
    cli.run_text.return_value.returncode = 255
    assert cli.vpn("connect") == {"ok": False, "started": False, "reason": "ssh_unavailable"}
    cli.run_text.assert_called_once()
    assert cli.run_text.call_args.args[0][0] == "ssh"


def test_missing_ssh_alias_never_opens_forticlient(cli: ModuleType) -> None:
    cli._ssh_target.return_value = ("meiji-ia", 22)
    assert cli.vpn("connect") == {"ok": False, "reason": "ssh_config_invalid"}
    cli.run_text.assert_not_called()


def test_disconnect_requires_windows_confirmation(cli: ModuleType) -> None:
    cli.run_text.return_value.returncode = 15
    assert cli.vpn("disconnect") == {"ok": False, "reason": "vpn_disconnect_unconfirmed"}
    cli.run_text.assert_called_once()
    assert cli.run_text.call_args.args[0][-1].endswith("} disconnect")
