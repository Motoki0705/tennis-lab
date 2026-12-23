"""Fixtures for .agents/ops tests: isolated state and a fake ``gh`` with on-disk state."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.support.agents_ops.runtime_dev import activate
from tests.support.agents_ops.runtime_dev import (
    runtime_dev_home as runtime_dev_home,
)
from tests.support.agents_ops.runtime_dev import (
    runtime_dev_launch as runtime_dev_launch,
)
from tests.support.d_capacity import fake_d_drive as fake_d_drive

# Ops modules resolve their code root at import, during collection.
activate()

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(autouse=True)
def _isolate_agent_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_d_drive: Path
) -> None:
    """No ops test may inherit the operator's state."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))
    for key in (
        "AGENT_RUNTIME_RUN_DIR",
        "AGENT_RUNTIME_TASK_ID",
        "AGENT_AUTO_MERGE",
    ):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def _isolate_herdr_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only explicit fake Herdr environments may reach an ops subprocess."""
    for key in tuple(os.environ):
        if key.startswith("HERDR_"):
            monkeypatch.delenv(key)


@pytest.fixture(autouse=True)
def _github_http_bridge(
    monkeypatch: pytest.MonkeyPatch, runtime_dev_launch: Path
) -> Iterator[None]:
    """Route issue reader HTTP to existing fake executable scenarios."""
    import importlib.util

    support = ROOT / "tests/support/agents_ops"
    monkeypatch.syspath_prepend(str(ROOT / ".agents/ops"))
    spec = importlib.util.spec_from_file_location(
        "github_http", support / "github_http.py"
    )
    assert spec is not None and spec.loader is not None
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    transport = importlib.import_module("issues.transport")
    monkeypatch.setattr(transport, "_API_URL", transport._API_URL)
    monkeypatch.setattr(transport, "_token", transport._token)
    monkeypatch.setattr(transport.HTTPClient, "request", transport.HTTPClient.request)
    monkeypatch.setattr(
        transport.HTTPClient, "request_response", transport.HTTPClient.request_response
    )
    monkeypatch.setenv("NO_PROXY", os.environ.get("NO_PROXY", ""))
    bridge = helper.install(transport)
    original = subprocess.Popen.__init__

    def launch(self: Any, *args: Any, **kwargs: Any) -> None:
        env = dict(kwargs.get("env") or os.environ)
        env["AGENTS_TEST_GITHUB_HTTP"] = "1"
        paths = [str(support / "http_bootstrap")]
        env["PYTHONPATH"] = os.pathsep.join([*paths, env.get("PYTHONPATH", "")])
        kwargs["env"] = env
        original(self, *args, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "__init__", launch)
    try:
        yield
    finally:
        bridge.close()


@pytest.fixture(scope="session")
def private_mount_namespace(tmp_path_factory: pytest.TempPathFactory) -> None:
    if shutil.which("unshare") is None or shutil.which("mount") is None:
        pytest.skip("Linux util-linux unshare/mount are unavailable")
    directory = tmp_path_factory.mktemp("private-bind-probe")
    probe = subprocess.run(
        [
            "unshare",
            "--user",
            "--map-root-user",
            "--mount",
            "--propagation",
            "private",
            sys.executable,
            "-c",
            "import subprocess,sys; subprocess.run(['mount','--bind',sys.argv[1],sys.argv[1]],check=True)",
            str(directory),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if probe.returncode:
        pytest.skip(
            f"private user/mount namespaces unavailable: {probe.stderr.strip()}"
        )
