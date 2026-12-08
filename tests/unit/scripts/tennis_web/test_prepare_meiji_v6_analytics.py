"""Exercise the preparation shell entry point with controlled Docker races."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "scripts" / "prepare_meiji_v6_analytics.sh"

DOCKER = r"""
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
root = Path(os.environ["FAKE_DOCKER_ROOT"])
container_id = "c" * 64
scenario = os.environ["FAKE_DOCKER_SCENARIO"]
with (root / "commands").open("a") as log:
    print(json.dumps(args), file=log)

if args[:2] == ["container", "inspect"]:
    sys.exit(1)
if args[:2] == ["volume", "inspect"]:
    if not (root / "created").exists():
        sys.exit(1)
    labels = json.loads((root / "created").read_text())
    if scenario == "foreign_volume":
        labels["org.tennis-lab.tennis-web.v6-instance"] = "other"
    print(json.dumps([{"Labels": labels}]))
elif args[:2] == ["volume", "create"]:
    labels = dict(args[i + 1].split("=", 1) for i, arg in enumerate(args) if arg == "--label")
    (root / "created").write_text(json.dumps(labels))
    print(args[-1])
elif args[0] == "create":
    print(container_id)
elif args[0] == "port":
    print("127.0.0.1:32831")
elif args[0] == "start":
    pass
elif args[0] == "exec" and "pg_isready" in args:
    pass
elif args[:2] == ["exec", "-i"] and "CREATE DATABASE tennis_analytics" in args:
    # The original container disappeared after reviewed setup.
    assert (root / "reviewed_completed").exists()
    sys.exit(73 if args[2] == container_id else 0)
else:
    sys.exit("Unexpected Docker command")
"""

BASH = """#!/bin/bash
if [[ $1 == src/tennis_web/deployment/build-v6.sh ]]; then
    [[ $TENNIS_WEB_DB_CONTAINER_ID == {container_id} ]] || exit 69
    touch "$FAKE_DOCKER_ROOT/reviewed_completed"
else
    exec /bin/bash "$@"
fi
"""


def _prepare(
    tmp_path: Path, scenario: str, *args: str
) -> subprocess.CompletedProcess[str]:
    docker = tmp_path / "docker"
    docker.write_text(f"#!{sys.executable}\n" + DOCKER)
    docker.chmod(0o755)
    fake_bash = tmp_path / "bash"
    fake_bash.write_text(BASH.format(container_id="c" * 64))
    fake_bash.chmod(0o755)
    return subprocess.run(
        ["/bin/bash", SCRIPT, *args],
        cwd=ROOT,
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "FAKE_DOCKER_ROOT": str(tmp_path),
            "FAKE_DOCKER_SCENARIO": scenario,
            "DATA_ROOT": str(tmp_path),
            "C16_PLAYER": str(tmp_path),
            "OUT": str(tmp_path / "receipts"),
            "TENNIS_WEB_DB_CONTAINER": "isolated-test",
            "TENNIS_WEB_DB_OWNER": "test-owner",
        },
        timeout=15,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("scenario", ["foreign_volume", "replaced_container"])
def test_prepare_keeps_the_created_docker_resources(
    scenario: str, tmp_path: Path
) -> None:
    args = ("--complete",) if scenario == "replaced_container" else ()
    result = _prepare(tmp_path, scenario, *args)
    out = tmp_path / "receipts"
    commands = [
        json.loads(line) for line in (tmp_path / "commands").read_text().splitlines()
    ]
    if scenario == "foreign_volume":
        assert result.returncode == 1, result.stderr
        assert "volume was not created" in result.stderr
        assert [command[0] for command in commands] == [
            "container",
            "volume",
            "volume",
            "create",
            "volume",
        ]
        assert not (out / "database.json").exists()
    else:
        assert result.returncode == 73, result.stderr
        [sql] = [
            command
            for command in commands
            if "CREATE DATABASE tennis_analytics" in command
        ]
        assert sql[2] == "c" * 64
        assert commands[-1] == sql
        assert (
            json.loads((out / "database.json").read_text())["container_id"] == "c" * 64
        )
        assert not (out / "outputs.sha256").exists()


def test_complete_rejects_previous_outputs_before_creating_db(tmp_path: Path) -> None:
    out = tmp_path / "receipts"
    statistics = out / "reviewed" / "statistics.json"
    statistics.parent.mkdir(parents=True)
    old_statistics = '{"generation":"previous"}\n'
    old_manifest = "previous run manifest\n"
    statistics.write_text(old_statistics)
    (out / "outputs.sha256").write_text(old_manifest)

    result = _prepare(tmp_path, "replaced_container", "--complete")

    assert result.returncode == 1, result.stderr
    assert "new output directory" in result.stderr
    assert statistics.read_text() == old_statistics
    assert (out / "outputs.sha256").read_text() == old_manifest
    assert not (tmp_path / "created").exists()
    assert not (out / "database.json").exists()
