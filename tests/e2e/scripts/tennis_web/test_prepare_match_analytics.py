"""Exercise the preparation shell entry point with controlled Docker races."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_manifest import generate_match_manifest
from tests.support.tennis_scene.analytics_ingest import write_fixture_annotation
from tests.support.tennis_scene.auto_match import auto_observations

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "scripts" / "prepare_match_analytics.sh"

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
    if not (root / "started").exists():
        sys.exit("Error: No such container: " + args[-1])
    labels = json.loads((root / "created").read_text())
    print(json.dumps([{
        "Id": container_id, "Name": "/isolated-test", "State": {"Running": True},
        "Config": {"Labels": labels},
        "NetworkSettings": {"Ports": {"5432/tcp": [{"HostIp": "127.0.0.1", "HostPort": "32831"}]}},
        "Mounts": [{"Destination": "/var/lib/postgresql/data", "Type": "volume", "Name": "isolated-test", "RW": True}],
    }]))
if args[:2] == ["volume", "inspect"]:
    if not (root / "created").exists():
        sys.exit(f"Error response from daemon: get {args[-1]}: no such volume")
    labels = json.loads((root / "created").read_text())
    if scenario == "foreign_volume":
        labels["org.tennis-lab.tennis-web.instance"] = "other"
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
    (root / "started").touch()
    if scenario == "replaced_settings":
        settings = Path(os.environ["FAKE_INPUT_SETTINGS"])
        config = json.loads(settings.read_bytes())
        config["first_server"] = "B" if config["first_server"] == "A" else "A"
        settings.write_text(json.dumps(config))
elif args[0] == "exec" and "pg_isready" in args:
    pass
elif args[:2] == ["exec", "-i"] and "CREATE DATABASE tennis_analytics" in args:
    # The original container disappeared after reviewed setup.
    assert (root / "reviewed_completed").exists()
    sys.exit(73 if args[2] == container_id else 0)
elif args[:2] != ["container", "inspect"]:
    sys.exit("Unexpected Docker command")
"""

BASH = """#!/bin/bash
if [[ $1 == src/tennis_web/deployment/build-match.sh ]]; then
    [[ $TENNIS_WEB_DB_CONTAINER_ID == {container_id} ]] || exit 69
    [[ $2 == "$FAKE_MATCH_DIRECTORY" && $3 == --prepare ]] || exit 68
    touch "$FAKE_DOCKER_ROOT/reviewed_completed"
else
    exec /bin/bash "$@"
fi
"""


def _prepare(
    tmp_path: Path, scenario: str, *options: str, settings_override: str | None = None,
) -> subprocess.CompletedProcess[str]:
    match, _, _, _, _, settings = auto_observations(tmp_path / "inputs with spaces")
    layout = MatchLayout(match)
    clip = json.loads(layout.clip_json("clip_000").read_bytes())
    auto = json.loads(settings.read_bytes())
    write_fixture_annotation(match, {
        "match": {"sides": {"A": "A", "B": "B"}, "rules": auto["rules"], "first_server": auto["first_server"]},
        "sources": [
            {"camera_id": camera, "path": layout.relative(layout.raw_video(camera)), "offset_sec": 0}
            for camera in clip["camera_ids"]
        ],
        "clips": [{
            "name": "clip_000", "start_sec": clip["global_start_sec"],
            "end_sec": clip["global_end_sec"], "score": None,
        }],
    })
    generate_match_manifest(match)
    docker = tmp_path / "docker"
    docker.write_text(f"#!{sys.executable}\n" + DOCKER)
    docker.chmod(0o755)
    fake_bash = tmp_path / "bash"
    fake_bash.write_text(BASH.format(container_id="c" * 64))
    fake_bash.chmod(0o755)
    out = tmp_path / "receipts"
    return subprocess.run(
        [
            "/bin/bash", SCRIPT, match, settings,
            settings_override or sha256(settings.read_bytes()).hexdigest(), *options,
        ],
        cwd=ROOT,
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "FAKE_DOCKER_ROOT": str(tmp_path),
            "FAKE_DOCKER_SCENARIO": scenario,
            "FAKE_MATCH_DIRECTORY": os.path.relpath(match, ROOT),
            "FAKE_INPUT_SETTINGS": str(settings),
            "OUT": str(out),
            "TENNIS_WEB_DB_CONTAINER": "isolated-test",
            "TENNIS_WEB_DB_OWNER": "test-owner",
        },
        timeout=120,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("scenario", ["foreign_volume", "replaced_container"])
def test_prepare_keeps_the_created_docker_resources(
    scenario: str, tmp_path: Path
) -> None:
    options = ("--complete",) if scenario == "replaced_container" else ()
    result = _prepare(tmp_path, scenario, *options)
    out = tmp_path / "receipts"
    commands = [
        json.loads(line) for line in (tmp_path / "commands").read_text().splitlines()
    ]
    if scenario == "foreign_volume":
        assert result.returncode == 1, result.stderr
        assert "volume was not created" in result.stderr
        assert commands[:2] == [
            ["container", "inspect", "isolated-test"],
            ["volume", "inspect", "isolated-test"],
        ]
        assert commands[2][:2] == ["volume", "create"]
        assert not any(command[0] in ("create", "start", "rm") or command[:2] == ["volume", "rm"] for command in commands)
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
        assert "build-match.sh" in (out / "commands.sh").read_text()
        assert (out / "reviewed-prepare.seconds").is_file()
        assert not (out / "outputs.sha256").exists()


def test_complete_preserves_previous_receipts(tmp_path: Path) -> None:
    output = tmp_path / "receipts" / "outputs.sha256"
    statistics = output.parent / "reviewed" / "statistics.json"
    statistics.parent.mkdir(parents=True)
    statistics.write_text('{"generation":"previous"}\n')
    output.write_text("previous checksums\n")

    result = _prepare(tmp_path, "replaced_container", "--complete")

    assert result.returncode == 1
    assert "new output directory" in result.stderr
    assert output.read_text() == "previous checksums\n"
    assert json.loads(statistics.read_text()) == {"generation": "previous"}
    assert not (output.parent / "database.json").exists()
    assert not (tmp_path / "commands").exists()


def test_prepare_rejects_a_changed_auto_settings_file(tmp_path: Path) -> None:
    result = _prepare(tmp_path, "replaced_container", settings_override="0" * 64)

    assert result.returncode == 1
    assert "settings SHA-256 mismatch" in result.stderr
    assert not (tmp_path / "commands").exists()


def test_prepare_keeps_the_pinned_settings_after_source_replacement(tmp_path: Path) -> None:
    from src.tennis_scene.analytics.ingest.auto import read_settings

    result = _prepare(tmp_path, "replaced_settings", "--complete")
    assert result.returncode == 73, result.stderr
    [snapshot] = (tmp_path / "receipts").glob("auto-settings-*.json")
    pin = snapshot.stem.removeprefix("auto-settings-")
    original = read_settings(snapshot, expected_sha256=pin)
    replaced = tmp_path / "inputs with spaces" / "settings.json"
    assert read_settings(replaced).match.first_server != original.match.first_server
    with pytest.raises(ValueError, match="Automatic scoring settings SHA-256 mismatch"):
        read_settings(replaced, expected_sha256=pin)
