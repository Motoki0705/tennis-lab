import json
import subprocess
import sys
from pathlib import Path

import pytest

RUN = (
    Path(__file__).resolve().parents[5]
    / "knowledge/runs/run-meiji-player-model-comparison"
)
PARITY_REASON = "PT32計測はスコープ外（ユーザー判断 2026-11-25）"


def test_queue_suite_runs_only_pt16_and_trt16(tmp_path, monkeypatch):
    interpreter = tmp_path / ".venv/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "with Path('invocations.jsonl').open('a') as handle:\n"
        "    handle.write(json.dumps(args) + '\\n')\n"
        "if 'export' in args or 'build' in args:\n"
        "    engine = Path(args[args.index('--engine-dir') + 1])\n"
        "    engine.mkdir(parents=True, exist_ok=True)\n"
        "    (engine / ('export.json' if 'export' in args else 'engine.json')).touch()\n"
    )
    interpreter.chmod(0o700)
    repro = tmp_path / "repro"
    repro.mkdir()
    monkeypatch.setenv("TENNIS_RUN_ID", "test-queue-job")
    monkeypatch.setenv("TENNIS_REPRO_DIR", str(repro))

    command = [
        "bash",
        str(RUN / "rtdetrv4_run.sh"),
        "rtdetrv4-l",
        "speed",
        "speed-pin",
        "eval-pin",
        "run-output",
    ]
    subprocess.run(command, cwd=tmp_path, check=True, timeout=120)

    invocations = [
        json.loads(line)
        for line in (tmp_path / "invocations.jsonl").read_text().splitlines()
    ]
    assert [args[9] for args in invocations] == [
        "accuracy",
        "speed",
        "speed",
        "export",
        "build",
        "accuracy",
        "speed",
        "speed",
    ]
    measures = [args for args in invocations if "--backend" in args]
    assert [args[args.index("--backend") + 1] for args in measures] == ["pt16"] * 3 + [
        "trt16"
    ] * 3
    assert all("--pt32-dir" not in args for args in invocations)
    assert all(
        args[args.index("--parity-not-evaluated-reason") + 1] == PARITY_REASON
        for args in measures
    )
    with pytest.raises(subprocess.CalledProcessError):
        subprocess.run(command, cwd=tmp_path, check=True, timeout=30)
    assert len((tmp_path / "invocations.jsonl").read_text().splitlines()) == len(
        invocations
    )
