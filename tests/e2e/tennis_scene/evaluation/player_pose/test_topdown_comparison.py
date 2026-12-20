from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from tests.support.tennis_scene.topdown_comparison import compare_speed as compare_speed


@pytest.fixture
def comparison_cli(
    compare_speed: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[dict[str, Any], Path, Path]:
    index = json.loads(compare_speed.COMPARISON_INPUTS.read_bytes())
    index_path = tmp_path / "comparison_inputs.json"
    output = tmp_path / "out"
    monkeypatch.setattr(compare_speed, "COMPARISON_INPUTS", index_path)
    # Exercise the CLI evidence checks without the local video and crop cache.
    monkeypatch.setattr(compare_speed, "PinnedBenchmarkInputs", lambda *a, **k: None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["compare_speed.py", "--inputs", str(tmp_path), "--output", str(output)],
    )
    return index, index_path, output


def test_cli_rejects_replacement_of_only_the_report_summary(
    compare_speed: ModuleType,
    comparison_cli: tuple[dict[str, Any], Path, Path],
    tmp_path: Path,
) -> None:
    index, index_path, output = comparison_cli
    condition = {"model": "rtmpose-x", "backend": "TRT16", "batch_size": 1}
    report = {
        "case": {"name": condition["model"], "backend": "TRT16", "batch_size": 1},
        "summary": {"stage_wall": {"p50_ms_per_item": 9.0}},
    }
    original = json.dumps(report).encode()
    index["reports"] = [{**condition, "sha256": hashlib.sha256(original).hexdigest()}]
    index_path.write_text(json.dumps(index), encoding="utf-8")
    path = tmp_path / "report.json"
    path.write_bytes(original.replace(b"9.0", b"1.0"))
    sys.argv.append(str(path))

    with pytest.raises(ValueError, match="Report SHA-256 differs from the fixed"):
        compare_speed.main()
    assert not output.exists()


@pytest.mark.parametrize(
    ("log_text", "error"),
    [
        (None, "Terminal log does not exist"),
        ("rtmpose-x/TRT16/B4 infeasible\n", "does not record a failure"),
        ("rtmpose-x/TRT16/B1 ok\n", "does not record a failure"),
    ],
)
def test_cli_rejects_omission_without_terminal_failure_for_that_case(
    compare_speed: ModuleType,
    comparison_cli: tuple[dict[str, Any], Path, Path],
    tmp_path: Path,
    log_text: str | None,
    error: str,
) -> None:
    index, index_path, output = comparison_cli
    log = tmp_path / "terminal.log"
    if log_text is not None:
        content = log_text.encode()
        log.write_bytes(content)
        index["jobs"].append(
            {"state": "done", "log": {"sha256": hashlib.sha256(content).hexdigest()}}
        )
    index["reports"] = []
    index_path.write_text(json.dumps(index), encoding="utf-8")
    omissions = tmp_path / "omissions.json"
    omissions.write_text(
        json.dumps(
            [
                {
                    "model": "rtmpose-x",
                    "backend": "TRT16",
                    "batch_size": 1,
                    "reason": "Conversion failed",
                    "evidence": str(log),
                }
            ]
        ),
        encoding="utf-8",
    )
    sys.argv.extend(("--omissions", str(omissions)))

    with pytest.raises(ValueError, match=error):
        compare_speed.main()
    assert not output.exists()
