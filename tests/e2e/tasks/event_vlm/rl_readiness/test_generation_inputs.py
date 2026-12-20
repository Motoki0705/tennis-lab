from __future__ import annotations

from pathlib import Path

import pytest

from src.tasks.event_vlm.rl_readiness import __main__ as cli
from src.tasks.event_vlm.rl_readiness.manifest import ValInputs
from tests.support.tasks.event_generation import _args
from tests.support.tasks.event_generation import inputs as inputs


def test_cli_rejects_missing_db_qa_file_before_creating_output(
    tmp_path: Path, inputs: ValInputs, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as error:
        cli.main([*_args(tmp_path), "--db-qa-jsonl", str(tmp_path / "missing.jsonl")])
    assert error.value.code == 2
    assert (
        "path does not exist for event_vlm.rl_readiness.db_qa_jsonl"
        in capsys.readouterr().err
    )
    assert not (tmp_path / "run").exists()
