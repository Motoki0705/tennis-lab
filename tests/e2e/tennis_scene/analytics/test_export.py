from __future__ import annotations

import csv
import json
from io import StringIO

import pytest

from src.tennis_scene.analytics.__main__ import main


def test_metrics_cli_and_missing_database_configuration(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert main(["metrics", "list"]) == 0
    assert "rally.contact_count\t1" in capsys.readouterr().out.splitlines()
    assert main(["metrics", "export", "--format", "json"]) == 0
    definitions = json.loads(capsys.readouterr().out)
    assert main(["metrics", "export", "--format", "csv"]) == 0
    rows = list(csv.DictReader(StringIO(capsys.readouterr().out)))
    assert [row["metric_id"] for row in rows] == [
        row["metric_id"] for row in definitions
    ]
    assert json.loads(rows[0]["rules"]) == definitions[0]["rules"]
    assert main(["query", "points"]) == 1
    result = capsys.readouterr()
    assert not result.out and "Set DATABASE_URL" in result.err
