from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.tennis_scene.analytics.point_outcome.sequence.confirmation import (
    __main__ as cli,
)


def test_compare_reads_explicit_reports_from_distinct_directories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    baseline = tmp_path / "baseline" / "scores.json"
    candidate = tmp_path / "candidate" / "scores.json"
    for path, label in ((baseline, "baseline"), (candidate, "candidate")):
        path.parent.mkdir()
        path.write_text(json.dumps({"label": label}))
    monkeypatch.setattr(cli, "compare_reports", lambda base, trial: [base, trial])
    assert (
        cli.main(
            ["compare", "--baseline", str(baseline), "--candidate", str(candidate)]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == [
        {"label": "baseline"},
        {"label": "candidate"},
    ]
