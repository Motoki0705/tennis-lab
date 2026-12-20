from __future__ import annotations

from pathlib import Path

import pytest

from src.tennis_scene.analytics.export import write_csv_export


def test_incomplete_csv_export_leaves_no_published_directory(tmp_path: Path) -> None:
    destination = tmp_path / "export"
    with pytest.raises(KeyError, match="source_event_id|clip_id"):
        write_csv_export(destination, {"points": [], "ball_events": [{"id": 7}]})
    assert not destination.exists()
    assert list(tmp_path.iterdir()) == []
