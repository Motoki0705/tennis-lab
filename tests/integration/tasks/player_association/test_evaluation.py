from __future__ import annotations

from pathlib import Path

from src.tasks.player_association.evaluation import (
    AMBIGUOUS,
    ClipLabels,
)
from tests.support.tasks.player_association.evaluation_fixtures import (
    FRAMES,
    _labels,
)


def test_materialize_labels_every_observed_box_and_round_trips(tmp_path: Path) -> None:
    labels = _labels()
    cam0 = labels.cameras["cam0"]
    assert len(cam0.frames) == 4 * FRAMES
    switch_rows = cam0.boxes_xyxy[:, 0] == 300
    persons = cam0.person_index[switch_rows]
    assert [labels.people[i].person_id for i in persons[:10]] == ["X"] * 10
    assert (persons[10:12] == AMBIGUOUS).all()
    assert [labels.people[i].person_id for i in persons[12:]] == ["B"] * 8
    labels.save(tmp_path / "v/c.json")
    loaded = ClipLabels.load(tmp_path / "v/c.json")
    assert loaded.to_json() == labels.to_json()
