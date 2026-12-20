from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

from src.tasks.court_detection.configuration import TennisCourtDetectorSourceConfig
from src.tasks.court_detection.data.inputs.tennis_court_detector import (
    TennisCourtDetectorInput,
)
from tests.unit.tasks.court_detection.data.inputs.fixtures import write_tennis_records


def _write_source(root: Path, record: dict[str, object]) -> None:
    write_tennis_records(
        root,
        [{**record, "split": "train"}, {**record, "id": "validation", "split": "val"}],
    )


def _input(
    root: Path,
    *,
    excluded_sample_ids: tuple[str, ...] = (),
) -> TennisCourtDetectorInput:
    return TennisCourtDetectorInput(
        TennisCourtDetectorSourceConfig(
            kind="tennis_court_detector",
            root=root,
            split_mapping=MappingProxyType(
                {"train": "train", "val": "val", "test": None}
            ),
            excluded_sample_ids=excluded_sample_ids,
        ),
    )


def _record(**updates: object) -> dict[str, object]:
    record: dict[str, object] = {
        "id": "sample",
        "kps": [[float(index + 1), float(index + 2)] for index in range(14)],
        "metric": 0.25,
    }
    record.update(updates)
    return record
