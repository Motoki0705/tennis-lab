"""Read independent visual hitter labels and their source digest."""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

_LABELED_SPLITS = ("val", "test")
_VISIBILITY_STATUSES = {"confirmed", "confirmed_with_track_gap", "unidentifiable"}


@dataclass(frozen=True, slots=True)
class VisualLabel:
    clip_id: str
    source_event_id: str
    frame: int
    subtype: str
    split: str
    gt_local_player_id: int | None
    gt_local_player_index: int | None
    visibility_status: str
    audit_note: str

    @property
    def key(self) -> tuple[str, str]:
        return self.clip_id, self.source_event_id


def read_visual_labels(
    path: Path, clip_splits: Mapping[str, str],
) -> tuple[dict[tuple[str, str], VisualLabel], str]:
    data = path.read_bytes()
    reader = csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""))
    labels = {}
    for row in reader:
        label = VisualLabel(
            row["clip_id"],
            row["source_event_id"],
            int(row["frame"]),
            row["subtype"],
            row["split"],
            int(row["gt_local_player_id"]) if row["gt_local_player_id"] else None,
            int(row["gt_local_player_index"]) if row["gt_local_player_index"] else None,
            row["visibility_status"],
            row["audit_note"],
        )
        known = label.visibility_status != "unidentifiable"
        if (
            label.split != clip_splits.get(label.clip_id)
            or label.split not in _LABELED_SPLITS
            or label.visibility_status not in _VISIBILITY_STATUSES
            or not label.audit_note.strip()
            or (label.gt_local_player_id is not None) != known
            or (label.gt_local_player_index is not None) != known
            or label.key in labels
        ):
            raise ValueError(f"Invalid or duplicate ground truth for {label.key}")
        labels[label.key] = label
    return labels, sha256(data).hexdigest()
