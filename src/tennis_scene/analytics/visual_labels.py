"""Read independent visual hitter labels and their source digest."""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from src.tennis_scene.evaluation.match import (
    read_player_identity_reference,
    read_visual_hitter_reference,
)
from src.tennis_scene.match_manifest import MatchInventory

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


def read_match_visual_labels(
    inventory: MatchInventory, clip_splits: Mapping[str, str],
) -> tuple[dict[tuple[str, str], VisualLabel], str]:
    layout = inventory.layout
    inventory.verify_file(layout.evaluation_player_identity_json)
    identities = read_player_identity_reference(layout)
    reference, digest = read_visual_hitter_reference(layout, identities)
    if digest != inventory.reference(layout.evaluation_visual_hitters_json)["sha256"]:
        raise ValueError("Visual hitter reference differs from the match checksums")
    labels = {}
    for row in reference.labels:
        clip_id = layout.clip_id(row.clip_name)
        split = clip_splits[clip_id]
        if split not in _LABELED_SPLITS:
            raise ValueError(f"{clip_id}: visual hitter reference must belong to validation or test")
        players = [
            (entry["local_player_index"], entry["player_track_id"])
            for entry in identities.clips[row.clip_name].per_player
            if row.player_id is not None and (
                entry["global_player_id"] == row.player_id and not entry["frame_intervals"]
                or any(
                    interval["global_player_id"] == row.player_id
                    and interval["start_frame"] <= row.frame < interval["end_frame"]
                    for interval in entry["frame_intervals"]
                )
            )
        ]
        index, track = players[0] if len(players) == 1 else (None, None)
        label = VisualLabel(
            clip_id, row.source_event_id, row.frame, row.subtype, split, track, index,
            row.visibility_status if track is not None else "unidentifiable", row.audit_note,
        )
        labels[label.key] = label
    return labels, digest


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
