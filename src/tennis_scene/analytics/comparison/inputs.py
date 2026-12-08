"""Pin the match inventory and align the validated analytics scopes by clip."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.tennis_scene.analytics.events import statistically_eligible
from src.tennis_scene.analytics.geometry import MatchFormat
from src.tennis_scene.analytics.input_policy import InputPolicy, match_scoring_rules
from src.tennis_scene.analytics.statistics_attribution import Row, Tables
from src.tennis_scene.evaluation.match import read_match_splits
from src.tennis_scene.human_annotation.project import MatchSettings
from src.tennis_scene.match_manifest import read_match_inventory
from src.utils.physics.ball.events import match_event_pairs

# Match simultaneous contact labels to within two source frames.
CONTACT_TOLERANCE_FRAMES = 2
CONTACT_KINDS = ("shot", "bounce", "net")


@dataclass(frozen=True)
class FrozenRelease:
    root: Path
    manifest_sha256: str
    rows: dict[str, Row]
    timeline: dict[str, tuple[Any, ...]]

    @classmethod
    def read(cls, root: Path, manifest_sha256: str) -> FrozenRelease:
        inventory = read_match_inventory(root, manifest_sha256=manifest_sha256)
        layout = inventory.layout
        splits, digest = read_match_splits(layout)
        if digest != inventory.reference(layout.evaluation_splits_json)["sha256"]:
            raise ValueError("Evaluation splits differ from the match checksums")
        assignments = splits.assignments()
        rows = dict(inventory.clips)
        timeline = {}
        for clip_id in rows:
            clip = inventory.clip_manifest(clip_id)
            clock = inventory.read_json(clip.manifest_path)
            timeline[clip_id] = (
                assignments[clip.clip_name], clip.fps, clip.num_frames,
                clock["global_start_sec"], clock["global_end_sec"],
            )
        spans = sorted((t[3], t[4]) for t in timeline.values())
        if any(start >= end for start, end in spans) or any(
            left[1] > right[0] for left, right in zip(spans, spans[1:], strict=False)
        ):
            raise ValueError("Oracle comparison requires disjoint source intervals")
        return cls(layout.root, inventory.manifest_sha256, rows, timeline)

    def validate(self, tables: Tables, policy: InputPolicy, *, oracle: bool) -> None:
        [run] = tables["ingest_runs"]
        if (run["dataset_id"], run["video_id"], run["match_manifest_sha256"]) != (
            self.root.name,
            self.root.name,
            self.manifest_sha256,
        ) or policy.oracle_clip_boundaries != oracle:
            raise ValueError(
                "Analytics scope differs from the pinned match or requested boundaries"
            )
        rows = tables["clips"]
        inventory = {
            row["clip_id"]: (
                row["split"],
                row["fps"],
                row["num_frames"],
                row["global_start_sec"],
                row["global_end_sec"],
            )
            for row in rows
        }
        if len(rows) != len(self.timeline) or inventory != self.timeline:
            raise ValueError("Analytics clip timeline differs from the pinned match")
        if oracle and Counter(point["clip_id"] for point in tables["points"]) != {
            clip["id"]: 1 for clip in rows
        }:
            raise ValueError(
                "Oracle comparison requires one stored point per match clip"
            )
        if Counter(stream["clip_id"] for stream in tables["event_streams"]) != {
            clip["id"]: 1 for clip in rows
        }:
            raise ValueError("The fixed comparison requires one event stream per clip")
        for clip in rows:
            pinned = self.rows[clip["clip_id"]]
            metadata = clip["metadata_json"]
            if metadata["clip_json"]["sha256"] != pinned["clip"]["sha256"] or (
                metadata["scene_index"]["sha256"] != pinned["scene"]["sha256"]
            ):
                raise ValueError(
                    f"Analytics clip pins differ from match: {clip['clip_id']}"
                )


def validate_match_format(tables: Tables, match_format: MatchFormat, *, scope: str) -> None:
    expected = 1 if match_format == "singles" else 2
    assignments: dict[int, list[Row]] = defaultdict(list)
    for row in tables["team_pair_assignments"]:
        assignments[row["clip_id"]].append(row)
    for clip in tables["clips"]:
        rows = assignments[clip["id"]]
        if not rows:
            raise ValueError(f"{scope}: {clip['clip_id']} has no S3 match format evidence")
        for row in rows:
            observed = row["evidence_json"].get("players_per_side")
            if type(observed) is not int or observed != expected:
                raise ValueError(
                    f"{scope}: {clip['clip_id']} S3 players_per_side={observed!r} "
                    f"does not match {match_format} settings ({expected})"
                )


def validate_match_rules(tables: Tables, settings: MatchSettings) -> None:
    [match] = tables["match_contexts"]
    if (
        match_scoring_rules(match) != settings.rules
        or match["first_server"] != settings.first_server
    ):
        raise ValueError("Match rules or first server differ across selected scopes")


def clip_ids(tables: Tables) -> dict[int, str]:
    return {row["id"]: row["clip_id"] for row in tables["clips"]}


def clip_translation(source: Tables, target: Tables) -> dict[int, int]:
    target_ids = {name: row_id for row_id, name in clip_ids(target).items()}
    return {row_id: target_ids[name] for row_id, name in clip_ids(source).items()}


def _eligible_events(tables: Tables) -> dict[tuple[str, str], dict[int, int]]:
    by_frame: dict[tuple[str, str], dict[int, int]] = defaultdict(dict)
    names = clip_ids(tables)
    for event in tables["ball_events"]:
        if statistically_eligible(event) and event["kind"] in CONTACT_KINDS:
            group = by_frame[names[event["clip_id"]], event["kind"]]
            if event["frame"] in group:
                raise ValueError(
                    "Multiple eligible events of one kind share a clip frame"
                )
            group[event["frame"]] = event["id"]
    return by_frame


def match_contacts(reference: Tables, predicted: Tables) -> dict[int, int]:
    """Return a clip-local, same-kind, one-to-one annotation-to-rule event map."""
    truth, rule = _eligible_events(reference), _eligible_events(predicted)
    result = {}
    for key in sorted(truth.keys() & rule.keys()):
        refs, preds = truth[key], rule[key]
        for pred, ref in match_event_pairs(
            np.array(list(preds), dtype=np.int64),
            np.array(list(refs), dtype=np.int64),
            CONTACT_TOLERANCE_FRAMES,
        ):
            result[refs[ref]] = preds[pred]
    return result


def rekey_clip_rows(rows: Sequence[Row], translation: Mapping[int, int]) -> list[Row]:
    return [{**row, "clip_id": translation[row["clip_id"]]} for row in rows]
