"""Measure hitter attribution on the same visually labeled test contacts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Literal

from src.tennis_scene.analytics.hitter_eval.evaluation import VisualLabel
from src.tennis_scene.analytics.identity.attribution import derive_shot_attributions
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.statistics import aggregate_cells
from src.tennis_scene.analytics.statistics_attribution import (
    AttributionReader,
    Row,
    Tables,
)
from src.tennis_scene.analytics.statistics_inputs import StatisticsInput

from .report import compare_cells, index_cells

_VISUAL_HITTER = "visual_hitter_reference"
_HITTER_METRICS = ("shot.count", "shot.terminal_error_rate")


def common_test_hitters(
    labeled_shots: Sequence[tuple[VisualLabel, Row]], matches: Mapping[int, int]
) -> tuple[dict[int, VisualLabel], dict[int, VisualLabel], int]:
    known = {
        event["id"]: label
        for label, event in labeled_shots
        if label.split == "test" and label.gt_local_player_id is not None
    }
    annotation = {event: label for event, label in known.items() if event in matches}
    rule = {matches[event]: label for event, label in annotation.items()}
    return annotation, rule, len(known)


def _visual_attribution(tables: Tables, labels: Mapping[int, VisualLabel]) -> AttributionReader:
    clips = {clip["id"]: clip for clip in tables["clips"]}
    streams = {stream["clip_id"]: stream for stream in tables["event_streams"]}
    events = [event for event in tables["ball_events"] if event["id"] in labels]
    estimates = []
    for event in events:
        clip = clips[event["clip_id"]]
        stream = streams[clip["id"]]
        label = labels[event["id"]]
        lineage = (
            {
                "scene_npz_sha256": clip["scene_npz_sha256"],
                "event_component_sha256": stream["input_sha256"],
            }
            if stream["source_kind"] == "annotation"
            else {"scene_assembly_sha256": clip["metadata_json"]["scene_assembly"]["sha256"]}
        )
        estimates.append(
            {
                "id": None,
                "ball_event_id": event["id"],
                "rule_version": _VISUAL_HITTER,
                "resolution_status": "resolved",
                "local_player_id": label.gt_local_player_id,
                "local_player_index": label.gt_local_player_index,
                "evidence_json": lineage,
            }
        )
    attributions = derive_shot_attributions(
        {**tables, "ball_events": events, "shot_hitter_estimates": estimates},
        hitter_rule_version=_VISUAL_HITTER,
    )
    return AttributionReader({**tables, "shot_attributions": attributions})


def compare_hitters(
    tables: Tables,
    data: StatisticsInput,
    labels: Mapping[int, VisualLabel],
    policy: InputPolicy,
    *,
    before: Literal["visual", "rule"],
    player_map: Mapping[str, str] | None = None,
) -> Row:
    rule = tuple(contact for contact in data.contacts if contact.id in labels)
    if {contact.id for contact in rule} != labels.keys() or any(
        len(contact.views) != 1 for contact in rule
    ):
        raise ValueError("Hitter substitution requires one contact per matched test shot")
    visual_reader = _visual_attribution(tables, labels)
    visual = tuple(
        replace(
            contact,
            views=tuple(
                replace(view, attribution=visual_reader.shot(view.event))
                for view in contact.views
            ),
        )
        for contact in rule
    )
    indexes = {}
    for source, contacts in (("visual", visual), ("rule", rule)):
        cells = aggregate_cells(
            tables,
            replace(data, contacts=contacts),
            scope={},
            reference=policy.mode == "auto",
        )
        indexes[source] = index_cells(
            [cell for cell in cells if cell.record.metric_id in _HITTER_METRICS],
            tables,
            player_map=player_map,
        )
    after = "rule" if before == "visual" else "visual"
    comparison = compare_cells({"before": indexes[before], "after": indexes[after]})
    return {
        "fixed_input_policy": policy.to_record(),
        "before_hitter": _VISUAL_HITTER if before == "visual" else "rule",
        "after_hitter": _VISUAL_HITTER if after == "visual" else "rule",
        "metrics": {metric: comparison["metrics"][metric] for metric in _HITTER_METRICS},
    }
