"""Evaluate saved V6 observation candidates against the pinned Meiji references."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from typing import cast

from src.tennis_scene.analytics.hitter_v4 import FileRef
from src.tennis_scene.analytics.identity.benchmark import IdentityBenchmark
from src.tennis_scene.analytics.identity.pairs import reference_identity_spans
from src.tennis_scene.analytics.ingest.published_clip import match_clip_key
from src.tennis_scene.analytics.ingest.score_adapter import ScoredVideo, read_scores
from src.tennis_scene.analytics.ingest.v4_reader import read_v4
from src.tennis_scene.analytics.player_observations.candidates import (
    FIELDS,
    SCHEMA,
    Record,
)
from src.tennis_scene.analytics.player_observations.inputs import (
    FrozenInputs,
    IdentityInput,
)
from src.tennis_scene.analytics.player_observations.reference import (
    SLOTS,
    PointReference,
    Values,
    build_references,
    visual_player_references,
)
from src.tennis_scene.analytics.point_outcome.ground_truth import (
    load_match_ground_truth,
    scored_clip_timeline,
)
from src.tennis_scene.evaluation.match import (
    PlayerIdentityReference,
    read_player_identity_reference,
)
from src.tennis_scene.human_annotation.project import (
    count_from_dict,
    score_rules_from_dict,
)
from src.tennis_scene.match_layout import MatchLayout
from src.utils.configuration import PathResolver
from src.utils.tennis_match import InitialCondition, MatchSetup
from src.utils.tennis_scoring import CourtEnd, require_side

ID_FIELDS = {"server_player", "receiver"}
RULE_FIELDS = set(FIELDS) - {"receiver"}
REFERENCE_SOURCES = {
    "server_player": "s2_visual_hitter_v4/v5_gt_identity",
    "server_team": "projects_json_confirmed_server",
    "serve_end": "certain_visual_v4_serve_side",
    "service_court": "c12_confirmed_score_replay",
    "receiver": "s2_visual_hitter_at_referenced_first_return",
    "team_a_end": "terminal_gt_winner_end_and_confirmed_winner",
    "team_b_end": "terminal_gt_winner_end_and_confirmed_winner",
}


def _audit_setup(settings: Record, scores: ScoredVideo) -> MatchSetup:
    rules = score_rules_from_dict(settings["rules"])
    first_server = require_side(settings["first_server"], "first_server")
    end = settings["team_a_court_side"]
    if (
        settings["match_format"] != "doubles"
        or rules.sport != "soft_tennis"
        or rules.games_to_win != 5
        or rules != scores.match.rules
        or first_server != scores.match.first_server
        or type(end) is not int
        or end not in (-1, 1)
    ):
        raise ValueError(
            "Expected the Meiji 9-game doubles setup with known opening court end"
        )
    return MatchSetup(
        rules,
        "doubles",
        (
            InitialCondition(
                count_from_dict(settings["initial_score"]),
                first_server,
                cast(CourtEnd, end),
            ),
        ),
    )


def _check_frozen_timeline(frozen: FrozenInputs, scores: ScoredVideo) -> None:
    clips = {clip.clip_id: clip for clip in frozen.release.clips}
    if frozen.manifest["base"][
        "v4_manifest_sha256"
    ] != scores.release.manifest_sha256 or clips.keys() != {
        clip.v4.clip_id for clip in scores.clips
    }:
        raise ValueError("The V6 input and V4 reference clip inventories differ")
    for scored in scores.clips:
        v4, v6 = scored.v4, clips[scored.v4.clip_id]
        if (
            (
                v6.split,
                v6.global_start_sec,
                v6.global_end_sec,
                v6.clip.fps,
                v6.clip.num_frames,
            )
            != (
                v4.split,
                v4.global_start_sec,
                v4.global_end_sec,
                v4.clip.fps,
                v4.clip.num_frames,
            )
            or v6.events != v4.events
            or not (v6.coverage == v4.coverage).all()
        ):
            raise ValueError(
                f"{v6.clip_id}: V6 timeline or event annotations differ from V4"
            )


def _load_document(
    path: Path,
    frozen: FrozenInputs,
    identity: IdentityInput,
    opening_a_end: int,
) -> tuple[Record, str]:
    raw = path.read_bytes()
    doc = json.loads(raw)
    expected_pins = {
        "benchmark_manifest": frozen.release.manifest_sha256,
        "benchmark_sha256sums": frozen.release.sha256sums_sha256,
        **identity.pins,
    }
    clips = {clip.clip_id: clip for clip in frozen.release.clips}
    points = {point["clip_id"]: point for point in doc["points"]}
    if (
        doc["schema"] != SCHEMA
        or doc["dataset_id"] != frozen.release.dataset_id
        or doc["video_id"] != frozen.release.video_id
        or doc["identity"]["condition"] != identity.condition
        or doc["identity"]["source"] != identity.sidecars.links["source"]
        or doc["input_sha256"] != expected_pins
        or doc["settings"]["opening_a_end"] != opening_a_end
        or points.keys() != clips.keys()
        or len(points) != len(doc["points"])
    ):
        raise ValueError(
            f"Observation document does not describe the requested {identity.condition} input"
        )
    for cid, clip in clips.items():
        point = points[cid]
        if (
            point["split"],
            point["fps"],
            point["num_frames"],
            point["source_start_sec"],
            point["source_end_sec"],
        ) != (
            clip.split,
            clip.clip.fps,
            clip.clip.num_frames,
            clip.global_start_sec,
            clip.global_end_sec,
        ):
            raise ValueError(f"{cid}: observation timeline differs from V6")
    return doc, sha256(raw).hexdigest()


def _id_alignment(gt: PlayerIdentityReference, auto: IdentityInput) -> tuple[str, dict[str, str]]:
    links: Record = dict(auto.sidecars.links)
    anchor = links["anchor_clip_id"]
    truth = {
        row["player_track_id"]: row["global_player_id"]
        for row in gt.clips[anchor.rsplit("/", 1)[-1]].per_player
    }
    observed = {
        row["player_track_id"]: row["global_player_id"]
        for row in auto.sidecars.per_clip[anchor]
    }
    if (
        truth.keys() != observed.keys()
        or set(truth.values()) != set(gt.registry_ids)
        or set(observed.values()) != set(auto.sidecars.registry["registry_ids"])
    ):
        raise ValueError(
            "The auto anchor does not give a complete reviewed ID alignment"
        )
    alignment = {}
    for track in observed:
        hypothesis, reference = observed[track], truth[track]
        assert hypothesis is not None and reference is not None
        alignment[hypothesis] = reference
    return anchor, alignment


def _identity_summary(doc: Record, identity: IdentityInput) -> Record:
    placed_by_clip = {}
    for point in doc["points"]:
        count = sum(
            issue["placed_rows"]
            for issue in point["identity_issues"]
            if issue["global_player_id"] is None
        )
        if count:
            placed_by_clip[point["clip_id"]] = count
    return {
        "sidecar_status_counts": dict(
            Counter(
                row["status"]
                for links in identity.sidecars.per_clip.values()
                for row in links
            )
        ),
        "unassigned_placed_rows": sum(placed_by_clip.values()),
        "unassigned_placed_rows_by_clip": placed_by_clip,
        "possible_relinks": {
            point["clip_id"]: point["possible_track_relinks"]
            for point in doc["points"]
            if point["possible_track_relinks"]
        },
    }


def _compare_identities(
    frozen: FrozenInputs,
    gt: PlayerIdentityReference,
    auto: IdentityInput,
    alignment: dict[str, str],
) -> Record:
    by_clip = {}
    comparable = 0
    for window in frozen.windows(auto):
        tracks = window.scene.players.track_ids
        assert tracks is not None
        name = match_clip_key(frozen.release.dataset_id, window.timeline.clip_id, match_id=gt.match_id)
        truth_spans = reference_identity_spans(
            window.timeline.clip_id,
            len(window.scene.ball),
            tracks.tolist(),
            gt.clips[name].per_player,
            gt.registry_ids,
        )
        auto_track = {span.local_index: span.global_id for span in window.identities}
        differences = []
        assert window.placed is not None
        for gt_span in truth_spans:
            gid = auto_track[gt_span.local_index]
            if gid is None:
                continue
            frames = int(
                window.placed[gt_span.local_index, gt_span.start : gt_span.end].sum()
            )
            truth = gt_span.global_id
            if truth is not None:
                comparable += frames
            if frames and alignment[gid] != truth:
                differences.append(
                    {
                        "local_player_index": gt_span.local_index,
                        "player_track_id": gt_span.track_id,
                        "frames": [gt_span.start, gt_span.end],
                        "placed_rows": frames,
                        "auto_id": gid,
                        "gt_id": truth,
                    }
                )
        if differences:
            by_clip[window.timeline.clip_id] = differences
    rows = [row for group in by_clip.values() for row in group]
    return {
        "auto_placed_rows_with_gt": comparable,
        "auto_placed_rows_without_gt": sum(
            row["placed_rows"] for row in rows if row["gt_id"] is None
        ),
        "auto_placed_rows_disagreeing_with_gt": sum(
            row["placed_rows"] for row in rows if row["gt_id"] is not None
        ),
        "differing_spans_by_clip": by_clip,
    }


def _ratio(n: int, d: int) -> float | None:
    return n / d if d else None


def _observed_values(
    field: str, observation: Record, alignment: dict[str, str]
) -> set[str | int]:
    return {
        alignment[candidate["value"]] if field in ID_FIELDS else candidate["value"]
        for candidate in observation["candidates"]
    }


def _error_kind(field: str, expected: str | int, actual: str | int) -> str:
    if field in ID_FIELDS:
        expect = SLOTS[str(expected)].team
        return (
            "wrong_player_same_team"
            if SLOTS[str(actual)].team == expect
            else "wrong_player_other_team"
        )
    if field == "server_team":
        return "wrong_team"
    return "wrong_service_court" if field == "service_court" else "reversed_end"


def _field_metrics(
    rows: list[tuple[Record, Values, Record]],
    field: str,
    alignment: dict[str, str],
) -> Record:
    states: Counter[str] = Counter()
    hold_reasons: Counter[str] = Counter()
    errors = []
    correct = covered = referenced = candidate_hits = 0
    for key, reference, fields in rows:
        observed = fields[field]
        states[observed["status"]] += 1
        if observed["status"] != "resolved":
            hold_reasons.update(observed["reasons"])
        expected = reference.get(field)
        if expected is None:
            continue
        referenced += 1
        choices = _observed_values(field, observed, alignment)
        candidate_hits += int(expected in choices)
        if observed["status"] == "resolved":
            [actual] = choices
            covered += 1
            if actual == expected:
                correct += 1
            else:
                errors.append(
                    {
                        **key,
                        "expected": expected,
                        "observed": actual,
                        "kind": _error_kind(field, expected, actual),
                    }
                )
    return {
        "opportunities": len(rows),
        "by_status": dict(states),
        "hold_reasons": dict(hold_reasons),
        "resolution_rate": _ratio(states["resolved"], len(rows)),
        "reference_count": referenced,
        "decided_against_reference": covered,
        "correct": correct,
        "wrong": covered - correct,
        "coverage": _ratio(covered, referenced),
        "accuracy_decided": _ratio(correct, covered),
        "candidate_reference_inclusion": _ratio(candidate_hits, referenced),
        "errors_by_type": dict(Counter(row["kind"] for row in errors)),
        "errors": errors,
    }


def _compatible_orders(
    fields: Record,
    ref: PointReference,
    alignment: dict[str, str],
    dimensions: set[str],
) -> set[tuple[int, int]] | None:
    observed: Values = {}
    for field in sorted(dimensions):
        if fields[field]["status"] == "resolved":
            [observed[field]] = _observed_values(field, fields[field], alignment)
    if not observed:
        return None
    orders = set()
    for option in ref.legal:
        expected = option.values()
        if all(expected[field] == value for field, value in observed.items()):
            orders.add(option.state.first_players)
    return orders


def _rule_metrics(
    rows: list[tuple[Record, PointReference, Record]],
    alignment: dict[str, str],
    dimensions: set[str],
) -> Record:
    eligibility = incompatible = 0
    games: dict[tuple[int, int], set[tuple[int, int]]] = {}
    errors = []
    for key, ref, fields in rows:
        orders = _compatible_orders(fields, ref, alignment, dimensions)
        if orders is None:
            continue
        eligibility += 1
        game = ref.legal[0].state.count.games
        if not orders:
            incompatible += 1
            errors.append(key)
        if game in games:
            games[game].intersection_update(orders)
        else:
            games[game] = orders
    return {
        "rows_with_resolved_constraints": eligibility,
        "compatible_rows": eligibility - incompatible,
        "incompatible_rows": incompatible,
        "incompatible_examples": errors,
        "games_with_constraints": len(games),
        "games_with_consistent_order": sum(bool(orders) for orders in games.values()),
        "games": [
            {"game_score": game, "compatible_first_player_slots": sorted(orders)}
            for game, orders in games.items()
        ],
    }


def _change_metrics(doc: Record, references: dict[str, PointReference]) -> Record:
    boundaries: Counter[str] = Counter()
    points = sorted(doc["points"], key=lambda point: point["source_start_sec"])
    for old, new in pairwise(points):
        left, right = old["clip_id"], new["clip_id"]
        before, after = (
            references[cid].legal[0].state.end_for("A") for cid in (left, right)
        )
        a, b = (row["observations"]["team_a_end"] for row in (old, new))
        change = before != after
        boundaries["expected_changes"] += int(change)
        if a["status"] != "resolved" or b["status"] != "resolved":
            boundaries["undecided_boundaries"] += 1
            boundaries["undecided_expected_changes"] += int(change)
        else:
            boundaries["decided_boundaries"] += 1
            observed = a["candidates"][0]["value"] != b["candidates"][0]["value"]
            boundaries["correct_changes"] += int(change and observed)
            boundaries["missed_changes"] += int(change and not observed)
            boundaries["spurious_changes"] += int(not change and observed)
    return dict(boundaries)


def audit_condition(
    doc: Record,
    references: dict[str, PointReference],
    alignment: dict[str, str],
) -> Record:
    split_rows: dict[str, list[tuple[Record, Values, Record]]] = defaultdict(list)
    rule_rows: dict[str, list[tuple[Record, PointReference, Record]]] = defaultdict(
        list
    )
    attempt_counts: Counter[str] = Counter()
    missing = {
        field: {
            "status": "missing",
            "reasons": ["reference_attempt_without_observation"],
            "candidates": [],
        }
        for field in FIELDS
    }
    for point in doc["points"]:
        cid = point["clip_id"]
        ref = references[cid]
        key = {"clip_id": cid}
        attempts = {row["source_event_id"]: row for row in point["attempts"]}
        if len(attempts) != len(point["attempts"]):
            raise ValueError(f"{cid}: duplicate observation attempt event ID")
        attempt_counts["reference_attempts"] += len(ref.attempts)
        attempt_counts["reference_attempts_missing"] += len(
            ref.attempts.keys() - attempts.keys()
        )
        attempt_counts["observed_attempts_without_reference"] += len(
            attempts.keys() - ref.attempts.keys()
        )
        for grain, fields, ident, values in [
            ("point", point["observations"], key, ref.values),
            *[
                (
                    "attempt",
                    attempts[event_id]["observations"]
                    if event_id in attempts
                    else missing,
                    {**key, "source_event_id": event_id},
                    ref.attempts.get(event_id, {}),
                )
                for event_id in sorted(ref.attempts.keys() | attempts.keys())
            ],
        ]:
            for split in ("all", ref.split):
                split_rows[f"{grain}/{split}"].append((ident, values, fields))
            if values:
                rule_rows[grain].append((ident, ref, fields))
    return {
        "observation_metrics": {
            scope: {field: _field_metrics(rows, field, alignment) for field in FIELDS}
            for scope, rows in split_rows.items()
        },
        "c12_compatibility": {
            grain: {
                "all_resolved_facets": _rule_metrics(rows, alignment, RULE_FIELDS),
                "individual_order_only": _rule_metrics(
                    rows, alignment, {"server_player"}
                ),
            }
            for grain, rows in rule_rows.items()
        },
        "change_of_ends": _change_metrics(doc, references),
        "attempt_reference_join": dict(attempt_counts),
    }


def audit_release(
    frozen: FrozenInputs,
    *,
    auto_binding_sha256: str,
    gt_document: Path,
    auto_document: Path,
    match_directory: Path,
    annotation_sha256: str,
    match_settings: FileRef,
    visual_labels: FileRef,
    resolver: PathResolver,
) -> Record:
    """Evaluate the two saved candidate documents on the same pinned references."""
    gt_id = frozen.identity("gt_id")
    auto = frozen.identity("match_default", auto_binding_sha256=auto_binding_sha256)
    layout = MatchLayout(match_directory)
    identity_reference = read_player_identity_reference(layout)
    for row in frozen.manifest["clips"]:
        name = match_clip_key(frozen.release.dataset_id, row["clip_id"], match_id=layout.match_id)
        reference = identity_reference.clips[name]
        if (reference.tracking_artifact_id, reference.tracking_sha256, reference.num_frames) != (
            row["tracking"]["artifact_id"], row["tracking"]["sha256"], row["frames"],
        ):
            raise ValueError(f"{name}: player identity reference differs from the published tracking")
    v4_root = frozen.root.with_name("multiview-v4")
    v5_root = frozen.root.with_name("multiview-v5")
    v4 = read_v4(v4_root, verify_scene_exports=False)
    scored = read_scores(v4, match_directory, resolver, annotation_sha256=annotation_sha256)
    _check_frozen_timeline(frozen, scored)
    terminal = load_match_ground_truth(
        layout, (scored_clip_timeline(clip) for clip in scored.clips),
        release_dataset_id=v4.dataset_id,
    ).reference
    settings = match_settings.read_json()
    setup = _audit_setup(settings, scored)
    v5 = IdentityBenchmark.load(v5_root, frozen.manifest["base"]["manifest_sha256"])
    players = visual_player_references(scored, v4_root, v5, visual_labels)
    refs = build_references(scored, terminal, setup, players)
    anchor, alignment = _id_alignment(identity_reference, auto)
    output: Record = {
        "schema": "tennis_scene.player_observations_audit.v1",
        "reference_sources": REFERENCE_SOURCES,
        "rule_profile": setup.rules.profile.version,
        "reference_sha256": {
            "projects": scored.projects_sha256,
            "terminal": terminal.sha256,
            "visual_hitter": visual_labels.sha256,
            "match_settings": match_settings.sha256,
            "v4_manifest": v4.manifest_sha256,
            "v5_manifest": v5.manifest_sha256,
            "v5_identity_links": v5.sidecars.links_sha256,
        },
        "match_default_alignment": {
            "anchor_clip_id": anchor,
            "auto_to_reference": alignment,
        },
        "identity_comparison": _compare_identities(frozen, identity_reference, auto, alignment),
        "conditions": {},
    }
    for identity, path, ids in (
        (gt_id, gt_document, {gid: gid for gid in SLOTS}),
        (auto, auto_document, alignment),
    ):
        doc, digest = _load_document(
            path, frozen, identity, settings["team_a_court_side"]
        )
        output["conditions"][identity.condition] = {
            "document_sha256": digest,
            "input_sha256": doc["input_sha256"],
            "identity": _identity_summary(doc, identity),
            **audit_condition(doc, refs, ids),
        }
    return output
