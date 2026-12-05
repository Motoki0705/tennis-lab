"""Contracts shared by the fixed-input comparison and component substitutions."""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Literal

import pytest

from src.tennis_scene.analytics.comparison import substitutions
from src.tennis_scene.analytics.comparison.__main__ import main
from src.tennis_scene.analytics.comparison.components import (
    identity_accuracy,
    point_score_accuracy,
)
from src.tennis_scene.analytics.comparison.hitter import (
    common_test_hitters,
    compare_hitters,
)
from src.tennis_scene.analytics.comparison.inputs import (
    FrozenRelease,
    match_contacts,
    validate_match_format,
    validate_match_rules,
)
from src.tennis_scene.analytics.comparison.report import changes, compare_cells
from src.tennis_scene.analytics.comparison.substitutions import (
    AUTOMATIC,
    REFERENCE,
    _replay_scores,
    replay_annotation,
    substitution_paths,
)
from src.tennis_scene.analytics.hitter_eval.evaluation import VisualLabel
from src.tennis_scene.analytics.identity.pairs import (
    ASSIGNMENT_VERSION,
    MAPPING_VERSION,
)
from src.tennis_scene.analytics.ingest.auto import read_settings
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.metrics import METRIC_DEFINITIONS
from src.tennis_scene.analytics.point_outcome.auto_point import OUTCOME_COLUMNS
from src.tennis_scene.analytics.point_outcome.auto_score import SCORE_EVIDENCE
from src.tennis_scene.analytics.point_outcome.inputs import ObservationClip
from src.tennis_scene.analytics.point_outcome.rules import PointOutcome
from src.tennis_scene.analytics.statistics import aggregate_cells
from src.tennis_scene.analytics.statistics_inputs import statistics_input
from src.tennis_scene.analytics.statistics_outcome_gt import DEFAULT_OUTCOME_GT_POLICY
from src.utils.configuration import PathContractError
from tests.support.tennis_scene.analytics_statistics import MatchFixture
from tests.support.tennis_scene.auto_scene import (
    FPS,
    FRAMES,
    LANDING,
    SECOND_BOUNCE,
    SERVE,
    ace_arrays,
)


def _write(path: Path, value: Any) -> str:
    raw = json.dumps(value).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _settings(tmp_path: Path) -> Any:
    path = tmp_path / "match-settings.json"
    _write(
        path,
        {
            "rules": {"type": "soft_tennis", "match_games": 3},
            "first_server": "A",
            "initial_score": {"games": [0, 0], "points": [0, 0]},
            "team_a_court_side": 1,
            "match_format": "singles",
        },
    )
    return read_settings(path)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"unexpected": True}, "keys must be exactly"),
        ({"version": "jsta-2099.v1"}, "Unknown competition rules version"),
        ({"version": "itf-2026.v1"}, "does not match sport"),
    ],
)
def test_comparison_and_auto_settings_reject_incompatible_rules(
    tmp_path: Path, extra: dict[str, Any], message: str
) -> None:
    settings = _settings(tmp_path)
    path = tmp_path / "match-settings.json"
    raw = json.loads(path.read_bytes())
    raw["rules"].update(extra)
    _write(path, raw)
    with pytest.raises(ValueError, match=message):
        read_settings(path)

    tables = MatchFixture().tables
    tables["match_contexts"][0].update(first_server="A", rules_json=raw["rules"])
    with pytest.raises(ValueError, match=message):
        validate_match_rules(tables, settings.match)


def test_comparison_accepts_explicit_version_equal_to_legacy_rules(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    tables = MatchFixture().tables
    match = tables["match_contexts"][0]
    match["first_server"] = "A"
    match["rules_json"]["version"] = "jsta-2021.v1"
    validate_match_rules(tables, settings.match)


def test_frozen_release_rejects_mismatched_pin_and_overlapping_clip_boundaries(
    tmp_path: Path,
) -> None:
    entries: list[dict[str, Any]] = []
    splits: dict[str, dict[str, Any]] = {}
    for split, count in (("train", 47), ("val", 11), ("test", 11)):
        split_ids = []
        for _ in range(count):
            i = len(entries)
            name = f"video_000/clip_{i:03d}"
            path = tmp_path / f"clip-{i}.json"
            pin = _write(
                path,
                {
                    "dataset_id": "meiji_4cam",
                    "video_id": "video_000",
                    "clip_id": name,
                    "fps": 10,
                    "num_frames": 10,
                    "global_start_sec": i,
                    "global_end_sec": i + 1,
                },
            )
            entries.append(
                {
                    "clip_id": name,
                    "clip_json": {"path": path.name, "sha256": pin},
                    "fps": 10,
                    "frames": 10,
                }
            )
            split_ids.append(name)
        splits[split] = {"clip_ids": split_ids}
    manifest = {
        "benchmark_id": "meiji_4cam/example",
        "clips": entries,
        "splits": splits,
    }
    pin = _write(tmp_path / "manifest.json", manifest)
    release = FrozenRelease.read(tmp_path, pin)
    assert release.timeline["video_000/clip_068"] == ("test", 10, 10, 68, 69)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        FrozenRelease.read(tmp_path, "a" * 64)
    path = tmp_path / "clip-1.json"
    clip = json.loads(path.read_bytes())
    entries[1]["clip_json"]["sha256"] = _write(path, {**clip, "global_start_sec": 0.5})
    with pytest.raises(ValueError, match="disjoint source intervals"):
        FrozenRelease.read(tmp_path, _write(tmp_path / "manifest.json", manifest))


def _comparison_argv(root: Path, settings: Path, hitter: Path) -> list[str]:
    argv = ["comparison"]
    argv.extend(("--release-root", str(root), "--match-settings", str(settings)))
    argv.extend(("--hitter-reference", str(hitter)))
    for option in ("manifest", "match-settings", "hitter-reference", "terminal-gt"):
        argv.extend((f"--{option}-sha256", "a" * 64))
    for number, option in enumerate(
        ("gt-context", "hybrid-context", "auto-context", "observed-context", "owner-team"), 1
    ):
        argv.extend((f"--{option}", str(number)))
    return argv


def test_fixed_comparison_cli_rejects_unsegmented_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = _comparison_argv(tmp_path, tmp_path / "settings", tmp_path / "labels")
    argv.extend(("--unsegmented-context", "5", "--unsegmented-manifest-sha256", "b" * 64))
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as raised:
        main()
    assert raised.value.code == 2
    assert "unrecognized arguments: --unsegmented-context" in capsys.readouterr().err


def test_fixed_comparison_cli_validates_input_kinds_before_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = tmp_path / "settings"
    settings.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", _comparison_argv(tmp_path, settings, tmp_path))
    with pytest.raises(PathContractError, match="comparison.hitter_reference must be an existing file"):
        main()


def test_match_format_requires_s3_evidence_for_every_clip() -> None:
    fixture = MatchFixture()
    first, second = fixture.clip(), fixture.clip()
    fixture.add("team_pair_assignments", clip_id=first["id"], evidence_json={"players_per_side": 2})
    with pytest.raises(ValueError, match=f"hybrid: {second['clip_id']} has no S3 match format"):
        validate_match_format(fixture.tables, "doubles", scope="hybrid")
    row = fixture.add("team_pair_assignments", clip_id=second["id"], evidence_json={"players_per_side": 2})
    validate_match_format(fixture.tables, "doubles", scope="gt")
    with pytest.raises(ValueError, match="auto: .*S3 players_per_side=2 does not match singles"):
        validate_match_format(fixture.tables, "singles", scope="auto")
    row["evidence_json"]["players_per_side"] = 1
    with pytest.raises(ValueError, match=f"observed: {second['clip_id']} S3 players_per_side=1"):
        validate_match_format(fixture.tables, "doubles", scope="observed")


def test_substitution_paths_replace_one_component_at_each_step() -> None:
    directions = substitution_paths()
    for name, endpoints in (
        ("gt_to_auto", (REFERENCE, AUTOMATIC)),
        ("auto_to_gt", (AUTOMATIC, REFERENCE)),
    ):
        path = directions[name]
        assert (path[0][1], path[-1][1]) == endpoints
        assert {part for part, _ in path[1:]} == set(asdict(REFERENCE))
        for (_, before), (part, after) in zip(path, path[1:], strict=False):
            assert before == replace(after, **{part: getattr(before, part)})
    with pytest.raises(ValueError, match="matching confirmed point results"):
        replace(AUTOMATIC, score="projects_json")


def test_contact_matching_is_one_to_one_and_scoped_by_clip_and_kind() -> None:
    def event(
        key: int, clip: int, frame: int, kind: str = "shot", eligible: bool = True
    ) -> dict[str, Any]:
        return {
            "id": key,
            "clip_id": clip,
            "frame": frame,
            "kind": kind,
            "statistical_eligible": eligible,
        }

    reference = {
        "clips": [{"id": 1, "clip_id": "first"}, {"id": 2, "clip_id": "second"}],
        "ball_events": [
            event(10, 1, 8),
            event(11, 1, 11),
            event(12, 2, 11),
            event(13, 1, 22, "bounce"),
        ],
    }
    predicted = {
        "clips": [{"id": 4, "clip_id": "first"}, {"id": 3, "clip_id": "second"}],
        "ball_events": [
            event(14, 4, 10),
            event(15, 4, 12),
            event(16, 4, 22),
            event(17, 3, 11, eligible=False),
        ],
    }
    assert match_contacts(reference, predicted) == {10: 14, 11: 15}


def test_identity_alignment_learns_only_from_train() -> None:
    def tables(one: str, two: str) -> dict[str, list[dict[str, Any]]]:
        return {
            "clips": [
                {"id": 1, "clip_id": "train-clip", "split": "train"},
                {"id": 2, "clip_id": "test-clip", "split": "test"},
            ],
            "player_identity_maps": [
                {
                    "clip_id": clip,
                    "local_player_id": player,
                    "global_player_id": name,
                    "start_frame": 0,
                    "end_frame": 500 if clip == 2 else 10,
                }
                for clip, players in ((1, (one, two)), (2, (two, one)))
                for player, name in enumerate(players)
            ],
            "team_pair_assignments": [],
        }

    gt, predicted = tables("first", "second"), tables("anonymous-1", "anonymous-2")
    predicted["player_identity_maps"][2]["global_player_id"] = "anonymous-1"
    mapping, metrics = identity_accuracy(gt, predicted)
    assert mapping == {"anonymous-1": "first", "anonymous-2": "second"}
    assert metrics["test"]["player_track_frames"]["correct"] == 500
    assert metrics["test"]["player_track_frames"]["wrong"] == 500


def test_state_machine_replays_selected_annotated_contacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip_id = "video_000/clip_000"
    observed = ObservationClip(clip_id, FRAMES, FPS, "a" * 64, ace_arrays())
    settings = _settings(tmp_path)
    monkeypatch.setattr(
        substitutions, "read_observations", lambda *_args, **_kwargs: observed
    )
    rows = {clip_id: {"ball_events": {"component": {"sha256": "b" * 64}}}}
    release = FrozenRelease(tmp_path, "c" * 64, rows, {})
    fixture = MatchFixture()
    clip = fixture.clip()
    clip.update(clip_id=clip_id, fps=FPS, num_frames=FRAMES)
    point = fixture.point(clip)
    fixture.event(point, SERVE, "serve_overhead", 1, source_event_id="labeled-serve")
    fixture.event(
        point, LANDING, "bounce", kind="bounce", source_event_id="labeled-bounce"
    )
    last = fixture.event(
        point,
        SECOND_BOUNCE,
        "bounce",
        kind="bounce",
        source_event_id="labeled-second-bounce",
    )
    fixture.tables["match_contexts"][0]["dataset_id"] = "meiji_4cam"
    fixture.tables["event_streams"] = [
        {
            "clip_id": clip["id"],
            "coverage": [[0, FRAMES]],
            "input_sha256": "b" * 64,
            "source_kind": "annotation",
        }
    ]
    automatic = {
        "clips": [{**clip, "metadata_json": {"scene_assembly": {"sha256": "a" * 64}}}]
    }
    result = replay_annotation(release, fixture.tables, automatic, settings)[clip_id]
    assert result.outcome.winner_side == 1
    assert result.outcome.terminal_event_id == "labeled-second-bounce"
    assert result.outcome.serve_attempts[0].source_event_id == "labeled-serve"
    fixture.tables["ball_events"].remove(last)
    changed = replay_annotation(release, fixture.tables, automatic, settings)[clip_id]
    assert changed.outcome.terminal_event_id != "labeled-second-bounce"
    assert changed.provenance["contacts_sha256"] != result.provenance["contacts_sha256"]


def test_p0_rebuilds_the_selected_winners_and_leaves_score_rates_bounded(
    tmp_path: Path,
) -> None:
    fixture = MatchFixture()
    settings = _settings(tmp_path)
    fixture.tables["ingest_runs"] = [{"summary_json": {}}]
    for winner in ("A", "A", "A", "B"):
        clip = fixture.clip()
        fixture.point(
            clip, winner=winner, score_before_json={"games": [0, 1], "points": [0, 0]}
        )
    _replay_scores(fixture.tables, settings, reference_results=True)
    points = fixture.tables["points"]
    assert points[-1]["score_before_json"] == {"games": [0, 0], "points": [3, 0]}
    assert points[-1]["score_after_json"] == {"games": [0, 0], "points": [3, 1]}
    assert points[-1]["evidence_json"][SCORE_EVIDENCE]["observations"] == {
        "point_source": "projects_json"
    }
    data = statistics_input(
        fixture.tables, confirmed_outcomes=frozenset(point["id"] for point in points)
    )
    cells = {
        cell.record.metric_id: cell.record
        for cell in aggregate_cells(fixture.tables, data, scope={}, reference=True)
        if cell.record.subject_type == "team" and cell.record.subject_id == "A"
    }
    wins = cells["point.win_rate"]
    assert (wins.numerator, wins.denominator, wins.value) == (3, 4, 0.75)
    opportunities = cells["score.game_point_conversion_rate"]
    assert (
        opportunities.estimate_kind,
        opportunities.value,
        opportunities.lower_bound,
        opportunities.upper_bound,
    ) == (
        "bounds",
        None,
        0.0,
        1.0,
    )


def test_cell_join_preserves_a_bound_with_zero_independent_observations() -> None:
    metric_id = "point.win_rate"
    gt: dict[str, dict[str, Any]] = {metric: {} for metric in METRIC_DEFINITIONS}
    auto: dict[str, dict[str, Any]] = {metric: {} for metric in METRIC_DEFINITIONS}
    key: dict[str, Any] = {
        "subject_type": "team",
        "subject_id": "A",
        "filters": {},
        "bin_version": None,
    }
    gt[metric_id]["A"] = {
        **key,
        "value": {"value": 0.5, "status": "complete", "estimate_kind": "exact"},
    }
    auto[metric_id]["A"] = {
        **key,
        "value": {
            "value": None,
            "status": "unavailable",
            "estimate_kind": "bounds",
            "lower_bound": 0.0,
            "upper_bound": 1.0,
            "denominator": 0,
        },
    }
    auto[metric_id]["B"] = {
        **key,
        "subject_id": "B",
        "value": {
            "value": None,
            "status": "unavailable",
            "estimate_kind": "unavailable",
        },
    }
    sections = compare_cells({"gt": gt, "hybrid": gt, "auto": auto})
    report = sections["metrics"]
    assert set(report) == set(METRIC_DEFINITIONS) - set(sections["diagnostic_metrics"])
    assert set(sections["diagnostic_metrics"]) == {
        "conditional.landing_geometry_out_rate"
    }
    [a] = report[metric_id]["cells"]
    assert a["cells"]["auto"] == auto[metric_id]["A"]["value"]
    assert sections["common_cell_counts"]["auto"]["total"] == 1
    [extra] = sections["non_common_cells"]
    assert extra["metric_id"] == metric_id
    assert extra["subject_id"] == "B"
    assert extra["present_in"] == ["auto"]
    assert extra["absent_by_scope"] == {
        "gt": "subject_not_generated",
        "hybrid": "subject_not_generated",
    }


@pytest.mark.parametrize(("mode", "before"), [("gt", "visual"), ("auto", "rule")])
def test_visual_hitter_exchange_moves_only_matched_test_shots(
    mode: str, before: Literal["visual", "rule"]
) -> None:
    fixture = MatchFixture()
    clip = fixture.clip()
    clip.update(split="test", scene_npz_sha256="scene")
    fixture.mappings(clip)
    stream = "annotation" if mode == "gt" else "rule"
    clip["metadata_json"]["scene_assembly"] = {"sha256": "assembly"}
    fixture.tables["event_streams"] = [{
        "id": 1, "clip_id": clip["id"], "source_kind": stream,
        "input_sha256": "events", "status": "complete",
        "coverage": [[0, 120]],
    }]
    identities = fixture.tables["player_identity_maps"]
    for index, row in enumerate(identities):
        row.update(mapping_version=MAPPING_VERSION, evidence_json={"local_player_index": index})
    for row in fixture.tables["team_pair_assignments"]:
        row.update(
            assignment_version=ASSIGNMENT_VERSION,
            evidence_json={
                "global_player_ids": [
                    identities[key - 1]["global_player_id"]
                    for key in (row["first_identity_map_id"], row["second_identity_map_id"])
                ],
                "identity_scope": "fixture",
                "compatible_hitter_sources": [
                    {"scene_npz_sha256": "scene", "event_component_sha256": "events"},
                    {"scene_assembly_sha256": "assembly"},
                ],
                "scoring_team_missing_reason": None,
            },
        )
    point = fixture.point(clip)
    serve = fixture.event(point, 10, "serve_overhead", -1, event_source=stream)
    returned = fixture.event(point, 25, "groundstroke_forehand", 1, event_source=stream)
    rally = fixture.event(point, 40, "groundstroke_forehand", -1, event_source=stream)
    unmatched = fixture.event(point, 50, "groundstroke_forehand", 1, event_source=stream)
    fixture.attempt(point, serve, 1, "in")
    fixture.attribute_to(serve, "A")
    for shot in (returned, rally, unmatched):
        fixture.attribute_to(shot, "B")
    labeled_shots = [
        (VisualLabel(
            clip["clip_id"], shot["source_event_id"], shot["frame"], shot["subtype"],
            "test", *({"A": (11, 0), "B": (21, 2)}[team]), "confirmed", "visual",
        ), shot)
        for shot, team in ((serve, "A"), (returned, "B"), (rally, "A"), (unmatched, "B"))
    ]
    matches = {row["id"]: row["id"] for row in (serve, returned, rally)}
    gt_labels, rule_labels, eligible = common_test_hitters(labeled_shots, matches)
    assert eligible == 4
    assert len(gt_labels) == len(rule_labels) == 3
    policy = InputPolicy.for_mode(mode, event_source=stream)
    data = statistics_input(fixture.tables, input_policy=policy)
    comparison = compare_hitters(
        fixture.tables, data, gt_labels if mode == "gt" else rule_labels, policy, before=before
    )
    counts = {
        (row["subject_type"], row["subject_id"]): tuple(
            row["cells"][phase]["value"] for phase in ("before", "after")
        )
        for row in comparison["metrics"]["shot.count"]["cells"]
    }
    a, b = ((2, 1), (1, 2)) if before == "visual" else ((1, 2), (2, 1))
    assert counts["player", "A1"] == counts["pair", "A1+A2"] == a
    assert counts["player", "B1"] == counts["pair", "B1+B2"] == b
    assert fixture.tables["shot_attributions"][2]["global_player_id"] == "B1"


def test_adjacent_step_records_why_a_bin_was_added_or_removed() -> None:
    metric_id = "conditional.landing_out_rate"

    def index(*bins: str) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {
            metric: {} for metric in METRIC_DEFINITIONS
        }
        for label in bins:
            result[metric_id][label] = {
                "subject_type": "team",
                "subject_id": "A",
                "filters": {"bins": {"contact_height": label}},
                "bin_version": "1",
                "value": {
                    "value": None,
                    "status": "unavailable",
                    "estimate_kind": "unavailable",
                },
            }
        return result

    before, after = index("mid", "low"), index("mid", "high")
    after[metric_id]["mid"]["value"]["confirmation_evidence"] = {"by_route": {}}
    counts, extras = changes(before, after)
    assert counts[metric_id]["added"] == counts[metric_id]["removed"] == 1
    assert counts[metric_id]["changed"] == 0
    assert {
        row["change"]: (row["filters"]["bins"], row["absent_by_scope"])
        for row in extras
    } == {
        "added": ({"contact_height": "high"}, {"before": "bin_not_generated"}),
        "removed": ({"contact_height": "low"}, {"after": "bin_not_generated"}),
    }


def test_oracle_score_substitution_branches_on_a_point_rule_hold(
    tmp_path: Path,
) -> None:
    fixture = MatchFixture()
    fixture.tables["ingest_runs"] = [{"summary_json": {}}]
    clip = fixture.clip()
    fixture.point(
        clip, point_key="point", evidence_json={"hold_reason": "contact_side_unknown"}
    )
    _replay_scores(fixture.tables, _settings(tmp_path), reference_results=False)
    [point] = fixture.tables["points"]
    evidence = point["evidence_json"][SCORE_EVIDENCE]
    assert evidence["hold_reason"] is None
    assert evidence["observations"]["point_inference_hold"] == "contact_side_unknown"
    assert {edge["winner"] for edge in evidence["transitions"]} == {"A", "B"}
    assert (
        fixture.tables["clips"][0]["metadata_json"]["point_inference"]["boundaries"]
        == "oracle_clip"
    )


@pytest.mark.parametrize(
    ("candidate_bounds", "opening", "matched"),
    [
        ([(70, 90)], 12, False),
        ([(70, 90), (4, 12)], 12, True),
        ([(0, 12), (70, 90)], None, True),
    ],
    ids=["single_outside_opening", "multiple_opening", "multiple_terminal_fallback"],
)
def test_observed_points_use_the_c3_reference_anchor(
    candidate_bounds: list[tuple[int, int]], opening: int | None, matched: bool
) -> None:
    reference = MatchFixture()
    clip = reference.clip()
    before = {"games": [0, 0], "points": [0, 0]}
    after = {"games": [0, 0], "points": [1, 0]}
    point = reference.point(clip, score_before_json=before, score_after_json=after)
    policy = DEFAULT_OUTCOME_GT_POLICY
    reference.gt_release()
    label = reference.gt_label(point, "out_long", terminal_frame=80)
    if opening is not None:
        serve = reference.event(point, opening, "serve_overhead")
        reference.gt_attempt(label, serve, 1, "in")

    observed = MatchFixture()
    observed_clip = observed.clip()
    observed.tables["point_outcome_predictions"] = []
    for start, end in candidate_bounds:
        # The single spurious candidate also carries the exact facts. They
        # must only count when the candidate covers the reference anchor.
        correct = len(candidate_bounds) == 1 or start == (4 if opening is not None else 70)
        outcome = asdict(PointOutcome(terminal_cause="out_long" if correct else "net_error"))
        prediction = observed.add(
            "point_outcome_predictions",
            input_mode="auto_events",
            **{field: outcome.pop(field) for field in OUTCOME_COLUMNS},
            evidence_json=outcome,
        )
        observed.point(
            observed_clip,
            winner="A" if correct else "B",
            outcome_prediction_id=prediction["id"],
            start_frame=start,
            end_frame=end,
            evidence_json={
                SCORE_EVIDENCE: {
                    "transitions": [
                        {
                            "before": {"count": before, "first_server": "A", "team_a_court_side": 1, "hard_tiebreak_phase": 0},
                            "after": {"count": after, "first_server": "A", "team_a_court_side": 1, "hard_tiebreak_phase": 0},
                            "server": "A",
                            "winner": "A",
                        }
                    ] if correct else [],
                    "hold_reason": None,
                },
            },
        )
    result = point_score_accuracy(
        reference.tables, observed.tables, policy, boundaries="observed"
    )["train"]
    assert result["points_per_clip"] == {len(candidate_bounds): 1}
    assert result["winner_team"]["correct"] == int(matched)
    assert result["winner_team"]["missing"] == int(not matched)
    assert result["terminal_cause"]["correct"] == int(matched)
    assert result["score_after"]["contains_reference"] == int(matched)
    assert result["score_after"]["holds_by_reason"] == (
        {} if matched else {"observed_point_does_not_contain_reference_frame": 1}
    )
