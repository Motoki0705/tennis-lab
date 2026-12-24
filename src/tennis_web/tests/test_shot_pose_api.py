"""Shot pose pages and skeleton details served from the saved analytics rows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, update

from src.tennis_scene.analytics.db.models import ShotPoseSample
from src.tennis_scene.analytics.db.shot_pose import store_shot_pose
from src.tennis_scene.analytics.db.statistics import generate_statistics
from src.tennis_scene.analytics.metrics import ANNOTATED_SEQUENCE, REVIEWED_SEQUENCE
from src.tennis_scene.analytics.shot_pose import ShotPoseScene, shot_pose_rows
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_inputs import statistics_input
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy
from src.tennis_web.backend.schemas import EstimationSource, ShotPoseQuery
from src.tennis_web.backend.shot_pose import (
    CourtEnd,
    CourtEnds,
    shot_pose_detail,
    shot_pose_page,
)
from src.tennis_web.tests.api_support import approve_for_matches, web_client
from src.tennis_web.tests.test_sequence_api import _prepare_reviewed_sequence
from src.utils.schema.player import COCO_KP_IDX
from tests.integration.tennis_scene.analytics.conftest import postgres_db as postgres_db
from tests.support.tennis_scene.analytics_shot_pose import (
    posture_scene,
    shot_pose_match,
)

SOURCE = EstimationSource(estimation_mode="strict")


def _ends(end: int | None) -> CourtEnds:
    def resolve(row: Row) -> CourtEnd:
        if row["pose_missing_reason"] is not None:
            return None, None, row["pose_missing_reason"]
        return (end, "pair_assignment", None) if end is not None else (None, None, "court_end_unresolved")

    return resolve


def _hip_window(skeleton: dict[str, Any] | None) -> dict[str, Any] | None:
    """The hips of the skeleton window, as ``read_shot_pose_rows`` selects them."""
    if skeleton is None:
        return None
    return {
        "start_frame": skeleton["start_frame"],
        "positions": [joints[COCO_KP_IDX[f"{side}_hip"]] for joints in skeleton["frames"] for side in ("left", "right")],
    }


def _saved() -> tuple[dict[int, Row], list[Row]]:
    fixture, _ = shot_pose_match()
    rows, _ = shot_pose_rows(
        fixture.tables, statistics_input(fixture.tables).contacts, lambda _: posture_scene(fps=30.0),
    )
    for row in rows:
        row["hip_window"] = _hip_window(row["skeleton_json"])
        row["input_sha256"] = "c" * 64
        row["evidence_json"]["input"] = {
            "manifest_sha256": "d" * 64, "scene_schema_version": 5, "scene_sha256": "e" * 64,
            "scene_index_sha256": "f" * 64, "scene_metadata_sha256": "1" * 64, "pose_version": "shot_pose.v1",
        }
    return {clip["id"]: clip for clip in fixture.tables["clips"]}, rows


def _listed(rows: list[Row]) -> list[Row]:
    """Rows as the list endpoint reads them: without the skeleton window."""
    return [{key: value for key, value in row.items() if key != "skeleton_json"} for row in rows]


def _geometry(event: int, frame: float, ball: tuple[float, float, float] | None, reason: str | None = None) -> Row:
    return {"ball_event_id": event, "quality_json": {"contact": {
        "fit_missing_reason": reason, "time_s": None if ball is None else frame / 30,
        "position_xyz_m": None if ball is None else list(ball),
    }}}


PARITY = Path(__file__).with_name("shot-pose-parity.json")
_LABELS: dict[str, dict[str, Any]] = {
    "success": {"outcome": "success", "outcome_basis": "continued_play", "miss_kind": None, "outcome_held_reason": None},
    "net_error": {"outcome": "miss", "outcome_basis": "reviewed_terminal_error", "miss_kind": "net_error", "outcome_held_reason": None},
    "out_long": {"outcome": "miss", "outcome_basis": "reviewed_terminal_error", "miss_kind": "out_long", "outcome_held_reason": None},
    "held": {"outcome": "held", "outcome_basis": None, "miss_kind": None, "outcome_held_reason": "outcome_unconfirmed"},
}
# (player, stroke, label, point, trunk, knee, pose missing reason); a None value is held as weak_views.
_PARITY_SHOTS: list[tuple[str | None, str | None, str, int, float | None, float | None, str | None]] = [
    ("b1", "forehand", "success", 1, 10.0, 31.25, None),
    ("b1", "forehand", "success", 2, 12.3, None, None),
    ("b1", "forehand", "success", 2, 14.0, 44.125, None),
    ("b1", "forehand", "success", 3, 16.1, 38.5, None),
    ("b1", "forehand", "success", 4, 18.0, 40.0, None),
    ("b1", "forehand", "success", 5, 14.0, 52.75, None),
    ("b1", "forehand", "net_error", 6, 22.123456789, 30.0, None),
    ("b1", "forehand", "out_long", 7, 19.5, 28.0, None),
    ("b1", "forehand", "net_error", 8, 25.75, None, None),
    ("b1", "forehand", "net_error", 9, 21.0, 26.5, None),
    ("b1", "forehand", "out_long", 10, 23.3, 33.0, None),
    ("b1", "forehand", "held", 11, 40.0, 40.0, None),
    ("a1", "backhand", "success", 12, 9.0, 20.0, None),
    ("a1", "backhand", "success", 13, None, None, "scene_identity_unknown"),
    ("a1", "backhand", "success", 14, 11.0, 24.0, None),
    ("a1", "backhand", "success", 15, 13.0, 22.0, None),
    ("a1", "volley_forehand", "success", 16, 13.0, 22.0, None),
    (None, "smash", "success", 17, 30.0, 30.0, "hitter_unresolved"),
    ("a2", None, "success", 18, 12.0, 15.0, None),
]


def _parity_rows() -> tuple[dict[int, Row], list[Row]]:
    """Listed rows covering distributions, ties, holds and miss kinds, in shot order."""
    clips, rows = _saved()
    base = rows[1]
    shots = []
    for index, (player, stroke, label, point, trunk, knee, pose) in enumerate(_PARITY_SHOTS, start=100):
        values: list[tuple[str, float | None, str | None]] = [
            (name, None if pose else value, pose or (None if value is not None else "weak_views"))
            for name, value in (("trunk_lean", trunk), ("knee_flexion", knee))
        ]
        shots.append({
            **base, **_LABELS[label], "ball_event_id": index, "point_id": point, "player_id": player, "stroke": stroke,
            "side": None if player is None else player[0].upper(), "pose_missing_reason": pose,
            **{f"{name}_deg": value for name, value, _ in values},
            **{f"{name}_missing_reason": reason for name, _, reason in values},
            "hitter_slot": None if pose == "hitter_unresolved" else base["hitter_slot"],
            "local_track_id": None if pose == "hitter_unresolved" else base["local_track_id"],
        })
    return clips, _listed(shots)


def _parity_page() -> dict[str, Any]:
    clips, rows = _parity_rows()
    geometries = {
        row["ball_event_id"]: _geometry(row["ball_event_id"], 40.5, (0.6, 5.5 + 0.01 * index, 0.8))
        for index, row in enumerate(rows)
    }
    geometries[102] = _geometry(102, 40.5, None, "trajectory_residual_too_large")
    page: dict[str, Any] = shot_pose_page(
        rows, clips, REVIEWED_SEQUENCE, ShotPoseQuery(limit=500), generation="parity", source=SOURCE, names={},
        ends=_ends(1), geometries=geometries,
    ).model_dump(mode="json", by_alias=True)
    return page


def test_frontend_parity_page_is_the_backend_page() -> None:
    """The frontend recomputes these summaries from the rows; both sides read this page."""
    page = _parity_page()
    assert json.loads(PARITY.read_text(encoding="utf-8")) == page
    groups = {(g["playerId"], g["stroke"], g["outcome"], g["missKind"]): g for g in page["groups"]}
    success = groups["b1", "forehand", "success", None]["trunkLean"]
    # NumPy's linear percentile: 12.3 + 1.7 * 0.25 and, from the upper end, 16.1 - 2.1 * 0.25.
    assert success["distribution"] == {"q1": pytest.approx(12.725), "median": 14.0, "q3": pytest.approx(15.575)}
    assert success["exampleShotId"] == "s-102" and success["pointCount"] == 5
    assert groups["b1", "forehand", "miss", None]["kneeFlexion"]["distributionHoldReason"] == "fewer_than_min_shots"
    assert groups["b1", "forehand", "miss", "net_error"]["shotCount"] == 3
    backhand = groups["a1", "backhand", "success", None]["trunkLean"]
    assert backhand["exampleShotId"] == "s-114" and backhand["missingByReason"] == {"scene_identity_unknown": 1}


def test_page_filters_rows_but_summarizes_the_whole_match() -> None:
    clips, rows = _saved()
    names = {"B1": "選手乙"}
    page = shot_pose_page(
        _listed(rows), clips, REVIEWED_SEQUENCE, ShotPoseQuery(stroke="forehand"),
        generation="g" * 64, source=SOURCE, names=names, ends=_ends(1), geometries={},
    ).model_dump(mode="json", by_alias=True)
    assert page["unavailableReason"] is None and page["poseVersion"] == "shot_pose.v1"
    assert page["definition"]["timingGatesDeg"] == {"trunkLeanDeg": 8.0, "kneeFlexionDeg": 12.0}
    assert page["total"] == 1
    [row] = page["rows"]
    assert (row["shotId"], row["pointId"], row["clipId"], row["frame"]) == ("s-2", "p-1", "video/clip01", 40)
    assert (row["playerId"], row["displayName"], row["side"], row["stroke"]) == ("B1", "選手乙", "B", "forehand")
    assert row["timeSec"] == pytest.approx(40 / 30)
    assert row["outcome"] == {
        "group": "success", "basis": "continued_play", "missKind": None, "heldReason": None,
        "routes": ["continued_play"], "sources": ["derived_annotation_score"], "outcomeGtLabelIds": [],
    }
    assert row["trunkLean"]["valueDeg"] == pytest.approx(30.0)
    assert row["trunkLean"]["windowCoverage"] == 1.0 and row["sequenceMissingReason"] is None
    assert row["evidence"]["scenePlayerId"] == "player_03"
    assert page["coverage"]["shots"] == 3
    assert page["coverage"]["byOutcome"] == {"held": 2, "success": 1}
    assert page["coverage"]["poseMissingByReason"] == {"hitter_unresolved": 1}
    [group] = page["groups"]
    assert (group["playerId"], group["stroke"], group["outcome"], group["shotCount"]) == ("B1", "forehand", "success", 1)
    assert group["trunkLean"]["distribution"] is None
    assert group["trunkLean"]["distributionHoldReason"] == "fewer_than_min_shots"
    assert group["trunkLean"]["exampleShotId"] == "s-2"
    paged = shot_pose_page(
        _listed(rows), clips, REVIEWED_SEQUENCE, ShotPoseQuery(offset=1, limit=1), generation="g", source=SOURCE, names={},
        ends=_ends(None), geometries={},
    )
    assert paged.total == 3 and [item.shot_id for item in paged.rows] == ["s-2"]
    assert paged.rows[0].sequence_missing_reason == "court_end_unresolved"
    assert paged.groups == shot_pose_page(
        _listed(rows), clips, REVIEWED_SEQUENCE, ShotPoseQuery(outcome="miss"), generation="g", source=SOURCE, names={},
        ends=_ends(1), geometries={},
    ).groups


def test_empty_pages_name_why_there_is_no_pose() -> None:
    clips, _ = _saved()
    for mode, reason in ((ANNOTATED_SEQUENCE, "reviewed_sequence_required"), (REVIEWED_SEQUENCE, "shot_pose_requires_extraction")):
        page = shot_pose_page([], clips, mode, ShotPoseQuery(), generation="g", source=SOURCE, names={}, ends=_ends(1), geometries={})
        assert page.unavailable_reason == reason and page.rows == [] and page.groups == []


def test_detail_draws_the_skeleton_in_the_shot_list_court_frame() -> None:
    clips, rows = _saved()
    row = rows[1]
    detail = shot_pose_detail(row, clips[1], generation="g", source=SOURCE, names={}, ends=_ends(1), geometries={})
    sequence = detail.sequence
    assert sequence is not None and detail.shot.sequence_missing_reason is None
    skeleton = row["skeleton_json"]
    assert (sequence.fps, sequence.contact_frame, sequence.start_frame) == (30, 40, 28)
    assert len(sequence.frames) == len(sequence.ball) == 19
    assert sequence.contact_window is not None
    assert (sequence.contact_window.start, sequence.contact_window.end) == (-2 / 30, 2 / 30)
    contact = sequence.frames[12]
    assert contact.t == 0 and sequence.frames[0].t == pytest.approx(-0.4)
    assert sequence.frames[-1].t == pytest.approx(0.2)
    # Pair A at the positive end: the court frame turns x and y over, as the shot list does.
    x, y, z = skeleton["frames"][12][0]
    assert contact.joints[0] == (-x, -y, z)
    assert sequence.ball[0] == (-skeleton["ball"][0][0], -skeleton["ball"][0][1], skeleton["ball"][0][2])
    assert sequence.court_end_source == "pair_assignment"
    kept = shot_pose_detail(row, clips[1], generation="g", source=SOURCE, names={}, ends=_ends(-1), geometries={}).sequence
    assert kept is not None and kept.frames[12].joints[0] == (x, y, z)
    unresolved = shot_pose_detail(row, clips[1], generation="g", source=SOURCE, names={}, ends=_ends(None), geometries={})
    assert unresolved.sequence is None and unresolved.shot.sequence_missing_reason == "court_end_unresolved"
    held = shot_pose_detail(rows[0], clips[1], generation="g", source=SOURCE, names={}, ends=_ends(1), geometries={})
    assert held.sequence is None and held.shot.sequence_missing_reason == "hitter_unresolved"


def test_contact_form_joins_the_fitted_contact_in_the_shot_list_court_frame() -> None:
    clips, rows = _saved()
    # The B1 hitter stands still with the hips at (0, 6, 0.95) in the scene. The ball is met nearer the net.
    geometry = _geometry(2, 40.5, (0.6, 5.5, 0.8))
    row = _listed(rows)[1]

    def shot(end: int | None, geometries: dict[int, Row]) -> dict[str, Any]:
        page = shot_pose_page(
            [row], clips, REVIEWED_SEQUENCE, ShotPoseQuery(), generation="g", source=SOURCE, names={}, ends=_ends(end),
            geometries=geometries,
        ).model_dump(mode="json", by_alias=True)
        assert page["contactFormVersion"] == "contact_form.v1"
        [found] = page["rows"]
        return dict(found)

    form = shot(1, {2: geometry})["contactForm"]
    assert form["offsetSec"] == pytest.approx(0.5 / 30, abs=1e-5)
    assert form["ball"] == pytest.approx([-0.6, -5.5, 0.8]) and form["hip"] == pytest.approx([0, -6, 0.95])
    assert [form[key] for key in ("heightM", "frontM", "sideM", "speedMps")] == pytest.approx([0.8, 0.5, 0.6, 0], abs=1e-6)
    turned = shot(-1, {2: geometry})["contactForm"]
    assert turned["ball"] == pytest.approx([0.6, 5.5, 0.8]) and turned["frontM"] == pytest.approx(0.5)
    for end, geometries, reason in (
        (1, {}, "shot_geometry_missing"),
        (1, {2: _geometry(2, 40.5, None, "contact_time_unresolved")}, "contact_time_unresolved"),
        (None, {2: geometry}, "court_end_unresolved"),
    ):
        held = shot(end, geometries)
        assert held["contactForm"] is None and held["contactFormMissingReason"] == reason
    [unresolved] = shot_pose_page(
        _listed(rows)[:1], clips, REVIEWED_SEQUENCE, ShotPoseQuery(), generation="g", source=SOURCE, names={}, ends=_ends(1),
        geometries={1: geometry},
    ).rows
    assert unresolved.contact_form is None and unresolved.contact_form_missing_reason == "hitter_unresolved"


def test_a_serve_names_why_its_hip_speed_is_withheld() -> None:
    clips, rows = _saved()
    row = _listed(rows)[1]
    speeds = {}
    for stroke in ("serve_overhead", "forehand"):
        [found] = shot_pose_page(
            [{**row, "stroke": stroke}], clips, REVIEWED_SEQUENCE, ShotPoseQuery(), generation="g", source=SOURCE, names={},
            ends=_ends(1), geometries={2: _geometry(2, 40.5, (0.6, 5.5, 0.8))},
        ).rows
        form = found.contact_form
        assert form is not None and form.front_m == pytest.approx(0.5)
        speeds[stroke] = (form.velocity is None, form.speed_mps is None, form.forward_speed_mps is None, form.speed_missing_reason)
    assert speeds == {
        "serve_overhead": (True, True, True, "hip_speed_unreliable_for_serves"), "forehand": (False, False, False, None),
    }


@pytest.mark.integration
@pytest.mark.postgres
def test_saved_shot_pose_is_served_for_the_reviewed_generation(
    postgres_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, observed, _, gt_sha = _prepare_reviewed_sequence(postgres_db, tmp_path, monkeypatch)
    owner, match_id = source["owner_team_id"], source["match_context_id"]
    [clip] = observed.release.clips
    monkeypatch.setattr(ShotPoseScene, "read", staticmethod(
        lambda _: posture_scene(
            frames=clip.clip.num_frames, fps=clip.clip.fps, tracks=(1, 2, 3, 4), registry=("a1", "a2", "b3", "b4"),
        ),
    ))
    policy = OutcomeGtPolicy(gt_sha, ("human_reviewed",), "high")
    report = generate_statistics(postgres_db, mode=REVIEWED_SEQUENCE, outcome_gt=policy, **source)
    url = f"/v0/matches/m-{match_id}/shot-poses"
    with web_client(postgres_db) as (client, schema):
        assert client.get(url).status_code == 401
        approve_for_matches(client, postgres_db, schema, [match_id])
        empty = client.get(url).raise_for_status().json()
        assert empty["unavailableReason"] == "shot_pose_requires_extraction"
        assert empty["rows"] == [] and empty["generation"] == report["generation"]

        args = dict(owner_team_id=owner, match_context_id=match_id, manifest_sha256=source["manifest_sha256"], outcome_gt=policy)
        receipt = store_shot_pose(postgres_db, tmp_path, **args)
        assert store_shot_pose(postgres_db, tmp_path, **args) == receipt
        assert receipt["coverage"]["shots"] == 1 and receipt["scene_player_mismatches"] == 0

        # Shot pose is not a metric input: the saved generation stays current.
        page = client.get(url).raise_for_status().json()
        assert page["generation"] == report["generation"] and page["unavailableReason"] is None
        [row] = page["rows"]
        [point] = client.get(f"/v0/matches/m-{match_id}").raise_for_status().json()["points"]
        assert row["shotId"] == point["shots"][0]["id"] and row["pointId"] == point["id"]
        assert row["hitterSlot"] == 0 and row["evidence"]["scenePlayerId"] == row["playerId"] == "a1"
        assert row["input"]["sceneSha256"] == clip.provenance["scene_npz"]["sha256"]
        assert row["inputSha256"] == receipt["input_sha256"]
        assert client.get(url, params={"estimationMode": "strict"}).raise_for_status().json()["rows"] == [row]
        assert client.get(url, params={"stroke": "forehand"}).raise_for_status().json()["total"] == 0
        assert client.get(url, params={"stroke": "lob"}).status_code == 422
        assert client.get(url, params={"limit": 501}).status_code == 422

        detail = client.get(f"{url}/{row['shotId']}").raise_for_status().json()
        assert detail["shot"] == row
        # This match registers no court-end input, so the shot list draws no trajectory either.
        assert row["sequenceMissingReason"] == "court_end_input_unregistered" and detail["sequence"] is None
        assert row["trunkLean"]["valueDeg"] == pytest.approx(30.0)
        # An ID no bigint can hold is unknown too, not a database failure.
        for missing in ("s-999999", "s-0", "x-1", f"s-{2**63}"):
            assert client.get(f"{url}/{missing}").status_code == 404

        with postgres_db.begin() as connection:
            connection.execute(update(ShotPoseSample).values(quality_json={}))
        with pytest.raises(ValueError, match="disagrees"):
            store_shot_pose(postgres_db, tmp_path, **args)

