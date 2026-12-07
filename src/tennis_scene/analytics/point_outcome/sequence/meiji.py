"""Load the fixed Meiji V6 observations and its separately pinned references."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np

from src.tennis_scene.analytics.geometry_v4 import SPLIT_COUNTS
from src.tennis_scene.analytics.identity.pairs import ASSIGNMENT_VERSION
from src.tennis_scene.analytics.ingest.auto import read_auto_identities
from src.tennis_scene.analytics.ingest.published_clip import (
    MATCH_ANNOTATION_SHA256,
    MATCH_ID,
)
from src.tennis_scene.analytics.ingest.score_adapter import (
    ScoredVideo,
    read_scores,
)
from src.tennis_scene.analytics.ingest.v4_reader import (
    MEIJI_V4_MANIFEST_SHA256,
    V4Release,
    read_annotation_components,
    read_v4,
)
from src.tennis_scene.analytics.outcome_gt.serve_evidence import (
    ServeObservations,
    classify_serve_attempts,
    read_serve_observations,
)
from src.tennis_scene.analytics.outcome_gt.vocabulary import (
    GT_VERSION,
    TERMINAL_GT_SHA256,
)
from src.tennis_scene.analytics.player_observations.inputs import FrozenInputs
from src.tennis_scene.analytics.point_outcome.auto_point import BoundaryKind
from src.tennis_scene.analytics.point_outcome.flight_bounds import (
    ball_out_of_player_reach,
)
from src.tennis_scene.analytics.point_outcome.ground_truth import (
    GroundTruth,
    load_ground_truth,
    scored_clip_timeline,
)
from src.tennis_scene.analytics.point_outcome.inputs import read_observations
from src.tennis_scene.analytics.point_outcome.rules import court_side
from src.tennis_scene.analytics.point_outcome.scoring import side_for_team
from src.tennis_scene.analytics.point_outcome.sequence.contracts import MatchInput
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import (
    ReferenceAttempt,
    ReferencePoint,
    References,
)
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    ClipObservation,
    CourtRoster,
    annotation_events,
    court_rosters,
    excluded_contact_windows,
    residual_ball_windows,
)
from src.tennis_scene.analytics.profiles import SOFT_TENNIS_STANDARD
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.schema import SceneResult
from src.utils.configuration import PathResolver
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.tennis_match import (
    InitialCondition,
    MatchSetup,
    PointWon,
    initial_states,
    point_context,
    transition,
)
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import ScoreCount, game_ended, other_side, require_side

V6_MANIFEST = "24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955"
V6_SUMS = "f6cd65e6b93c5883110ea49272ccc8c928c165860aa155f2427c4e702b0a46a4"
V6_IDENTITY_LINKS = "1c4ec231365bc6b39f23f4f884ec1c6c715449bfd3f04c2ef762647a23e35d10"
Opening = Literal["unknown", "c2"]
_ROSTER_SCENE_COLUMNS = (
    "player_position",
    "player_valid",
    "player_track_ids",
    "player_yaw",
    "court_kp",
    "court_vis",
)


@dataclass(frozen=True, slots=True)
class MeijiObservations:
    match: MatchInput
    release: V4Release
    pins: dict[str, str]


def read_meiji_observations(
    root: Path,
    *,
    boundaries: BoundaryKind,
    opening: Opening,
    identity: Literal["match_default", "gt_id"] | None = "match_default",
) -> MeijiObservations:
    release_root = root / "benchmarks" / "multiview-v6"
    release = read_annotation_components(release_root, manifest_sha256=V6_MANIFEST)
    if (
        release.benchmark_id != "meiji_4cam/multiview-v6"
        or release.sha256sums_sha256 != V6_SUMS
        or Counter(clip.split for clip in release.clips) != SPLIT_COUNTS
    ):
        raise ValueError("Expected the pinned 47/11/11 Meiji V6 release")
    manifest = read_pinned_json(release_root / "manifest.json", V6_MANIFEST)
    rows = {row["clip_id"]: row for row in manifest["clips"]}
    if identity is None:
        sidecars = None
    elif identity == "match_default":
        links_dir = (
            release_root.with_name("multiview-v6-identity")
            / V6_MANIFEST
            / "match_default"
        )
        sidecars = read_auto_identities(links_dir, V6_IDENTITY_LINKS, V6_MANIFEST)
    elif identity == "gt_id":
        sidecars = (
            FrozenInputs.read(release_root, V6_MANIFEST).identity("gt_id").sidecars
        )
    else:
        raise ValueError("Unknown identity condition")
    if sidecars is not None and sidecars.per_clip.keys() != rows.keys():
        raise ValueError("V6 automatic player links must cover the same clips")

    setups = {
        "unknown": InitialCondition(ScoreCount()),
        "c2": InitialCondition(ScoreCount(), first_server="A", team_a_end=1),
    }
    setup = MatchSetup(ScoringRules.soft_tennis(9), "doubles", (setups[opening],))
    ordered = sorted(
        release.clips,
        key=lambda clip: (clip.global_start_sec, clip.global_end_sec, clip.clip_id),
    )
    clips = []
    for clip in ordered:
        session = read_observations(
            release_root,
            rows[clip.clip_id],
            with_players=False,
            extra_columns=_ROSTER_SCENE_COLUMNS if sidecars is not None else ("player_position", "player_valid"),
        )
        track = session.trajectory(clip.coverage)
        for array in (track.positions, track.valid, clip.coverage):
            array.flags.writeable = False
        rosters: tuple[CourtRoster, ...] = ()
        if sidecars is not None:
            scene = SceneResult(
                num_frames=session.frames,
                fps=session.fps,
                width=clip.clip.width,
                height=clip.clip.height,
                court_kp=session.arrays["court_kp"],
                court_vis=session.arrays["court_vis"],
                player_position=session.arrays["player_position"],
                player_valid=session.arrays["player_valid"],
                player_yaw=session.arrays["player_yaw"],
                player_track_ids=session.arrays["player_track_ids"],
                metadata={"players_per_side": 2},
            )
            rosters = court_rosters(clip.clip_id, scene, sidecars)
        clips.append(
            ClipObservation(
                clip.clip_id,
                clip.global_start_sec,
                clip.global_end_sec,
                track,
                annotation_events(clip.events),
                rosters,
                excluded_contact_windows=excluded_contact_windows(
                    clip.events, num_frames=session.frames
                ),
                dead_ball_windows=residual_ball_windows(
                    clip.provenance["unlabelable_intervals"]
                ),
                restart_blockers=tuple(
                    event.frame
                    for event in clip.events
                    if not event.adopted_in_v4
                    and (
                        event.kind == "unknown"
                        or event.kind == "shot"
                        and event.evidence.get("old_subtype") in (
                            None, "serve", "serve_overhead", "serve_underhand"
                        )
                    )
                ),
                unadopted_shot_frames=tuple(
                    event.frame
                    for event in clip.events
                    if not event.adopted_in_v4 and event.kind in ("shot", "unknown")
                ),
                ball_out_of_reach=ball_out_of_player_reach(
                    track, session.arrays["player_position"], session.arrays["player_valid"], 4
                ),
            )
        )
    pins = {"v6_manifest_sha256": V6_MANIFEST, "v6_sums_sha256": V6_SUMS}
    if sidecars is not None:
        pins.update(
            player_identity_links_sha256=sidecars.links_sha256,
            player_identity_registry_sha256=sidecars.links["identity_registry_sha256"],
            court_pair_assignment_version=ASSIGNMENT_VERSION,
        )
    return MeijiObservations(
        MatchInput(setup, SOFT_TENNIS_STANDARD, tuple(clips), boundaries), release, pins
    )


def _check_reference_timeline(v4: V4Release, v6: V4Release) -> None:
    for old, current in zip(v4.clips, v6.clips, strict=True):
        if (
            (
                old.clip_id,
                old.split,
                old.clip.num_frames,
                old.clip.fps,
                old.global_start_sec,
                old.global_end_sec,
            )
            != (
                current.clip_id,
                current.split,
                current.clip.num_frames,
                current.clip.fps,
                current.global_start_sec,
                current.global_end_sec,
            )
            or old.events != current.events
            or not np.array_equal(old.coverage, current.coverage)
        ):
            raise ValueError(
                f"{current.clip_id}: V6 annotation or timeline differs from the frozen V4 reference"
            )


def _reference_points(
    video: ScoredVideo,
    ground_truth: GroundTruth,
    serves: ServeObservations,
    setup: MatchSetup,
    *,
    first_server_is_a: bool = False,
) -> tuple[ReferencePoint, ...]:
    if not video.match_complete or video.match.rules != setup.rules:
        raise ValueError(
            "Require a complete confirmed Meiji ledger with matching rules"
        )
    first = video.clips[0]
    attempts_at_open = ground_truth.points[first.v4.clip_id].serve_attempts
    first_id = attempts_at_open[0].source_event_id if attempts_at_open else None
    first_end = next(
        (
            court_side(event.court_side or 0)
            for event in first.v4.events
            if event.source_event_id == first_id
        ),
        None,
    )
    if first_end is None:
        raise ValueError("The Meiji reference lacks an opening serving end")
    flip = first_server_is_a and video.match.first_server == "B"
    first_server = "A" if flip else video.match.first_server
    opening_end = side_for_team(first_server, first_end)
    reference_setup = replace(
        setup,
        initial=(
            InitialCondition(
                ScoreCount(),
                first_server=first_server,
                team_a_end=opening_end,
            ),
        ),
    )
    states = initial_states(reference_setup)
    records = []
    for clip in video.clips:
        score, after = clip.confirmed, clip.score_after
        if score is None or score.before is None or after is None:
            raise ValueError(f"{clip.v4.clip_id}: missing confirmed score")
        before = score.before
        winner = require_side(score.winner, "confirmed winner")
        server = require_side(score.server, "confirmed server")
        if flip:
            winner, server = other_side(winner), other_side(server)
            before, after = (_swap_score_teams(count) for count in (before, after))
        if any(state.count != before for state in states):
            raise ValueError(f"{clip.v4.clip_id}: reference scores disagree with C12")
        contexts = [point_context(reference_setup, state) for state in states]
        if any(context.server.team != server for context in contexts):
            raise ValueError(f"{clip.v4.clip_id}: recorded server disagrees with C12")
        courts = {context.service_court for context in contexts}
        reference = ground_truth.points[clip.v4.clip_id]
        evidence = classify_serve_attempts(
            reference,
            scored_clip_timeline(clip),
            serves.get(clip.v4.clip_id, {}),
        )
        events = {event.source_event_id: event for event in clip.v4.events}
        attempts = []
        for attempt, basis in zip(reference.serve_attempts, evidence, strict=True):
            event = (
                None
                if attempt.source_event_id is None
                else events[attempt.source_event_id]
            )
            attempts.append(
                ReferenceAttempt(
                    event.frame if event is not None else None,
                    attempt.serve_number,
                    attempt.replay_index,
                    None if attempt.result == "unknown" else attempt.result,
                    attempt.fault_cause,
                    court_side(event.court_side or 0) if event is not None else None,
                    basis.basis.value,
                )
            )
        records.append(
            ReferencePoint(
                clip.v4.clip_id,
                clip.v4.split,
                attempts[0].frame if attempts else None,
                reference.terminal_frame,
                attempts[0].end if attempts else None,
                next(iter(courts)) if len(courts) == 1 else None,
                reference.winner_side,
                None
                if reference.terminal_cause == "unknown"
                else reference.terminal_cause,
                before,
                after,
                server,
                winner,
                game_ended(before, after),
                tuple(attempts),
                reference.provenance,
                reference.confidence,
                states,
                opening_end,
            )
        )
        states = tuple(
            dict.fromkeys(
                following
                for state in states
                for following in transition(
                    reference_setup, state, PointWon(winner)
                ).states
            )
        )
        if any(state.count != after for state in states):
            raise ValueError(f"{clip.v4.clip_id}: after score disagrees with C12")
    return tuple(records)


def _swap_score_teams(count: ScoreCount) -> ScoreCount:
    return ScoreCount(
        (count.games[1], count.games[0]),
        (count.points[1], count.points[0]),
        None if count.sets is None else (count.sets[1], count.sets[0]),
    )


def read_meiji_references(
    root: Path,
    loaded: MeijiObservations,
    *,
    resolver: PathResolver,
    terminal_reference: tuple[Path, str] | None = None,
    first_server_is_a: bool = False,
) -> References:
    v4 = read_v4(root / "benchmarks" / "multiview-v4", verify_scene_exports=False)
    _check_reference_timeline(v4, loaded.release)
    video = read_scores(
        v4, MatchLayout.under(resolver.roots.data_root, MATCH_ID).root, resolver,
        annotation_sha256=MATCH_ANNOTATION_SHA256,
    )
    gt_root = root / "point_outcome_gt"
    original_path = gt_root / "terminal_cause_gt.v1.json"
    path, expected_sha256 = terminal_reference or (original_path, TERMINAL_GT_SHA256)
    cause_reference = load_ground_truth(
        path, video, expected_sha256=expected_sha256, accepted_versions=(GT_VERSION, 2)
    )
    gt = (
        cause_reference if cause_reference.sha256 == TERMINAL_GT_SHA256
        else load_ground_truth(original_path, video)
    )
    serves, serve_pin = read_serve_observations(
        gt_root / "observations_v1" / "serves.tsv",
        None,
        gt_sha256=gt.sha256,
        video_id=v4.video_id,
    )
    assert serves is not None and serve_pin is not None
    reviewed = cause_reference.version == 2
    if reviewed:
        # Only reviewed changes replace the C1 visual observations of service.
        serves.update({
            clip_id: {
                attempt.source_event_id: (attempt.result, attempt.fault_cause)
                for attempt in label.serve_attempts
                if attempt.source_event_id is not None
            }
            for clip_id, label in cause_reference.points.items()
            if label.serve_attempts != gt.points[clip_id].serve_attempts
        })
    points = _reference_points(
        video, cause_reference if reviewed else gt, serves, loaded.match.setup,
        first_server_is_a=first_server_is_a,
    )
    if cause_reference is not gt and not reviewed:
        updated = []
        for point in points:
            label = cause_reference.points[point.clip_id]
            updated.append(replace(
                point,
                terminal_cause=None if label.terminal_cause == "unknown" else label.terminal_cause,
                provenance=label.provenance,
                confidence=label.confidence,
            ))
        points = tuple(updated)
    attempts = [attempt for point in points for attempt in point.attempts]
    return References(
        points,
        {
            "v4_manifest_sha256": MEIJI_V4_MANIFEST_SHA256,
            "projects_sha256": video.projects_sha256,
            "terminal_gt_sha256": cause_reference.sha256,
            "serve_observations_sha256": serve_pin,
            "ledger_points": len(points),
            "ledger_score_links": video.chain_links,
            "complete_match": video.match_complete,
            "ledger_server_source": dict(
                Counter(
                    clip.confirmed.server_source
                    for clip in video.clips
                    if clip.confirmed is not None
                )
            ),
            "game_boundaries": sum(point.game_ended is True for point in points),
            "terminal_provenance": dict(Counter(point.provenance for point in points)),
            "terminal_confidence": dict(Counter(point.confidence for point in points)),
            "point_start_frames": sum(
                point.start_frame is not None for point in points
            ),
            "point_terminal_frames": sum(
                point.terminal_frame is not None for point in points
            ),
            "known_terminal_causes": sum(
                point.terminal_cause is not None for point in points
            ),
            **({
                "terminal_cause_exclusions": {
                    clip_id: cause_reference.review_conflicts.get(clip_id, label.undetermined_reason)
                    for clip_id, label in cause_reference.points.items()
                    if label.terminal_cause == "unknown"
                }
            } if terminal_reference is not None else {}),
            "serve_attempts": len(attempts),
            "known_serve_numbers": sum(
                attempt.number is not None for attempt in attempts
            ),
            "known_serve_results": sum(
                attempt.result is not None for attempt in attempts
            ),
            "serve_result_basis": dict(Counter(attempt.basis for attempt in attempts)),
        },
    )
