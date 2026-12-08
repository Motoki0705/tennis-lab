"""Read match observations and keep evaluation references out of inference."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from src.tennis_scene.analytics.identity.pairs import ASSIGNMENT_VERSION
from src.tennis_scene.analytics.ingest.annotation import AnnotatedMatch
from src.tennis_scene.analytics.ingest.score_adapter import (
    ScoredVideo,
    read_evaluation_scores,
)
from src.tennis_scene.analytics.outcome_gt.serve_evidence import (
    ServeObservations,
    classify_serve_attempts,
)
from src.tennis_scene.analytics.player_observations.inputs import (
    FrozenInputs,
    IdentityCondition,
    IdentityInput,
)
from src.tennis_scene.analytics.point_outcome.auto_point import BoundaryKind
from src.tennis_scene.analytics.point_outcome.flight_bounds import (
    ball_out_of_player_reach,
)
from src.tennis_scene.analytics.point_outcome.ground_truth import (
    GroundTruth,
    load_match_ground_truth,
    scored_clip_timeline,
)
from src.tennis_scene.analytics.point_outcome.inputs import (
    read_observations,
    reconstruction_row,
)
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
from src.tennis_scene.analytics.profiles import resolve_profile
from src.tennis_scene.human_annotation.project import score_rules_from_dict
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.schema import SceneResult
from src.utils.configuration import PathResolver
from src.utils.tennis_match import (
    InitialCondition,
    MatchSetup,
    PointWon,
    initial_states,
    point_context,
    transition,
)
from src.utils.tennis_scoring import ScoreCount, game_ended, other_side, require_side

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
class MatchObservations:
    match: MatchInput
    release: AnnotatedMatch
    pins: dict[str, str]


def read_match_observations(
    directory: Path,
    *,
    boundaries: BoundaryKind,
    opening: Opening,
    identity: IdentityCondition | None = "match_default",
    manifest_sha256: str | None = None,
) -> MatchObservations:
    inputs = FrozenInputs.read(directory, manifest_sha256)
    links = None if identity is None else inputs.identity(identity)
    return observe_match(inputs, links, boundaries=boundaries, opening=opening)


def observe_match(
    inputs: FrozenInputs,
    identity: IdentityInput | None,
    *,
    boundaries: BoundaryKind,
    opening: Opening,
) -> MatchObservations:
    inventory = inputs.inventory
    release = inputs.release
    sidecars = None if identity is None else identity.sidecars
    rules = score_rules_from_dict(inventory.read_json(inventory.layout.match_json)["rules"])
    profile = resolve_profile(dataset_id=release.dataset_id, sport_type=rules.sport)
    count = ScoreCount(sets=(0, 0) if rules.sets_to_win is not None else None)
    setups = {
        "unknown": InitialCondition(count),
        "c2": InitialCondition(count, first_server="A", team_a_end=1),
    }
    ordered = sorted(
        release.clips,
        key=lambda clip: (clip.global_start_sec, clip.global_end_sec, clip.clip_id),
    )
    clips = []
    player_counts = set()
    for clip in ordered:
        session = read_observations(
            inputs.root,
            reconstruction_row(clip),
            with_players=False,
            extra_columns=_ROSTER_SCENE_COLUMNS if sidecars is not None else ("player_position", "player_valid"),
        )
        player_count = session.arrays["player_position"].shape[0]
        player_counts.add(player_count)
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
                metadata={"players_per_side": player_count // 2},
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
                    if not event.adopted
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
                    if not event.adopted and event.kind in ("shot", "unknown")
                ),
                ball_out_of_reach=ball_out_of_player_reach(
                    track, session.arrays["player_position"], session.arrays["player_valid"], player_count
                ),
            )
        )
    if player_counts == {4}:
        setup = MatchSetup(rules, "doubles", (setups[opening],))
    elif player_counts == {2}:
        setup = MatchSetup(rules, "singles", (setups[opening],))
    else:
        raise ValueError("Match observations require a consistent player count")
    pins = {
        "reconstruction_manifest_sha256": inventory.manifest_sha256,
        "reconstruction_checksums_sha256": inventory.checksums_sha256,
    }
    if sidecars is not None:
        pins.update(
            player_identity_links_sha256=sidecars.links_sha256,
            player_identity_registry_sha256=sidecars.links["identity_registry_sha256"],
            court_pair_assignment_version=ASSIGNMENT_VERSION,
        )
    return MatchObservations(
        MatchInput(setup, profile, tuple(clips), boundaries), release, pins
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
            "Require a complete confirmed match ledger with matching rules"
        )
    first = video.clips[0]
    attempts_at_open = ground_truth.points[first.annotated_clip.clip_id].serve_attempts
    first_id = attempts_at_open[0].source_event_id if attempts_at_open else None
    first_end = next(
        (
            court_side(event.court_side or 0)
            for event in first.annotated_clip.events
            if event.source_event_id == first_id
        ),
        None,
    )
    if first_end is None:
        raise ValueError("The reference lacks an opening serving end")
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
            raise ValueError(f"{clip.annotated_clip.clip_id}: missing confirmed score")
        before = score.before
        winner = require_side(score.winner, "confirmed winner")
        server = require_side(score.server, "confirmed server")
        if flip:
            winner, server = other_side(winner), other_side(server)
            before, after = (_swap_score_teams(count) for count in (before, after))
        if any(state.count != before for state in states):
            raise ValueError(f"{clip.annotated_clip.clip_id}: reference scores disagree with C12")
        contexts = [point_context(reference_setup, state) for state in states]
        if any(context.server.team != server for context in contexts):
            raise ValueError(f"{clip.annotated_clip.clip_id}: recorded server disagrees with C12")
        courts = {context.service_court for context in contexts}
        reference = ground_truth.points[clip.annotated_clip.clip_id]
        evidence = classify_serve_attempts(
            reference,
            scored_clip_timeline(clip),
            serves.get(clip.annotated_clip.clip_id, {}),
        )
        events = {event.source_event_id: event for event in clip.annotated_clip.events}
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
                clip.annotated_clip.clip_id,
                clip.annotated_clip.split,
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
            raise ValueError(f"{clip.annotated_clip.clip_id}: after score disagrees with C12")
    return tuple(records)


def _swap_score_teams(count: ScoreCount) -> ScoreCount:
    return ScoreCount(
        (count.games[1], count.games[0]),
        (count.points[1], count.points[0]),
        None if count.sets is None else (count.sets[1], count.sets[0]),
    )


def read_match_references(
    directory: Path,
    loaded: MatchObservations,
    *,
    resolver: PathResolver,
    terminal_reference_sha256: str | None = None,
    through_review: int | None = None,
    first_server_is_a: bool = False,
) -> References:
    layout = MatchLayout(directory)
    video, split_pin = read_evaluation_scores(loaded.release, layout, resolver)
    timelines = tuple(scored_clip_timeline(clip) for clip in video.clips)
    native = load_match_ground_truth(
        layout, timelines, release_dataset_id=loaded.release.dataset_id, through_review=through_review,
    )
    cause_reference = native.reference
    if terminal_reference_sha256 is not None and cause_reference.sha256 != terminal_reference_sha256:
        raise ValueError("Composed point outcome SHA-256 differs from the requested reference")
    points = _reference_points(
        video, cause_reference, native.serve_observations, loaded.match.setup,
        first_server_is_a=first_server_is_a,
    )
    attempts = [attempt for point in points for attempt in point.attempts]
    return References(
        points,
        {
            "reconstruction_manifest_sha256": loaded.release.manifest_sha256,
            "evaluation_splits_sha256": split_pin,
            "projects_sha256": video.projects_sha256,
            "terminal_gt_sha256": cause_reference.sha256,
            "serve_observations_sha256": native.serve_observations_sha256,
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
            "terminal_cause_review_conflicts": sorted(cause_reference.review_conflicts),
            **({
                "terminal_cause_exclusions": {
                    clip_id: cause_reference.review_conflicts.get(clip_id, label.undetermined_reason)
                    for clip_id, label in cause_reference.points.items()
                    if label.terminal_cause == "unknown"
                }
            } if through_review is None else {}),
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
