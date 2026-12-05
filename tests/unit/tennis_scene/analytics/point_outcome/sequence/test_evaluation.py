from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.tennis_scene.analytics.geometry import BallTrajectory
from src.tennis_scene.analytics.point_outcome.rules import PointOutcome, ServeAttempt
from src.tennis_scene.analytics.point_outcome.score_candidates import CandidateStep
from src.tennis_scene.analytics.point_outcome.sequence.confirmation_metrics import (
    score_match,
)
from src.tennis_scene.analytics.point_outcome.sequence.confirmation_radius import (
    confirmation_radii,
    rejection_distances,
)
from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
    ClipPrediction,
    LocalPoint,
    MatchInput,
    MatchPrediction,
    ObservedServe,
    SequenceEdge,
    SequenceState,
)
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import (
    Fact,
    ReferenceAttempt,
    ReferencePoint,
    References,
    SourceWindow,
    evaluate_prediction,
    evaluate_sequence,
    fact_metrics,
)
from src.tennis_scene.analytics.point_outcome.sequence.hypotheses import PointOption
from src.tennis_scene.analytics.point_outcome.sequence.joint import JointGraph
from src.tennis_scene.analytics.point_outcome.sequence.joint_evaluation import (
    evaluate_joint,
    score_candidates,
)
from src.tennis_scene.analytics.point_outcome.sequence.lattice import (
    Arc,
    EvidenceCost,
    Lattice,
    reachability,
)
from src.tennis_scene.analytics.point_outcome.sequence.observation_conflicts import (
    observation_conflicts,
)
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    ClipObservation,
)
from src.tennis_scene.analytics.profiles import SOFT_TENNIS_STANDARD
from src.utils.tennis_match import (
    InitialCondition,
    MatchSetup,
    PointWon,
    initial_states,
    point_context,
    transition,
)
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import ScoreCount, Side

ZERO_SCORE = ScoreCount()


def _setup(count: ScoreCount = ZERO_SCORE) -> MatchSetup:
    return MatchSetup(
        ScoringRules.soft_tennis(9), "doubles", (InitialCondition(count, "A", 1),)
    )


def _observed(setup: MatchSetup, *ids: str) -> MatchInput:
    track = BallTrajectory(np.zeros((90, 3)), np.ones(90, dtype=np.bool_), 30)
    clips = tuple(
        ClipObservation(key, i * 4, i * 4 + 3, track, ()) for i, key in enumerate(ids)
    )
    return MatchInput(setup, SOFT_TENNIS_STANDARD, clips, "observed")


def _point(*, frame: int = 20, winner: int = 1) -> LocalPoint:
    outcome = PointOutcome(
        winner_side=1 if winner == 1 else -1,
        terminal_frame=48,
        terminal_cause="unreturned",
    )
    serve = ObservedServe(
        frame, 1, "right", ServeAttempt(1, 0, "in", None, "serve", "bounce"), 1
    )
    return LocalPoint(frame, 60, outcome, (serve,), 1)


def _edge(setup: MatchSetup, before: SequenceState, winner: Side) -> SequenceEdge:
    result = transition(setup, before.match, PointWon(winner))
    after = SequenceState(result.states[0], before.opening_a_end)
    return SequenceEdge(
        before,
        after,
        point_context(setup, before.match).server.team,
        winner,
        result.game_ended,
    )


def test_metrics_separate_unique_accuracy_coverage_and_inclusion() -> None:
    facts = [
        Fact("A", frozenset(("A",))),
        Fact("A", frozenset(("B",))),
        Fact("B", frozenset(("A", "B"))),
        Fact("A", frozenset()),
        Fact(None, frozenset(("A",))),
    ]
    result = fact_metrics(facts)
    assert (
        result["accuracy"]
        == result["coverage"]
        == result["false_confirmation_rate"]
        == 0.5
    )
    assert result["wrong_fraction"] == result["single_correct_rate"] == 0.25
    assert result["candidate_inclusion_rate"] == 0.5
    assert result["output_coverage"] == 0.6
    assert result["without_reference"] == 1
    assert fact_metrics([])["accuracy"] is None


def test_radius_defers_fragile_point_and_attempt_facts_and_keeps_score_path() -> None:
    setup = _setup()
    observed = _observed(setup, "a")
    state = initial_states(setup)[0]
    a_wins = _edge(setup, SequenceState(state, 1), "A")
    b_wins = _edge(setup, a_wins.before, "B")
    point = _point()
    near = _point(winner=-1)
    serve = near.serves[0]
    near = replace(
        near,
        outcome=replace(near.outcome, terminal_cause="unknown"),
        serves=(replace(serve, attempt=replace(serve.attempt, serve_number=2)),),
    )
    far = replace(near, outcome=replace(near.outcome, terminal_cause="net_error"))
    lattice = Lattice(
        (0,),
        ((
            Arc(0, 1, 1, 0, EvidenceCost(rejected=2)),
            Arc(0, 2, 1, 1, EvidenceCost(rejected=3)),
            Arc(0, 2, 1, 2, EvidenceCost(rejected=4)),
        ), ()),
    )
    graph = JointGraph(
        lattice,
        (a_wins.before, a_wins.after, b_wins.after),
        (point_context(setup, state), None, None),
        tuple(PointOption(1, row, start_frame=0, stop_frame=90) for row in (point, near, far)),
        ((0, 1),),
        0,
        0,
        window_choices=((0, 3),),
    )
    layers = reachability(lattice).connected
    guarded = replace(
        graph,
        confirmation_radii=confirmation_radii(graph, layers, rejection_distances(lattice)),
    )
    references = References(
        (ReferencePoint(
            "a", "train", start_frame=20, terminal_frame=48,
            winner="A", server="A", before=state.count, after=a_wins.after.match.count,
            game_ended=False, terminal_cause="unreturned",
            attempts=(ReferenceAttempt(20, 1, 0, "in", None, 1, "visual"),),
        ),),
        {},
    )
    raw = score_match(graph, layers, observed, references, splits=frozenset({"train"}))["train"]
    trial = score_match(guarded, layers, observed, references, splits=frozenset({"train"}))["train"]
    assert (raw["M1"]["correct"], raw["M2"]["correct"], raw["M3"]["correct"]) == (1, 1, 1)
    assert (trial["M1"]["correct"], trial["M2"]["correct"], trial["M3"]["correct"]) == (0, 0, 1)
    assert trial["score_after_inclusion"] == raw["score_after_inclusion"] == {"included": 1, "eligible": 1}
    assert trial["score_path_included"] is raw["score_path_included"] is True
    assert raw["serve_attempts"]["number"]["correct"] == 1
    assert trial["serve_attempts"]["number"]["correct"] == 0
    assert trial["serve_attempts"]["result"]["correct"] == 1
    assert score_candidates(guarded, layers, 0, 20)["winner_team"] == {
        "candidates": frozenset({"A"}),
        "confirmed": False,
        "bounds": None,
        "hold": "low_confirmation_radius",
    }
    radii = evaluate_joint(
        guarded, layers, None, observed, references,
        splits=frozenset({"train"}), include_confirmation_radii=True,
    )["rows"][0]["confirmation_radii"]
    assert radii["winner_team"].alternative.extra_rejections == 1
    assert radii["terminal_cause"].alternative.extra_rejections == 2
    assert radii["attempt[0].number"].alternative.extra_rejections == 1
    assert radii["attempt[0].result"].alternative is None


@pytest.mark.parametrize(
    ("outside_a_cost", "expected_hold"),
    [(1, True), (0, False)],
    ids=["other-clip-excludes-the-winner", "other-clip-admits-both-winners"],
)
def test_independent_source_guard_keeps_candidates_and_does_not_veto_an_ambiguous_source(
    outside_a_cost: int, expected_hold: bool
) -> None:
    setup = _setup()
    observed = _observed(setup, "point", "following")
    start = SequenceState(initial_states(setup)[0], 1)
    a_wins, b_wins = _edge(setup, start, "A"), _edge(setup, start, "B")
    lattice = Lattice(
        (0,),
        (
            # The combined costs prefer A even if the exterior view prefers B.
            (Arc(0, 1, 1, 0, EvidenceCost()), Arc(0, 2, 1, 0, EvidenceCost(rejected=2))),
            (Arc(1, 1, 2, 1, EvidenceCost(rejected=outside_a_cost)), Arc(2, 2, 2, 1, EvidenceCost())),
            (),
        ),
    )
    point = _point()
    graph = JointGraph(
        lattice,
        (start, a_wins.after, b_wins.after),
        (point_context(setup, start.match), None, None),
        (
            PointOption(1, point, contacts=(None,), start_frame=0, stop_frame=90),
            PointOption(1, start_frame=0, stop_frame=90),
        ),
        ((0, 1), (1, 2)),
        0,
        0,
        window_choices=((0, 1), (1, 2)),
    )
    layers = reachability(lattice).connected
    guarded = replace(graph, observation_conflicts=observation_conflicts(graph, layers))
    refs = References(
        (
            ReferencePoint(
                "point", "train", start_frame=20, terminal_frame=48,
                before=start.match.count, after=a_wins.after.match.count,
                server="A", winner="A", game_ended=False, terminal_cause="unreturned",
            ),
            ReferencePoint("following", "val"),
        ),
        {},
    )
    raw = score_match(graph, layers, observed, refs, splits=frozenset({"train"}))["train"]
    trial = score_match(guarded, layers, observed, refs, splits=frozenset({"train"}))["train"]
    assert raw["M1"]["correct"] == raw["M2"]["correct"] == 1
    retained = 0 if expected_hold else 1
    assert trial["M1"]["correct"] == trial["M2"]["correct"] == retained
    assert trial["M3"]["correct"] == 1
    assert trial["score_after_inclusion"] == raw["score_after_inclusion"] == {
        "included": 1, "eligible": 1
    }
    assert trial["score_path_included"] is raw["score_path_included"] is True
    verdict = score_candidates(guarded, layers, 0, 20)["winner_team"]
    assert verdict["candidates"] == {"A"}
    assert verdict["hold"] == ("observation_sources_disagree" if expected_hold else None)
    trial_rows = evaluate_joint(
        guarded, layers, None, observed, refs, splits=frozenset({"train"})
    )["rows"]
    conflict = trial_rows[0]["observation_conflicts"]
    if expected_hold:
        assert conflict["winner_team"].conflict.supporters == ("ball_and_contacts",)
        assert conflict["winner_team"].conflict.counterexamples == {"other_clips": "B"}
        assert conflict["winner_team"].correct is True
    else:
        assert conflict == {}


def test_estimator_runs_before_reference_read_and_can_be_swapped() -> None:
    observed = _observed(_setup(), "a")
    point = _point()
    prediction = MatchPrediction((ClipPrediction("a", (point,), (CandidateStep(),)),))
    calls: list[str] = []

    def estimate(admitted: MatchInput) -> MatchPrediction:
        assert admitted is observed
        calls.append("estimate")
        return prediction

    def quote(expected_side: int) -> References:
        calls.append("reference")
        return References(
            (
                ReferencePoint(
                    "a",
                    "train",
                    start_frame=20,
                    winner_side=1 if expected_side == 1 else -1,
                    attempts=(ReferenceAttempt(19, 1, 0, "in", None, 1, "visual"),),
                ),
            ),
            {},
        )

    first = evaluate_sequence(estimate, observed, lambda: quote(1))
    changed = evaluate_sequence(estimate, observed, lambda: quote(-1))
    assert calls == ["estimate", "reference", "estimate", "reference"]
    assert first["rows"][0]["points"] == changed["rows"][0]["points"]
    assert first["groups"]["train"]["facts"]["winner_side"]["correct"] == 1
    assert changed["groups"]["train"]["facts"]["winner_side"]["wrong"] == 1
    assert (
        first["groups"]["train"]["facts"]["point_start_within_window"]["correct"] == 1
    )
    absent = evaluate_sequence(
        lambda _: MatchPrediction(
            (ClipPrediction("a", (), (CandidateStep(hold_reason="point_missing"),)),)
        ),
        observed,
        lambda: quote(1),
    )
    assert absent["groups"]["train"]["facts"]["winner_side"]["coverage"] == 0
    assert absent["groups"]["val"]["clips"] == 0


def test_matching_pointwise_scores_does_not_imply_a_connected_true_path() -> None:
    setup = _setup()
    observed = _observed(setup, "a", "b")
    left, right = initial_states(setup)
    first = _edge(setup, SequenceState(left, 1), "A")
    other = _edge(setup, SequenceState(right, 1), "A")
    second = _edge(setup, other.after, "B")
    point = _point()
    prediction = MatchPrediction(
        (
            ClipPrediction("a", (point,), (CandidateStep((first,)),)),
            ClipPrediction("b", (point,), (CandidateStep((second,)),)),
        )
    )
    references = References(
        (
            ReferencePoint(
                "a",
                "train",
                20,
                before=ScoreCount(),
                after=ScoreCount(points=(1, 0)),
                server="A",
                winner="A",
                game_ended=False,
            ),
            ReferencePoint(
                "b",
                "test",
                20,
                before=ScoreCount(points=(1, 0)),
                after=ScoreCount(points=(1, 1)),
                server="A",
                winner="B",
                game_ended=False,
            ),
        ),
        {},
    )

    report = evaluate_sequence(lambda _: prediction, observed, lambda: references)
    group = report["groups"]["overall"]
    assert group["facts"]["scored_transition"]["candidate_inclusion_rate"] == 1.0
    assert group["true_prefix"] == {"included": 1, "reference": 2, "rate": 0.5}
    assert report["whole_score_path_included"] is False


def test_serve_attempts_match_across_both_segments_of_an_oversplit_point() -> None:
    observed = _observed(_setup(), "a")
    first = _point()
    second = replace(_point(frame=70), start=65, end=90)
    prediction = MatchPrediction(
        (ClipPrediction("a", (first, second), (CandidateStep(), CandidateStep())),)
    )
    reference = ReferencePoint(
        "a",
        "train",
        start_frame=20,
        attempts=(
            ReferenceAttempt(20, 1, 0, "in", None, 1, "visual"),
            ReferenceAttempt(70, 2, 0, "in", None, 1, "visual"),
        ),
    )

    report = evaluate_sequence(
        lambda _: prediction, observed, lambda: References((reference,), {})
    )
    group = report["groups"]["overall"]
    assert group["point_detection"]["precision"] == 0.5
    assert group["serve_detections"]["matched"] == 2
    assert group["serve_detections"]["predicted"] == 2
    assert group["serve_attempts"]["number"]["wrong"] == 1


def test_one_merged_candidate_cannot_score_as_two_source_points() -> None:
    setup = _setup()
    observed = _observed(setup, "combined")
    state = initial_states(setup)[0]
    score = _edge(setup, SequenceState(state, 1), "A")
    first = _point()
    second = _point(frame=62).serves[0]
    point = replace(
        first,
        end=90,
        serves=(
            first.serves[0],
            replace(second, attempt=replace(second.attempt, source_event_id="second")),
        ),
    )
    baseline = MatchPrediction(
        (ClipPrediction("combined", (point,), (CandidateStep((score,)),)),)
    )
    support = ((Arc(0, 1, 1, 0, EvidenceCost()),), ())
    graph = JointGraph(
        Lattice((0,), support),
        (score.before, score.after),
        (point_context(setup, state), point_context(setup, score.after.match)),
        (PointOption(1, point, start_frame=0, stop_frame=90),),
        ((0, 1),),
        0,
        0,
    )
    source = (SourceWindow("a", 0, 0, 35), SourceWindow("b", 0, 60, 90))
    refs = References(
        (
            ReferencePoint(
                "a",
                "train",
                20,
                winner_side=1,
                winner="A",
                server="A",
                before=state.count,
                after=score.after.match.count,
                game_ended=False,
                attempts=(ReferenceAttempt(20, 1, 0, "in", None, 1, "visual"),),
            ),
            ReferencePoint(
                "b",
                "val",
                2,
                winner_side=1,
                winner="A",
                server="A",
                before=state.count,
                after=score.after.match.count,
                game_ended=False,
                attempts=(ReferenceAttempt(2, 1, 0, "in", None, 1, "visual"),),
            ),
        ),
        {},
    )
    for report in (
        evaluate_prediction(observed, baseline, refs, source_windows=source),
        evaluate_joint(graph, support, support, observed, refs, source_windows=source),
    ):
        overall = report["groups"]["overall"]
        assert overall["point_detection"]["matched"] == 1
        assert overall["point_detection"]["predicted"] == 1
        assert overall["serve_detections"]["matched"] == 2
        assert overall["facts"]["score_after"]["included"] == 1
        assert report["groups"]["val"]["facts"]["winner_side"]["decided"] == 0
        assert report["whole_score_path_included"] is False


def test_nearby_serve_does_not_match_a_point_outside_its_segment() -> None:
    observed = _observed(_setup(), "a")
    prediction = MatchPrediction(
        (ClipPrediction("a", (_point(),), (CandidateStep(),)),)
    )
    reference = ReferencePoint(
        "a",
        "train",
        start_frame=19,
        terminal_frame=48,
        winner_side=1,
        attempts=(ReferenceAttempt(19, 1, 0, "in", None, 1, "visual"),),
    )

    report = evaluate_sequence(
        lambda _: prediction, observed, lambda: References((reference,), {})
    )
    group = report["groups"]["overall"]
    assert group["point_detection"]["matched"] == 0
    assert group["facts"]["winner_side"]["coverage"] == 0
    assert group["serve_detections"]["matched"] == 1


def test_extra_segments_hurt_precision_and_restart_is_attributed_to_the_stop_split() -> (
    None
):
    setup = _setup()
    observed = _observed(setup, "a", "b", "c")
    later = _edge(setup, SequenceState(initial_states(setup)[0], 1), "A")
    point = _point()
    prediction = MatchPrediction(
        (
            ClipPrediction("a", (point,), (CandidateStep(hold_reason="tracking_gap"),)),
            ClipPrediction(
                "b", (), (CandidateStep(hold_reason="score_chain_interrupted"),)
            ),
            ClipPrediction(
                "c",
                (point, LocalPoint(65, 90, PointOutcome())),
                (CandidateStep((later,)), CandidateStep((later,))),
            ),
        )
    )
    refs = References(
        (
            ReferencePoint("a", "train", 20),
            ReferencePoint("b", "val", 20),
            ReferencePoint("c", "test", 20),
        ),
        {},
    )

    report = evaluate_sequence(lambda _: prediction, observed, lambda: refs)
    assert report["groups"]["train"]["ledger"]["resume_rate"] == 1.0
    assert report["groups"]["val"]["ledger"]["interrupted"] == 1
    assert report["groups"]["test"]["ledger"]["resume_clips"] == 1
    assert report["groups"]["test"]["point_detection"]["precision"] == 0.5
    assert report["groups"]["overall"]["point_detection"]["recall"] == pytest.approx(
        2 / 3
    )


def test_next_end_service_and_game_constraint_can_prune_an_ambiguous_game_point() -> (
    None
):
    setup = _setup(ScoreCount(points=(3, 0)))
    observed = _observed(setup, "a", "b")
    states = initial_states(setup)
    current = LocalPoint(0, 60, PointOutcome(hold_reason="no_decisive_contact"))
    after = _point()
    assert after.serves
    serve = replace(after.serves[0], opening_pair_end=-1)
    prediction = MatchPrediction(
        (
            ClipPrediction(
                "a", (current,), (CandidateStep(hold_reason="tracking_gap"),)
            ),
            ClipPrediction(
                "b",
                (replace(after, serves=(serve,)),),
                (CandidateStep(hold_reason="score_chain_interrupted"),),
            ),
        )
    )
    refs = References(
        (
            ReferencePoint(
                "a",
                "train",
                20,
                winner="A",
                game_ended=True,
                diagnostic_states=states,
                reference_opening_a_end=1,
            ),
            ReferencePoint("b", "test", 20),
        ),
        {},
    )

    report = evaluate_sequence(lambda _: prediction, observed, lambda: refs)
    [diagnostic] = report["diagnostics"]["rows"]
    assert diagnostic["signals"] == {
        "next_serving_team": "resolves_truth",
        "next_court_end": "resolves_truth",
        "next_game_boundary_reference": "resolves_truth",
    }
    assert report["groups"]["overall"]["ledger"]["advanced"] == 0
