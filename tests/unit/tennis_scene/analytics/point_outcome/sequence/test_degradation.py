from __future__ import annotations

import io
import json
import subprocess
import sys
from dataclasses import replace
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from math import ceil
from mmap import PAGESIZE, mmap
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from src.tennis_scene.analytics.geometry import GeometryEvent
from src.tennis_scene.analytics.point_outcome.sequence.baseline import infer_baseline
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import (
    ReferenceAttempt,
    ReferencePoint,
    References,
)
from src.tennis_scene.analytics.point_outcome.sequence.joint import build_graph
from src.tennis_scene.analytics.point_outcome.sequence.joint_evaluation import (
    evaluate_joint,
)
from src.tennis_scene.analytics.point_outcome.sequence.lattice import reachability
from src.tennis_scene.analytics.point_outcome.sequence.meiji import MeijiObservations
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    ClipObservation,
    OutcomeObservationEdit,
)
from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
    Candidate,
    PlayerAttempt,
    PlayerEvidence,
)
from src.tennis_scene.analytics.point_outcome.sequence.projection import (
    project_sequence,
)
from src.utils.paths import PROJECT_ROOT
from src.utils.tennis_scoring import ScoreCount
from tests.unit.tennis_scene.analytics.point_outcome.sequence.test_baseline import (
    BOUNCE,
    OPENING,
    _clip,
    _match,
)

RUN = PROJECT_ROOT / "knowledge/runs/run-i3391-match-sequence-robustness"
_OBSERVED_RETURN = GeometryEvent(
    "return", 32, "shot", "groundstroke_forehand", court_side=-1, status="certain"
)


def _load_runner(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    name = "match_sequence_robustness_run"
    monkeypatch.syspath_prepend(str(RUN))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    spec = spec_from_file_location(name, RUN / "run.py")
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    return _load_runner(monkeypatch)


def _served_clip(index: int) -> ClipObservation:
    second = replace(BOUNCE, source_event_id="second", frame=44)
    clip: ClipObservation = _clip(
        index,
        (OPENING, BOUNCE, second),
        {20: (-2, 11, 2), 32: (2, -4, 0.04), 44: (2, -7, 0.04)},
    )
    return clip


def _plan() -> dict[str, Any]:
    plan: dict[str, Any] = json.loads((RUN / "conditions.json").read_bytes())
    return plan


def test_contiguous_loss_removes_only_the_selected_observations(
    runner: ModuleType,
) -> None:
    observed = _match(*(_served_clip(i) for i in range(14)))
    evidence = PlayerEvidence(
        {"p1": (-1, 0), "p2": (-1, 1)},
        {
            (clip.clip_id, "serve"): PlayerAttempt({"server_pair": Candidate(-1, 0.7)})
            for clip in observed.clips
        },
        {},
    )
    low, high = (
        runner.degrade(
            runner.Condition("clip_missing_block", level, 43),
            _plan(),
            observed,
            evidence,
        )
        for level in (0, 1)
    )
    positions = [e.clip for e in high.edits]
    assert positions == list(range(positions[0], positions[0] + 10))
    assert [edit.clip for edit in low.edits] == positions[:3]
    for i, (before, after) in enumerate(
        zip(observed.clips, high.match.clips, strict=True)
    ):
        assert before.clip_id == after.clip_id
        assert before.track.valid.all()
        if i in positions:
            assert not after.track.valid.any()
            assert not after.events and not after.rosters
            assert (after.clip_id, "serve") not in high.players.attempts
        else:
            assert after is before
    assert len(evidence.attempts) == 14


def test_merged_and_gap_control_keep_the_same_original_contacts(
    runner: ModuleType,
) -> None:
    observed = _match(_served_clip(0), _served_clip(1))
    evidence = PlayerEvidence(
        {},
        {
            (clip.clip_id, "serve"): PlayerAttempt({}, return_event="second")
            for clip in observed.clips
        },
        {},
    )
    merged, sham = (
        runner.degrade(runner.Condition(axis, 0, 42), _plan(), observed, evidence)
        for axis in ("merged_boundary", "merge_gap_control")
    )
    assert merged.edits == sham.edits and len(merged.edits) == 1
    assert len(merged.match.clips) == 1 and len(sham.match.clips) == 2
    [joined] = merged.match.clips
    first, second = sham.match.clips
    gap = slice(len(observed.clips[0].track.valid), 30 * 20)
    assert not joined.track.valid[gap].any()
    assert (
        joined.track.event_coverage is not None
        and not joined.track.event_coverage[gap].any()
    )
    assert joined.events[: len(first.events)] == first.events
    assert joined.events[-1].frame == second.events[-1].frame + 600
    assert merged.source_windows is not None and sham.source_windows is not None
    assert merged.source_windows[1].start == 600
    assert sham.source_windows[1].start == 0
    assert sorted(merged.players.attempts) == [
        (joined.clip_id, "clip-0:serve"),
        (joined.clip_id, "clip-1:serve"),
    ]
    assert (
        merged.players.attempts[joined.clip_id, "clip-1:serve"].return_event
        == "clip-1:second"
    )


def test_missing_terminal_time_keeps_the_outcome_but_hides_its_clock() -> None:
    clip = _served_clip(0)
    clean = infer_baseline(_match(clip)).clips[0].points[0]
    assert clean.outcome.terminal_frame == 44
    altered = replace(
        clip, outcome_edit=OutcomeObservationEdit("second", "terminal_time_missing")
    )
    result = infer_baseline(_match(altered)).clips[0].points[0]
    assert result.outcome.terminal_frame is result.outcome.terminal_time_s is None
    assert result.outcome.terminal_event_id is None
    assert result.outcome.winner_side == clean.outcome.winner_side
    assert result.outcome.terminal_cause == clean.outcome.terminal_cause
    assert result.winning_pair_end == clean.winning_pair_end


@pytest.mark.parametrize("hide_cause", (False, True), ids=("observed", "missing"))
def test_double_fault_keeps_observed_winner_and_terminal_time(hide_cause: bool) -> None:
    clip: ClipObservation = _clip(
        0,
        (
            OPENING,
            GeometryEvent("net-1", 30, "net", "net_fault", status="certain"),
            replace(OPENING, source_event_id="second", frame=80),
            GeometryEvent("net-2", 90, "net", "net_fault", status="certain"),
        ),
        {20: (-2, 11, 2), 30: (0, 0, 0.5), 80: (-2, 11, 2), 90: (0, 0, 0.5)},
    )
    if hide_cause:
        clip = replace(
            clip, outcome_edit=OutcomeObservationEdit("net-2", "cause_missing")
        )
    observed = _match(clip)
    graph = build_graph(observed, PlayerEvidence({}, {}, {}), terminal_mode="unconstrained", sequence_rules="legacy")
    support = reachability(graph.lattice)
    assert support.rejected == 0
    surviving = [
        graph.choices[arc.choice] for layer in support.connected for arc in layer
    ]
    assert {item.double_fault for item in surviving} == {True}
    assert {
        item.point.outcome.terminal_frame
        for item in surviving
        if item.point is not None
    } == {90}

    references = References(
        (
            ReferencePoint(
                clip.clip_id,
                "train",
                start_frame=20,
                terminal_frame=90,
                winner_side=-1,
                terminal_cause="double_fault",
            ),
        ),
        {},
    )
    evaluated = evaluate_joint(
        graph, support.connected, support.connected, observed, references
    )["groups"]["overall"]["facts"]
    assert evaluated["point_end_within_window"]["correct"] == 1
    assert evaluated["winner_side"]["correct"] == 1
    assert evaluated["terminal_cause"]["decided"] == (0 if hide_cause else 1)


def test_pair_flip_and_id_relink_edit_different_observations(
    runner: ModuleType,
) -> None:
    plan = _plan()
    for axis in ("pair_flipped", "id_relinked"):
        plan["axes"][axis] = {"counts": [1, 1]}
    first, second = _served_clip(0), _served_clip(1)
    observed = _match(first, second)
    roster = second.rosters[0]
    span = (second.clip_id, roster.start, roster.end)
    key = second.clip_id, "serve"
    evidence = PlayerEvidence(
        {"p1": (-1, 0), "p2": (-1, 1), "p3": (1, 0), "p4": (1, 1)},
        {
            key: PlayerAttempt(
                {
                    "server_player": Candidate("p1", 0.7),
                    "server_pair": Candidate(-1, 0.8),
                    "serve_end": Candidate(1, 0.9),
                    "pair_end_-1": Candidate(-1, 0.6, span),
                    "pair_end_1": Candidate(1, 0.7, span),
                }
            )
        },
        {},
    )
    pair, identity = (
        runner.degrade(runner.Condition(axis, 0, 42), plan, observed, evidence)
        for axis in ("pair_flipped", "id_relinked")
    )
    assert pair.match.clips[1].rosters[0].members == roster.members[::-1]
    pair_fields = pair.players.attempts[key].fields
    assert (pair_fields["server_player"].value, pair_fields["serve_end"].value) == (
        "p1",
        1,
    )
    assert pair_fields["server_pair"].value == 1
    assert pair_fields["pair_end_1"] == Candidate(-1, 0.6, span)
    assert pair_fields["pair_end_-1"] == Candidate(1, 0.7, span)
    assert identity.match is not None and identity.match.clips[1] is second
    id_fields = identity.players.attempts[key].fields
    assert id_fields["server_player"].value == "p2"
    assert {k: v for k, v in id_fields.items() if k != "server_player"} == {
        k: v for k, v in evidence.attempts[key].fields.items() if k != "server_player"
    }


def test_deleted_service_cannot_be_recreated_as_an_observed_contact(
    runner: ModuleType,
) -> None:
    plan = _plan()
    plan["axes"]["serve_missing"] = {"counts": [1, 1]}
    clip = _served_clip(0)
    observed = _match(clip)
    evidence = PlayerEvidence(
        {"p1": (-1, 0)},
        {(clip.clip_id, "serve"): PlayerAttempt({"server_pair": Candidate(-1, 0.8)})},
        {},
    )
    inputs = runner.degrade(
        runner.Condition("serve_missing", 0, 42), plan, observed, evidence
    )
    baseline = infer_baseline(inputs.match)
    graph = build_graph(inputs.match, inputs.players, terminal_mode="unconstrained", sequence_rules="legacy")
    assert not inputs.players.attempts and not inputs.players.slots
    assert all(not point.serves for point in baseline.clips[0].points)
    assert all(not option.point or not option.point.serves for option in graph.choices)
    assert any(option.latent for option in graph.choices)


@pytest.mark.parametrize(
    ("first_contact", "height", "hold_reason"),
    [
        (BOUNCE, 0.04, "point_start_unresolved"),
        (_OBSERVED_RETURN, 1.0, "serve_not_observed"),
        (replace(_OBSERVED_RETURN, court_side=0), 1.0, "contact_side_unknown"),
    ],
)
def test_missing_first_serve_holds_the_point_start_with_a_later_serve(
    first_contact: GeometryEvent, height: float, hold_reason: str
) -> None:
    later = replace(OPENING, source_event_id="later", frame=40)
    clip = _clip(0, (first_contact, later), {32: (2, -9, height), 40: (-2, 11, 2)})
    match = _match(clip)
    evidence = PlayerEvidence({}, {}, {})
    graph = build_graph(match, evidence, terminal_mode="unconstrained", sequence_rules="legacy")
    support = reachability(graph.lattice).connected
    rules = reachability(graph.lattice, rules_only=True).connected
    reference = ReferencePoint(clip.clip_id, "train", start_frame=20)

    scored = evaluate_joint(graph, support, rules, match, References((reference,), {}))
    [row] = scored["rows"]
    assert hold_reason in row["holds"]
    assert "point_start_within_window" not in row["wrong"]
    assert row["predicted_points"] == 0

    projected = project_sequence(match, evidence, terminal_mode="unconstrained", sequence_rules="legacy")
    [point] = [
        row for row in projected.points if row["anchor_source_event_id"] == "later"
    ]
    assert point["anchor_frame"] == 40
    assert point["facts"]["point_start"]["confirmed"] is None
    assert point["facts"]["point_start"]["candidates"] == []
    assert point["attempts"]["later"]["frame"] == 40
    assert point["facts"]["score_after"]["candidates"]


def test_observed_serve_keeps_its_start_when_the_side_is_unknown() -> None:
    serve = replace(OPENING, court_side=0)
    clip = _clip(0, (serve,), {20: (2, 11, 2)})
    projected = project_sequence(
        _match(clip), PlayerEvidence({}, {}, {}), terminal_mode="unconstrained", sequence_rules="legacy"
    )

    [point] = projected.points
    assert point["facts"]["point_start"]["confirmed"] == 20
    assert any(
        row["status"] == "supported"
        and row["evidence"]["local_outcome"]["hold_reason"] == "contact_side_unknown"
        for row in projected.options
    )


@pytest.mark.skipif(sys.platform != "linux", reason="Condition RSS uses Linux procfs")
def test_eligibility_draw_and_both_methods_finish_before_reference_read(
    tmp_path: Path,
) -> None:
    module_path = Path(__file__).resolve().relative_to(PROJECT_ROOT).with_suffix("")
    # Reset the peak in a child process so the pytest worker's peak is preserved.
    result = subprocess.run(
        [sys.executable, "-B", "-m", ".".join(module_path.parts), str(tmp_path)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _rss_kib(field: str) -> int:
    for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
        if line.startswith(f"{field}:"):
            return int(line.split()[1])
    raise RuntimeError(f"Missing {field} in /proc/self/status")


def _raise_rss_peak(mib: int) -> int:
    with mmap(-1, mib * 1024**2) as pages:
        for offset in range(0, len(pages), PAGESIZE):
            pages[offset] = 1
    return _rss_kib("VmHWM")


def _check_reference_read_order(
    runner: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _plan()
    plan["input_sha256"] = {"c16": "fixture"}
    plan["axes"]["winner_flipped"] = {"counts": [1, 1]}
    clips = tuple(_served_clip(i) for i in range(3))
    splits = ("train", "val", "test")
    release = SimpleNamespace(
        dataset_id="fixture",
        video_id="match",
        manifest_sha256="fixture",
        sha256sums_sha256="fixture",
        clips=tuple(
            SimpleNamespace(clip_id=clip.clip_id, split=split)
            for clip, split in zip(clips, splits, strict=True)
        ),
    )
    observed = MeijiObservations(_match(*clips), release, {})
    monkeypatch.setattr(runner, "read_meiji_observations", lambda *_, **__: observed)
    monkeypatch.setattr(
        runner, "load_player_evidence", lambda *_, **__: PlayerEvidence({}, {}, {})
    )
    read = io.open
    files = tuple(
        tmp_path / f for f in ("projects.json", "terminal_gt.json", "serves.tsv")
    )
    calls: list[str] = []
    seen = []

    def track(name: str) -> Any:
        original = getattr(runner, name)

        def call(*args: Any, **kwargs: Any) -> Any:
            result = original(*args, **kwargs)
            calls.append(name)
            if name == "predict":
                seen.append(
                    (result.digest, result.baseline.clips[0].points, result.support)
                )
            return result

        return call

    monkeypatch.setattr(runner, "build_graph", partial(build_graph, terminal_mode="unconstrained"))
    for name in ("degrade", "infer_baseline", "build_graph", "predict"):
        monkeypatch.setattr(runner, name, track(name))

    def guard(file: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(file, (str, Path)) and Path(file) in files:
            assert calls == ["degrade", "infer_baseline", "build_graph", "predict"]
        return read(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", guard)

    def references(*_: Any, **__: Any) -> References:
        score, cause, serve = (json.loads(path.read_bytes()) for path in files)
        return References(
            tuple(
                ReferencePoint(
                    clip.clip_id,
                    split,
                    20,
                    winner_side=score[i],
                    after=ScoreCount(points=(1, 0) if score[i] == 1 else (0, 1)),
                    terminal_cause=cause[i],
                    attempts=(
                        ReferenceAttempt(20, 1, 0, serve[i], None, 1, "fixture"),
                    ),
                )
                for i, (clip, split) in enumerate(zip(clips, splits, strict=True))
            ),
            {"test_audit": score[-1]},
        )

    monkeypatch.setattr(runner, "read_meiji_references", references)

    def run(test_winner: int, limits: dict[str, int]) -> dict[str, Any]:
        calls.clear()
        for path, content in zip(
            files,
            (
                [1, 1, test_winner],
                ["unreturned"] * 3,
                ["in", "in", "in" if test_winner == 1 else "fault"],
            ),
            strict=True,
        ):
            with read(path, "wb") as stream:
                stream.write(json.dumps(content).encode())
        condition = runner.Condition("winner_flipped", 0, 42)
        Path("/proc/self/clear_refs").write_text("5\n", encoding="ascii")
        budget = runner.ConditionBudget(limits)
        read_receipt = budget.receipt

        def condition_receipt() -> dict[str, Any]:
            measured: dict[str, Any] = read_receipt()
            # An exec can preserve ru_maxrss. VmHWM reflects the reset.
            measured["peak_rss_kib"] = _rss_kib("VmHWM")
            return measured

        monkeypatch.setattr(budget, "receipt", condition_receipt)
        output = runner.run_condition(
            plan,
            condition,
            budget,
            tmp_path,
            tmp_path,
            "development",
        )
        assert len(output["edits"]) == 1
        assert len(output["connected_dp"]["rows"]) == 2
        assert "whole_score_path_included" not in output["connected_dp"]
        assert "reference_audit" not in output["baseline"]
        return {
            **{
                k: v
                for k, v in output.items()
                if k not in {"execution", "baseline", "connected_dp"}
            },
            **runner.control_hashes(output),
        }

    ordinary = run(1, plan["limits"])
    assert run(-1, plan["limits"]) == ordinary
    assert seen[0] == seen[1]

    # Leave about 8 MiB above the live RSS, then create a larger historical peak.
    rss_mib = ceil((_rss_kib("VmRSS") / 1024 + 8) / 0.95)
    limits = {**plan["limits"], "condition_rss_mib": rss_mib}
    cutoff_kib = 0.95 * rss_mib * 1024

    def record_prior_peak() -> int:
        prior_peak_kib = _raise_rss_peak(32)
        assert _rss_kib("VmRSS") < cutoff_kib < prior_peak_kib
        return prior_peak_kib

    record_prior_peak()
    assert run(1, limits) == ordinary
    assert seen[2] == seen[0]

    prior_peak_kib = record_prior_peak()
    tracked_build_graph = runner.build_graph

    def build_graph_after_allocation(*args: Any, **kwargs: Any) -> Any:
        assert cutoff_kib < _raise_rss_peak(16) < prior_peak_kib
        return tracked_build_graph(*args, **kwargs)

    monkeypatch.setattr(runner, "build_graph", build_graph_after_allocation)
    with pytest.raises(
        RuntimeError,
        match=r"^Condition approached the preregistered limit: \{'phase': 'inference', ",
    ):
        run(1, limits)
    assert calls == ["degrade", "infer_baseline"]


def test_control_comparison_ignores_only_timing(runner: ModuleType) -> None:
    old: dict[str, Any] = {
        "baseline": {
            "groups": {"val": {"local_seconds": 1, "winner": 3}},
            "rows": [],
            "timing": {"score_seconds": 0.1},
        },
        "connected_dp": {"rows": [{"score_after_candidates": 2}]},
    }
    parity = {"methods": {"development": runner.control_hashes(old)}}
    old["baseline"]["groups"]["val"]["local_seconds"] = 5
    assert (
        runner.verify_control(old, "development", parity)
        == parity["methods"]["development"]
    )
    old["connected_dp"]["rows"][0]["score_after_candidates"] = 3
    with pytest.raises(ValueError, match="Unperturbed outputs differ"):
        runner.verify_control(old, "development", parity)


if __name__ == "__main__":
    with pytest.MonkeyPatch.context() as child_patches:
        _check_reference_read_order(
            _load_runner(child_patches), Path(sys.argv[1]), child_patches
        )
