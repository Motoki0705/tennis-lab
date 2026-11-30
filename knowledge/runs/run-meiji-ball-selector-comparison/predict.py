"""Replay the fixed selectors and the shared four-view/LOCO triangulator."""

from __future__ import annotations

import resource
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from fixed_inputs import FixedInputs, ReplayView, Trace

from src.tennis_scene.ball_events.rules import (
    EVENT_KINDS,
    RuleThresholds,
    analyze_ball_events,
)
from src.tennis_scene.evaluation.ball3d.loco import (
    LocoMethodInput,
    ModelBallView,
    SelectedBall2D,
    raw_argmax,
    run_loco,
    save_loco_run,
)
from src.tennis_scene.evaluation.ball3d.storage import save_typed
from src.tennis_scene.ground_truth import ReferenceIdentity
from src.tennis_scene.pipeline.components.ball.selection.contracts import (
    SelectionReason,
    missing_reasons,
)
from src.tennis_scene.pipeline.components.ball.selection.tracklet_dp import (
    TrackletDPConfig,
    select_tracklet_dp,
)
from src.tennis_scene.pipeline.components.ball.selection.wasb import (
    WasbConfig,
    select_wasb,
)
from src.tennis_scene.pipeline.storage.codec import unpack_value
from src.tennis_scene.pipeline.storage.scene_index import read_component_descriptor
from src.utils.geometry.temporal_smoothing import (
    smooth_2d_coordinates,
    smooth_2d_trajectory,
)
from src.utils.io import write_json_atomic

TRACE_SCHEMA = "meiji4_ball_selector_trace.v1"
BASELINES = ("R", "C")
CONDITIONS = (*BASELINES, "W1", "W8", "G1", "G8", "G8-cont")


def variant(
    fixed: FixedInputs, method: str, overrides: dict[str, Any]
) -> dict[str, Any]:
    if method == "R":
        return {"method": "raw_argmax", "max_candidates": 1}
    if method == "C":
        return {"method": "current", "max_candidates": 1}
    algorithm = {"W": "wasb", "G": "tracklet_dp"}[method[0]]
    settings = fixed.defaults[algorithm] | overrides
    if method == "G8-cont":
        settings["enable_turns"] = False
    return {"method": algorithm, "max_candidates": int(method[1]), "settings": settings}


@dataclass(frozen=True)
class SelectedView(ModelBallView):
    """A precomputed selection from the detector fields of this camera alone."""

    selection: SelectedBall2D | None = None


def isolated_selection(inputs: LocoMethodInput) -> tuple[SelectedBall2D, ...]:
    rows = []
    for retained in inputs.views:
        view = retained.detector
        if not isinstance(view, SelectedView) or view.selection is None:
            raise ValueError("Expected a camera-local selected replay")
        rows.append(view.selection)
    return tuple(rows)


def replay_current(
    fixed: FixedInputs, identity: ReferenceIdentity, view: ReplayView
) -> Trace:
    """Measure current on its original linear-gated observations and verify the v4 replay."""
    clip, camera = identity.clip_id, view.model.camera_id
    row = fixed.evidence["clips"][clip]
    store = fixed.evidence_root / "store" / clip
    det_node = f"ball_detection/{camera}"
    ref = row["components"][det_node]["reference"]
    doc = read_component_descriptor(
        store, ref, node=det_node, source_sha256=row["source_sha256"]
    )
    directory = (store / ref["path"]).parent
    gated = unpack_value(
        {name: doc["payload"][name] for name in ("uv_px", "confidence", "observed")},
        directory,
        doc["arrays"],
    )
    old = view.current.selected
    replay = smooth_2d_trajectory(
        gated["uv_px"],
        gated["confidence"],
        gated["observed"],
        fps=identity.fps,
        image_size_wh=identity.source_size_wh,
        config=fixed.smoothing,
    )
    if (
        not np.array_equal(replay.accepted, old.observed)
        or not np.array_equal(
            replay.coordinates[replay.accepted], old.uv_px[old.observed]
        )
        or not np.array_equal(
            gated["confidence"][replay.accepted], old.confidence[old.observed]
        )
    ):
        raise ValueError(f"Current v4 replay changed: {clip}/{camera}")
    return view.current


def select_camera(
    fixed: FixedInputs,
    identity: ReferenceIdentity,
    view: ReplayView,
    config: dict[str, Any],
) -> Trace:
    model, table = view.model, view.candidates
    method = config["method"]
    if method == "raw_argmax":
        observed = model.raw_valid
        reason = missing_reasons(table)
        reason[observed] = SelectionReason.CURRENT_ACCEPTED
        return Trace(
            SelectedBall2D(
                model.camera_id, model.raw_uv_px, observed, model.raw_confidence
            ),
            observed.astype(np.int64),
            reason,
            None,
            {},
        )
    if method == "current":
        return replay_current(fixed, identity, view)
    k = config["max_candidates"]
    if k == 1:
        table = replace(
            table,
            uv_px=table.uv_px[:, :1],
            scores=table.scores[:, :1],
            origin=table.origin[:, :1],
            eligible=table.eligible[:, :1],
            local_peak_slot=table.local_peak_slot[:, :1],
        )
    elif k != 8:
        raise ValueError("Expected K=1 or K=8")
    times = model.timestamps_seconds
    if times is None:
        raise ValueError("Candidate selectors require presentation timestamps")
    size = identity.source_size_wh
    if method == "wasb":
        choice = select_wasb(table, times, size, WasbConfig(**config["settings"]))
    elif method == "tracklet_dp":
        choice = select_tracklet_dp(
            table, times, size, TrackletDPConfig(**config["settings"])
        )
    else:
        raise ValueError(f"Unsupported replay method: {method}")
    observed = choice.indices >= 0
    frames, slots = np.flatnonzero(observed), choice.indices[observed]
    before, scores = np.zeros_like(model.raw_uv_px), np.zeros_like(model.raw_confidence)
    before[observed], scores[observed] = (
        table.uv_px[frames, slots],
        table.scores[frames, slots],
    )
    coordinates = smooth_2d_coordinates(
        before,
        scores,
        observed,
        fps=identity.fps,
        image_size_wh=size,
        config=fixed.smoothing,
        segment_starts=choice.track_start,
    )
    selected = SelectedBall2D(
        model.camera_id,
        np.where(observed[:, None], coordinates.coordinates, 0),
        observed,
        scores,
        before,
    )
    return Trace(
        selected,
        choice.indices + 1,
        choice.reason,
        choice.track_start,
        {} if choice.search is None else asdict(choice.search),
    )


def predict_method(
    fixed: FixedInputs,
    prepared: Path,
    manifest: dict[str, Any],
    output: Path,
    name: str,
    config: dict[str, Any],
    commit: str,
    clips: list[str],
) -> None:
    """Run in an independent process so the measured peak RSS belongs to this method."""
    output.mkdir(parents=True, exist_ok=False)
    resources, results = {}, {}
    started = time.perf_counter()
    thresholds = RuleThresholds()
    for clip in clips:
        clip_dir = output / clip
        geometry = fixed.geometry(clip)
        evidence, inputs, players = fixed.load_prepared(
            clip, prepared / clip, manifest["clips"][clip]
        )
        selector_cpu_start, selector_wall_start = (
            time.process_time(),
            time.perf_counter(),
        )
        traces = tuple(
            select_camera(fixed, geometry.identity, view, config) for view in inputs
        )
        selector_cpu = time.process_time() - selector_cpu_start
        selector_wall = time.perf_counter() - selector_wall_start
        replay = replace(
            evidence,
            views=tuple(
                SelectedView(
                    view.camera_id,
                    view.raw_uv_px,
                    view.raw_valid,
                    view.raw_confidence,
                    view.candidates,
                    timestamps_seconds=view.timestamps_seconds,
                    selection=trace.selected,
                )
                for view, trace in zip(evidence.views, traces, strict=True)
            ),
        )
        factory = (lambda: raw_argmax) if name == "R" else (lambda: isolated_selection)
        run = run_loco(
            geometry,
            replay,
            factory,
            method=name,
            method_config=config,
            code_commit=commit,
        )
        for fold in run.folds:
            for observed in fold.selected:
                expected = traces[
                    geometry.identity.camera_ids.index(observed.camera_id)
                ].selected
                if (
                    not np.array_equal(observed.uv_px, expected.uv_px)
                    or not np.array_equal(observed.observed, expected.observed)
                    or not np.array_equal(observed.confidence, expected.confidence)
                ):
                    raise ValueError(
                        f"A retained camera changed selection across folds: {clip}/{observed.camera_id}"
                    )
        score_events, rules_coverage = {}, {}
        rule_cpu_start = time.process_time()
        for fold in run.folds:
            events, coverage = analyze_ball_events(
                fold.result.positions,
                fold.result.valid,
                geometry.identity.fps,
                players=players.evidence,
                thresholds=thresholds,
            )
            fold_name = fold.held_out or "all_views"
            score_events[fold_name] = {
                kind: [e.frame for e in events if e.kind == kind]
                for kind in EVENT_KINDS
            }
            rules_coverage[fold_name] = int(coverage.sum())
        event_cpu = time.process_time() - rule_cpu_start
        results[clip] = {
            "run_sha256": save_loco_run(clip_dir / "loco", run),
            "trace_sha256": {
                trace.selected.camera_id: save_typed(
                    clip_dir / "trace" / trace.selected.camera_id,
                    trace,
                    Trace,
                    schema=TRACE_SCHEMA,
                )
                for trace in traces
            },
            "rule_events": score_events,
            "rule_coverage_frames": rules_coverage,
        }
        resources[clip] = {
            "frames": geometry.identity.num_frames,
            "selector_cpu_s": selector_cpu,
            "selector_wall_s": selector_wall,
            "all_views_cpu_s": run.folds[0].cpu_seconds,
            "all_views_wall_s": run.folds[0].elapsed_seconds,
            "loco_cpu_s": sum(fold.cpu_seconds for fold in run.folds[1:]),
            "loco_wall_s": sum(fold.elapsed_seconds for fold in run.folds[1:]),
            "rule_cpu_s_all_folds": event_cpu,
        }
        print(f"Predicted {name} {clip} ({len(results)}/{len(clips)})", flush=True)
    write_json_atomic(
        output / "predictions.json",
        {
            "condition": name,
            "code_commit": commit,
            "config": config,
            "results": results,
            "cost_by_clip": resources,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "wall_seconds": time.perf_counter() - started,
            "additional_gpu_seconds": 0,
            "rule_thresholds": asdict(thresholds),
        },
    )
