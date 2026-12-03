"""Run the registered CPU conditions on Meiji V6 train and validation."""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import floor, hypot, log, sqrt
from pathlib import Path
from subprocess import check_output, run
from time import perf_counter
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy.stats import chi2

from src.tennis_scene.analytics.comparison.inputs import (
    CONTACT_TOLERANCE_FRAMES,
    FrozenRelease,
)
from src.tennis_scene.analytics.comparison.report import compare_cells, index_cells
from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.db.statistics import (
    generate_statistics,
    read_statistics_tables,
)
from src.tennis_scene.analytics.events import stream_coverage
from src.tennis_scene.analytics.geometry import BallTrajectory
from src.tennis_scene.analytics.ingest.auto import (
    AutoClip,
    read_auto_identities,
    read_auto_release,
    read_settings,
)
from src.tennis_scene.analytics.ingest.auto_store import persist_auto_ingest
from src.tennis_scene.analytics.ingest.projection import project_auto_clip
from src.tennis_scene.analytics.ingest.v4_reader import _BenchmarkFiles, _read_clip
from src.tennis_scene.analytics.metrics import MetricRecord
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.point_outcome.sequence.meiji import (
    V6_IDENTITY_LINKS,
    V6_MANIFEST,
    V6_SUMS,
)
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    annotation_events,
)
from src.tennis_scene.analytics.statistics import Cell
from src.tennis_scene.ball_events.rules import EVENT_KINDS, EventKind
from src.tennis_scene.evaluation.ball3d.coverage import BallSamples
from src.tennis_scene.evaluation.ball3d.degradation import (
    gaussian_error,
    uniform_missing,
)
from src.tennis_scene.evaluation.ball3d.retriangulation import (
    BallFitInput,
    ball_fit_hashes,
    read_ball_fit_input,
)
from src.utils.io import write_json_atomic
from src.utils.physics.ball.events import match_event_pairs

RUN = Path(__file__).resolve().parent
REFERENCE = RUN.parent / "run-i3276-meiji-v6-analytics"
SETTINGS = RUN.parent / "run-i2935-v5-analytics-modes" / "match-settings.json"
SETTINGS_SHA256 = "278a0d9b7af3de4c5ea09272decfa12239a34cd4d4419390e2e3e951a1e56f79"
AXES = ("B1", "B2", "B4", "B5", "E1", "E2", "E4")
Contact = tuple[int, EventKind]


@dataclass(frozen=True)
class Condition:
    axis: str
    strength: float
    seed: int

    @property
    def label(self) -> str:
        return f"{self.axis}-{self.strength:g}-s{self.seed}"

    @property
    def control(self) -> str:
        return "B-control" if self.axis.startswith("B") else "E-control"

    def rng(self, clip_index: int, view: int = 0) -> np.random.Generator:
        axis = AXES.index(self.axis) + 1
        return np.random.Generator(np.random.PCG64(
            np.random.SeedSequence([self.seed, clip_index, axis, view])
        ))


@dataclass(frozen=True)
class AnnotatedContacts:
    coverage: NDArray[np.bool_]
    contacts: tuple[Contact, ...]
    component_sha256: str

    @classmethod
    def read(cls, benchmark: FrozenRelease, files: _BenchmarkFiles, clip: AutoClip) -> AnnotatedContacts:
        row = benchmark.rows[clip.clip.clip_id]
        picked = _read_clip(
            files, row, clip.split, clip.clip.dataset_id,
            scene_evidence="component", scene_schema_version=5,
        )
        contacts = tuple(sorted(
            (event.frame, cast(EventKind, event.kind))
            for event in annotation_events(picked.events)
            if event.kind in EVENT_KINDS and picked.coverage[event.frame]
        ))
        return cls(picked.coverage, contacts, row["ball_events"]["component"]["sha256"])


def _registered_conditions() -> tuple[list[Condition], dict[str, str]]:
    plan_commit = os.environ["PLAN_COMMIT"]
    head = check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    run(["git", "merge-base", "--is-ancestor", plan_commit, head], check=True)
    plan_path = RUN.joinpath("conditions.json")
    stored = check_output(["git", "show", f"{plan_commit}:{plan_path.relative_to(Path.cwd())}"])
    if stored != plan_path.read_bytes():
        raise ValueError("The pilot conditions differ from the registered commit")
    document = json.loads(stored)
    if (
        document["schema"] != "meiji_v6_error_propagation_pilot.v1"
        or document["manifest_sha256"] != V6_MANIFEST
        or document["splits"] != ["train", "val"]
        or tuple(document["levels"]) != AXES
    ):
        raise ValueError("Expected the fixed 7-axis Meiji V6 development plan")
    cases = [
        Condition(control, 0.0, seed)
        for control in ("B-control", "E-control")
        for seed in document["control_seeds"]
    ]
    cases.extend(
        Condition(axis, strength, seed)
        for axis, strengths in document["levels"].items()
        for strength in strengths
        for seed in document["intervention_seeds"]
    )
    if len(cases) != 34 or len({case.label for case in cases}) != len(cases):
        raise ValueError("The registered pilot must contain 34 distinct cases")
    return cases, {
        "execution_head": head,
        "plan_commit": plan_commit,
        "plan_sha256": sha256(stored).hexdigest(),
    }


def _control_gate(directory: Path) -> dict[str, str]:
    receipt = json.loads((directory / "adapter-control.json").read_bytes())
    if (
        receipt["identical_rule_streams"] != 69
        or len(receipt["ball_npy_sha256"]) != 69
        or any(len(hashes) != 5 for hashes in receipt["ball_npy_sha256"].values())
    ):
        raise ValueError("The full observation replay receipt must cover 69 clips")
    expected = {}
    for line in (REFERENCE / "v6-reference-sha256.txt").read_text().splitlines():
        pin, name = line.split("  ", 1)
        if sha256((directory / name).read_bytes()).hexdigest() != pin:
            raise ValueError(f"Unedited replay differs from C14: {name}")
        expected[name] = pin
    return expected


def _p90(values: NDArray[np.floating[Any]]) -> float | None:
    return float(np.quantile(values, 0.90)) if len(values) else None


def _ball_change(
    original: BallTrajectory, amended: BallTrajectory,
) -> dict[str, Any]:
    common = original.valid & amended.valid
    return {
        "frames": len(original.valid),
        "original_valid": int(original.valid.sum()),
        "edited_valid": int(amended.valid.sum()),
        "lost": int((original.valid & ~amended.valid).sum()),
        "gained": int((~original.valid & amended.valid).sum()),
        "common_valid": int(common.sum()),
        "position_p90_m": _p90(np.linalg.norm(
            (amended.positions[common] - original.positions[common]).astype(np.float64), axis=1
        )),
    }


def _count(size: int, fraction: float) -> int:
    return floor(size * fraction + 0.5)


def _refit(
    native: BallFitInput, case: Condition, ordinal: int, clip: AutoClip,
) -> tuple[BallTrajectory, dict[str, Any]]:
    pixels = native.uv_px.astype(np.float64)
    available = native.usable.copy()
    scale = hypot(*native.image_size) / hypot(1920, 1080)
    if case.axis in ("B1", "B2"):
        for view, valid in enumerate(available):
            rng = case.rng(ordinal, view)
            indices = np.flatnonzero(valid)
            if case.axis == "B1":
                pixels[view, indices] += rng.standard_normal((len(indices), 2)) * (
                    case.strength * scale / sqrt(2 * log(10))
                )
            else:
                valid[rng.permutation(indices)[:_count(len(indices), case.strength)]] = False
    result = native.fit(pixels, available)
    common = result.visibility & native.usable
    residual = result.trajectory.reprojection_px[result.trajectory.inliers]
    return BallTrajectory(result.trajectory.positions, result.trajectory.valid, clip.observed.fps), {
        "native_pixels": int(native.usable.sum()),
        "remaining_pixels": int(result.visibility.sum()),
        "removed_by_condition": int((native.usable & ~available).sum()),
        "outside_image": int((available & ~result.visibility).sum()),
        "pixel_error_p90_fhd_px": _p90(np.linalg.norm(
            (result.uv_px[common] - native.uv_px[common]).astype(np.float64), axis=1
        ) / scale),
        "reprojection_p90_px": _p90(residual),
        "rejection_counts": {str(code): count for code, count in Counter(
            map(int, result.trajectory.reasons)
        ).items()},
        "fit_npy_sha256": ball_fit_hashes(result, native.image_size),
    }


def _contacts(
    source: AnnotatedContacts, case: Condition, ordinal: int, *, max_shift: int = 5,
) -> tuple[tuple[Contact, ...], dict[str, Any]]:
    selected = source.contacts
    changes: dict[str, Any] = {"edited": 0, "ineligible": 0, "collisions": 0}
    if case.axis == "E-control":
        return selected, changes
    rng = case.rng(ordinal)
    count = _count(len(selected), case.strength)
    if case.axis == "E1":
        remove = set(rng.permutation(len(selected))[:count].tolist())
        changes["edited"] = len(remove)
        return tuple(event for index, event in enumerate(selected) if index not in remove), changes
    if case.axis == "E2":
        candidates = source.coverage.copy()
        for frame, _ in selected:
            candidates[max(0, frame - 2):frame + 3] = False
        added = tuple(
            (int(frame), EVENT_KINDS[kind_index])
            for frame, kind_index in zip(
                rng.permutation(np.flatnonzero(candidates))[:count],
                rng.integers(len(EVENT_KINDS), size=min(count, int(candidates.sum()))),
                strict=True,
            )
        )
        changes.update(edited=len(added), ineligible=count - len(added), added=added)
        return tuple(sorted((*selected, *added))), changes
    if case.axis != "E4":
        raise ValueError(f"Unknown event intervention: {case.axis}")
    signed = rng.choice((-1, 1), size=len(selected)) * int(case.strength)
    occupied = set(selected)
    moves = []
    for (frame, kind), offset in zip(selected, signed, strict=True):
        target = int(frame + offset)
        if (
            frame < max_shift or frame + max_shift >= len(source.coverage)
            or not source.coverage[frame - max_shift:frame + max_shift + 1].all()
        ):
            changes["ineligible"] += 1
        elif (target, kind) in occupied:
            changes["collisions"] += 1
        else:
            occupied.remove((frame, kind))
            occupied.add((target, kind))
            moves.append((frame, target, kind))
    changes.update(edited=len(moves), moves=moves)
    return tuple(sorted(occupied)), changes


def _case_clips(
    source: tuple[AutoClip, ...],
    fit_inputs: dict[str, BallFitInput],
    annotations: dict[str, AnnotatedContacts],
    benchmark: FrozenRelease,
    case: Condition,
) -> Iterator[tuple[AutoClip, dict[str, Any]]]:
    clip_numbers = {name: index for index, name in enumerate(sorted(benchmark.rows))}
    for clip in source:
        name = clip.clip.clip_id
        ordinal = clip_numbers[name]
        original = clip.observed.trajectory(None)
        receipt: dict[str, Any] = {}
        if case.axis in ("B-control", "B1", "B2"):
            track, receipt = _refit(fit_inputs[name], case, ordinal, clip)
            if case.axis == "B-control" and receipt["fit_npy_sha256"] != benchmark.rows[name]["ball"]["npy_sha256"]:
                raise ValueError(f"Development control ball fit differs from V6: {name}")
        elif case.axis in ("B4", "B5"):
            samples = BallSamples(clip.observed.arrays["ball_3d"], original.valid, original.valid)
            rng = case.rng(ordinal)
            if case.axis == "B4":
                changed = gaussian_error(samples, case.strength / sqrt(chi2.ppf(.9, 3)), rng)
            else:
                changed = uniform_missing(samples, case.strength, rng)
            track = BallTrajectory(changed.positions, changed.available, original.fps)
        else:
            ref = annotations[name]
            edited, receipt = _contacts(ref, case, ordinal)
            projected = project_auto_clip(clip, contacts=edited)
            yield projected, {
                **receipt,
                "source_component_sha256": ref.component_sha256,
                "source_contacts": len(ref.contacts),
                "frames_shift_p90": 0 if not receipt.get("moves") else case.strength,
                "ms_shift_p90": 0 if not receipt.get("moves") else case.strength / clip.observed.fps * 1000,
            }
            continue
        projected = project_auto_clip(clip, trajectory=track)
        yield projected, {**receipt, "ball_3d": _ball_change(original, track)}


def _event_accuracy(clip: AutoClip, reference: AnnotatedContacts) -> dict[str, Any]:
    detected = stream_coverage(clip.stream)
    report = {}
    for kind in EVENT_KINDS:
        truth = np.array([frame for frame, typ in reference.contacts if typ == kind], dtype=np.int64)
        predicted = []
        outside = 0
        for row in clip.stream.events:
            event = row.contact
            if event.kind != kind or not row.statistical_eligible:
                continue
            if reference.coverage[event.frame]:
                predicted.append(event.frame)
            else:
                outside += 1
        pairs = match_event_pairs(np.array(predicted, dtype=np.int64), truth, CONTACT_TOLERANCE_FRAMES)
        matched = set(pairs[:, 1].tolist())
        report[kind] = {
            "tp": len(pairs),
            "fp": len(predicted) - len(pairs),
            "fn": len(truth) - len(pairs),
            "fn_outside_detector_coverage": sum(frame not in matched and not detected[frame] for frame in truth.tolist()),
            "prediction_outside_reference_coverage": outside,
            "offset_frames": (pairs[:, 0] - pairs[:, 1]).tolist(),
        }
    return report


def main() -> None:
    cases, execution = _registered_conditions()
    execution.update(_control_gate(Path(os.environ["CONTROL"])))
    out = Path(os.environ["OUT"])
    owner = int(os.environ["OWNER"])
    meiji = Path(os.environ["DATA_ROOT"]) / "tennis_multiview" / "processed" / "meiji_4cam"
    root = meiji / "benchmarks/multiview-v6"
    benchmark = FrozenRelease.read(root, V6_MANIFEST)
    sums = (root / "SHA256SUMS").read_bytes()
    if sha256(sums).hexdigest() != V6_SUMS:
        raise ValueError("The V6 release checksums differ from C14")
    settings = read_settings(SETTINGS)
    if settings.sha256 != SETTINGS_SHA256:
        raise ValueError("C14 match settings differ from the fixed inputs")
    sidecars = read_auto_identities(
        root.with_name("multiview-v6-identity") / V6_MANIFEST / "match_default", V6_IDENTITY_LINKS, V6_MANIFEST
    )
    source = read_auto_release(root, V6_MANIFEST, settings, sidecars, development=True)
    if Counter(clip.split for clip in source.clips) != {"train": 47, "val": 11} or not source.score_gap_before_clip:
        raise ValueError("Unexpected development scope or missing score gap")
    fit_inputs = {
        clip.clip.clip_id: read_ball_fit_input(root, benchmark.rows[clip.clip.clip_id])
        for clip in source.clips
    }
    files = _BenchmarkFiles(root, sums)
    annotations = {
        clip.clip.clip_id: AnnotatedContacts.read(benchmark, files, clip)
        for clip in source.clips
    }
    engine = analytics_engine()
    settings_pin = {
        "manifest_sha256": V6_MANIFEST,
        "sha256sums_sha256": V6_SUMS,
        "auto_links_sha256": V6_IDENTITY_LINKS,
        "settings_sha256": settings.sha256,
    }
    bases = {}
    try:
        for case in cases:
            condition_pin = digest_json({"condition": asdict(case), **execution, **settings_pin})
            path = out / f"{case.label}.json"
            if path.exists():
                cached = json.loads(path.read_text())
                if cached["condition_sha256"] != condition_pin:
                    raise ValueError(f"Existing result for a different condition configuration: {path}")
                if case.seed == 42 and case.axis == case.control:
                    bases[case.control] = cached["indexes"]
                continue
            started = perf_counter()
            clips, receipts = zip(*_case_clips(source.clips, fit_inputs, annotations, benchmark, case), strict=True)
            selected = replace(source, clips=clips)
            indexes, contexts, reports = {}, {}, {}
            for boundaries, oracle in (("oracle_clip", True), ("observed", False)):
                ingest = persist_auto_ingest(
                    engine, owner, selected, settings, sidecars,
                    oracle_clip_boundaries=oracle, condition_sha256=condition_pin,
                )
                context = ingest["match_context_id"]
                stats = generate_statistics(
                    engine, match_context_id=context, owner_team_id=owner, mode="auto",
                    manifest_sha256=V6_MANIFEST, identity_manifest_sha256=V6_MANIFEST,
                )
                with engine.connect() as connection:
                    tables, policy = read_statistics_tables(
                        connection, context, owner, "auto", None, None, V6_MANIFEST
                    )
                records = [
                    Cell(MetricRecord.from_record(row), row["unknown_by_reason"])
                    for row in stats["metric_snapshots"]
                ]
                indexes[boundaries] = index_cells(records, tables, oracle=oracle)
                contexts[boundaries] = {
                    "match_context_id": context,
                    "ingest_run_id": ingest["ingest_run_id"],
                    "generation": stats["generation"],
                    "input_policy": policy.to_record(),
                }
                reports[boundaries] = {
                    "statistic_rows": len(records),
                    "points": len(tables["points"]),
                    "resolved_winners": sum(row["winner_team"] is not None for row in tables["points"]),
                    "metric_estimate_kinds": stats["estimate_kind_counts"],
                    "score_holds": dict(Counter(
                        row["evidence_json"]["score_reconstruction"].get("hold_reason")
                        for row in tables["points"]
                        if row["evidence_json"]["score_reconstruction"].get("hold_reason") is not None
                    )),
                    "coverage": stats["availability"],
                }
            if case.seed == 42 and case.axis == case.control:
                bases[case.control] = indexes
            comparison = {
                bounds: compare_cells({"control": bases[case.control][bounds], "condition": index})
                for bounds, index in indexes.items()
            }
            diagnostic = {}
            for clip, receipt in zip(clips, receipts, strict=True):
                diagnostic[clip.clip.clip_id] = {
                    **receipt,
                    "observation_sha256": clip.observed.observation_sha256,
                    "stream_sha256": digest_json(asdict(clip.stream)),
                    "selected_contacts": len(clip.stream.events),
                    "eligible_contacts": sum(row.statistical_eligible for row in clip.stream.events),
                    "contact_evaluation": _event_accuracy(clip, annotations[clip.clip.clip_id]),
                }
            elapsed = perf_counter() - started
            write_json_atomic(path, {
                "condition": asdict(case),
                "condition_sha256": condition_pin,
                "execution": execution,
                "fixed_inputs": settings_pin,
                "score_gap_before_clip": source.score_gap_before_clip,
                "diagnostic_by_clip": diagnostic,
                "contexts": contexts,
                "reports": reports,
                "indexes": indexes,
                "comparison": comparison,
                "seconds": elapsed,
            })
            print(f"{case.label} committed both DB scopes and C5 comparisons in {elapsed:.2f} s", flush=True)
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
