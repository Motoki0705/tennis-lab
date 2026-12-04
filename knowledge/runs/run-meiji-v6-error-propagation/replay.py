"""Replay registered Auto conditions and retain the evidence for split scoring."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from io import BytesIO
from math import hypot
from pathlib import Path
from subprocess import check_output
from time import perf_counter
from typing import Any

import numpy as np
from budget import Budget
from freeze import file_sha256, read_freeze
from numpy.typing import NDArray
from pilot import (
    SETTINGS,
    SETTINGS_SHA256,
    V6_IDENTITY_LINKS,
    V6_MANIFEST,
    V6_SUMS,
    AnnotatedContacts,
    _case_clips,
    _event_accuracy,
)
from plan import RUN, Plan, describe_plan, read_plan
from src.tennis_scene.analytics.comparison.contact_alignment import (
    AlignedContact,
    align_contact_hypotheses,
)
from src.tennis_scene.analytics.comparison.contact_edits import (
    add_contacts,
    check_edited_contacts,
    delete_contacts,
    select_contact_deletions,
    shift_contacts,
)
from verify_overlap import OverlapCheck

from src.tennis_scene.analytics.comparison.inputs import FrozenRelease
from src.tennis_scene.analytics.comparison.report import index_cells
from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.db.statistics import (
    generate_statistics,
    read_statistics_tables,
)
from src.tennis_scene.analytics.ingest.auto import (
    read_auto_identities,
    read_auto_release,
    read_settings,
)
from src.tennis_scene.analytics.ingest.auto_store import persist_auto_ingest
from src.tennis_scene.analytics.ingest.projection import project_auto_clip
from src.tennis_scene.analytics.ingest.v4_reader import _BenchmarkFiles
from src.tennis_scene.analytics.metrics import MetricRecord
from src.tennis_scene.analytics.point_outcome.auto_point import BOUNDARY_KINDS
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.statistics import Cell
from src.tennis_scene.evaluation.ball3d.retriangulation import (
    BallFitInput,
    read_ball_fit_input,
)
from src.tennis_scene.pipeline.components.ball.ball_reconstruction import (
    BallReconstructionResult,
)
from src.utils.io import write_json_atomic


def array_sha256(array: NDArray[Any]) -> str:
    storage = BytesIO()
    np.save(storage, array, allow_pickle=False)
    return sha256(storage.getvalue()).hexdigest()


def distribution(values: NDArray[Any]) -> dict[str, Any]:
    if not values.size:
        return {"count": 0, "p50": None, "p90": None, "p99": None}
    p50, p90, p99 = map(float, np.quantile(values, (0.5, 0.9, 0.99)))
    return {"count": int(values.size), "p50": p50, "p90": p90, "p99": p99}


def runs(valid: NDArray[np.bool_]) -> dict[str, int]:
    changes = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    lengths = changes[1::2] - changes[::2]
    return {"runs": len(lengths), "longest_frames": int(max(lengths, default=0))}


@dataclass(frozen=True, slots=True)
class MeasuredFit(BallFitInput):
    evidence: dict[str, Any]
    samples: dict[str, NDArray[Any]]

    @classmethod
    def wrap(cls, native: BallFitInput) -> MeasuredFit:
        return cls(
            native.camera_ids,
            native.cameras,
            native.image_size,
            native.uv_px,
            native.usable,
            {},
            {},
        )

    def fit(
        self, pixels: NDArray[np.floating[Any]], available: NDArray[np.bool_]
    ) -> BallReconstructionResult:
        result = BallFitInput.fit(self, pixels, available)
        common = result.visibility & self.usable
        inliers = result.trajectory.inliers
        scale = hypot(*self.image_size) / hypot(1920, 1080)
        self.samples["pixel_error_fhd_px"] = (
            np.linalg.norm(
                (result.uv_px[common] - self.uv_px[common]).astype(np.float64),
                axis=1,
            )
            / scale
        )
        self.samples["reprojection_px"] = result.trajectory.reprojection_px[inliers]
        self.evidence.update(
            native_pixels_before_sha256=array_sha256(self.uv_px),
            native_mask_before_sha256=array_sha256(self.usable),
            native_pixels_after_sha256=array_sha256(result.uv_px),
            native_mask_after_sha256=array_sha256(result.visibility),
            retained_views_per_frame=np.bincount(
                result.visibility.sum(axis=0), minlength=len(self.cameras) + 1
            ).tolist(),
            fit_views_per_frame=np.bincount(
                inliers.sum(axis=0), minlength=len(self.cameras) + 1
            ).tolist(),
            by_camera={
                camera: {
                    "before": int(self.usable[view].sum()),
                    "after_edit": int(available[view].sum()),
                    "visible": int(result.visibility[view].sum()),
                    "fit_inliers": int(inliers[view].sum()),
                }
                for view, camera in enumerate(self.camera_ids)
            },
        )
        return result


def evidence_for_clip(
    before, after, measured: MeasuredFit, pooled: dict[str, list[NDArray[Any]]]
) -> dict[str, Any]:
    old, new = before.observed.trajectory(None), after.observed.trajectory(None)
    common = old.valid & new.valid
    samples = dict(
        measured.samples,
        ball_position_error_m=np.linalg.norm(
            (new.positions[common] - old.positions[common]).astype(np.float64),
            axis=1,
        ),
    )
    for key, values in samples.items():
        pooled[key].append(values)
    return {
        "split": before.split,
        "fps": before.observed.fps,
        "original_stream_sha256": digest_json(asdict(before.stream)),
        "ball_position_before_sha256": array_sha256(old.positions),
        "ball_position_after_sha256": array_sha256(new.positions),
        "ball_valid_before_sha256": array_sha256(old.valid),
        "ball_valid_after_sha256": array_sha256(new.valid),
        "valid_before": int(old.valid.sum()),
        "valid_after": int(new.valid.sum()),
        "lost_frames": int((old.valid & ~new.valid).sum()),
        "valid_runs_before": runs(old.valid),
        "valid_runs_after": runs(new.valid),
        "missing_runs_before": runs(~old.valid),
        "missing_runs_after": runs(~new.valid),
        "distributions": {key: distribution(value) for key, value in samples.items()},
        "fit": dict(measured.evidence),
    }


def event_clips(source, annotations, alignment, clip_numbers, case):
    deleted = (
        select_contact_deletions(
            {clip_numbers[clip_id]: rows for clip_id, rows in alignment.items()},
            case.strength,
            case.rng,
        )
        if case.axis == "E1"
        else {}
    )
    for clip in source:
        name = clip.clip.clip_id
        rows, coverage = alignment[name], annotations[name].coverage
        ordinal = clip_numbers[name]
        if case.axis == "E-control":
            edited = delete_contacts(rows, frozenset())
        elif case.axis == "E1":
            edited = delete_contacts(rows, deleted[ordinal])
        elif case.axis == "E2":
            edited = add_contacts(rows, coverage, case.strength, case.rng(ordinal))
        elif case.axis == "E4":
            edited = shift_contacts(
                rows, coverage, int(case.strength), case.rng(ordinal)
            )
        else:
            raise ValueError(f"Unexpected E axis: {case.axis}")
        accepted, checked = check_edited_contacts(clip.observed, edited)
        projected = project_auto_clip(clip, contacts=accepted)
        yield (
            projected,
            {
                "source_component_sha256": annotations[name].component_sha256,
                "source_contacts": len(rows),
                "baseline_supported": sum(
                    row.selected_frame is not None for row in rows
                ),
                "baseline_held": sum(row.hold_reason is not None for row in rows),
                "coverage_sha256": array_sha256(coverage),
                "requested_edits": edited.requested,
                "edits": [asdict(edit) for edit in edited.edits],
                "checked_destination_evidence": [
                    {
                        "frame": row.contact.frame,
                        "kind": row.contact.kind,
                        "supported": row.statistical_eligible,
                        "flags": row.evidence["flags"],
                        "sha256": digest_json(asdict(row)),
                    }
                    for row in checked
                ],
            },
        )


def store_scopes(engine, owner, source, settings, sidecars, condition_pin):
    indexes, contexts, reports = {}, {}, {}
    for boundary in BOUNDARY_KINDS:
        oracle = boundary == "oracle_clip"
        ingest = persist_auto_ingest(
            engine,
            owner,
            source,
            settings,
            sidecars,
            oracle_clip_boundaries=oracle,
            condition_sha256=condition_pin,
        )
        context = ingest["match_context_id"]
        stats = generate_statistics(
            engine,
            match_context_id=context,
            owner_team_id=owner,
            mode="auto",
            manifest_sha256=V6_MANIFEST,
            identity_manifest_sha256=V6_MANIFEST,
        )
        with engine.connect() as connection:
            tables, policy = read_statistics_tables(
                connection, context, owner, "auto", None, None, V6_MANIFEST
            )
        cells = [
            Cell(MetricRecord.from_record(row), row["unknown_by_reason"])
            for row in stats["metric_snapshots"]
        ]
        indexes[boundary] = index_cells(cells, tables, oracle=oracle)
        contexts[boundary] = {
            "match_context_id": context,
            "ingest_run_id": ingest["ingest_run_id"],
            "generation": stats["generation"],
            "input_policy": policy.to_record(),
        }
        reports[boundary] = {
            "statistic_rows": len(cells),
            "points": len(tables["points"]),
            "resolved_winners": sum(
                row["winner_team"] is not None for row in tables["points"]
            ),
            "metric_estimate_kinds": stats["estimate_kind_counts"],
            "score_holds": dict(
                Counter(
                    row["evidence_json"]["score_reconstruction"]["hold_reason"]
                    for row in tables["points"]
                    if row["evidence_json"]["score_reconstruction"].get("hold_reason")
                    is not None
                )
            ),
            "coverage": stats["availability"],
        }
    return indexes, contexts, reports


def read_approval(work: Path, plan) -> tuple[dict[str, Any], dict[str, Any]]:
    c14_path = work / "c14-control/receipt.json"
    c14 = json.loads(c14_path.read_bytes())
    pilot_raw = (work / "b-reference/receipt.json").read_bytes()
    legacy = json.loads(pilot_raw)
    reference = Path(
        "knowledge/runs/run-i3276-meiji-v6-analytics/v6-reference-sha256.txt"
    )
    pins = {
        name: digest
        for digest, name in (
            line.split("  ", 1) for line in reference.read_text().splitlines()
        )
    }
    if (
        sha256(pilot_raw).hexdigest() != c14["b_reference_sha256"]
        or legacy["source"]["execution_head"] != c14["execution_head"]
        or len(legacy["archive"]["raw_results_sha256"]) != 19
        or c14["reference_sha256"] != pins
        or (c14["ball_npy_matches"], c14["rule_stream_matches"], c14["scopes"])
        != (345, 69, 4)
        or c14["prereg_commit"] != plan.settings["prereg_commit"]
        or c14["prereg_sha256"] != plan.settings["prereg_sha256"]
    ):
        raise ValueError(
            "The C14 or C17 acceptance receipt differs from the registered plan"
        )
    return c14, legacy


def check_execution() -> dict[str, Any]:
    code_head = os.environ["C22_CODE_HEAD"]
    commit = os.environ["C22_REPRO_COMMIT"]
    if check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip() != code_head or check_output(["git", "status", "--porcelain"]):
        raise ValueError("C22 replay requires the clean pinned implementation checkout")
    for path in sorted(RUN.glob("*")):
        if path.is_file():
            pinned = check_output(
                ["git", "show", f"{commit}:knowledge/runs/{RUN.name}/{path.name}"]
            )
            if path.read_bytes() != pinned:
                raise ValueError(
                    f"C22 replay script changed after its commit: {path.name}"
                )
    return {"execution_head": code_head, "repro_commit": commit}


def read_overlap_recovery(
    work: Path,
    output: Path,
    plan: Plan,
    execution: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    recovery = json.loads((RUN / "overlap-recovery.json").read_bytes())
    diagnosis_raw = (work / "b-reference/overlap-stop-analysis.json").read_bytes()
    diagnosis = json.loads(diagnosis_raw)
    pins = recovery["saved_result_sha256"]
    prefix = tuple(case.label for case in plan.overlap[: len(pins)])
    old_execution = {
        key: value for key, value in execution.items() if key != "c14_execution_head"
    }
    old_execution.update(
        execution_head=execution["c14_execution_head"],
        repro_commit=recovery["prior_repro_commit"],
    )
    if (
        len(prefix) != 4
        or set(prefix) != pins.keys()
        or set(prefix) != {path.stem for path in output.glob("*.json")}
        or recovery["condition"] != f"development/{prefix[-1]}"
        or recovery["failed_exit_code"] != 1
        or sha256(diagnosis_raw).hexdigest() != recovery["diagnosis_sha256"]
        or sha256((work / "budget.jsonl").read_bytes()).hexdigest()
        != recovery["budget_sha256"]
        or diagnosis["c22_execution"] != old_execution
        or diagnosis["c22_record_sha256"] != pins[prefix[-1]]
        or diagnosis["remaining_differences_after_stream_resolution"]
        or diagnosis["legacy_scores_equal"] is not True
        or diagnosis["cumulative_wall_seconds_before_diagnosis"]
        != recovery["stopped_wall_seconds"]
        or recovery["prior_wall_seconds"]
        < recovery["stopped_wall_seconds"] + diagnosis["diagnosis_wall_seconds"]
    ):
        raise ValueError(
            "The stopped overlap differs from its authorized recovery evidence"
        )

    documents = {}
    for case in plan.overlap[: len(prefix)]:
        raw = (output / f"{case.label}.json").read_bytes()
        document = json.loads(raw)
        if (
            sha256(raw).hexdigest() != pins[case.label]
            or document["execution"] != old_execution
            or document["scope"] != "development"
            or document["condition"] != asdict(case)
            or document["condition_sha256"]
            != digest_json(
                {
                    "condition": document["condition"],
                    **old_execution,
                    **document["fixed_inputs"],
                    "scope": "development",
                }
            )
        ):
            raise ValueError(f"The saved overlap result differs: {case.label}")
        documents[case.label] = document
    return recovery, documents


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=("plan", "overlap", "overlap-resume", "development", "confirmation"),
    )
    args = parser.parse_args()
    plan = read_plan()
    if args.phase == "plan":
        print(json.dumps(describe_plan(plan), ensure_ascii=False, indent=2))
        return

    execution = check_execution()
    work = Path(os.environ["C22_OUTPUT"])
    c14, legacy = read_approval(work, plan)
    frozen = (
        read_freeze(work, plan, execution) if args.phase == "confirmation" else None
    )
    scope = "confirmation" if frozen is not None else "development"
    changed_code = check_output(
        [
            "git",
            "diff",
            "--name-status",
            c14["execution_head"],
            execution["execution_head"],
            "--",
            "src",
            "uv.lock",
        ],
        text=True,
    ).splitlines()
    permitted_changes = (
        [
            "A\tsrc/tennis_scene/analytics/comparison/stream_evidence.py",
            "M\tsrc/tennis_scene/analytics/statistics.py",
        ]
        if frozen is not None
        else ["A\tsrc/tennis_scene/analytics/comparison/stream_evidence.py"]
    )
    if changed_code not in ([], permitted_changes):
        raise ValueError(
            "The development code HEAD differs from the verified replay adapters"
        )
    execution.update(
        c14_execution_head=c14["execution_head"],
        conditions_sha256=plan.sha256,
        prereg_commit=c14["prereg_commit"],
        prereg_sha256=c14["prereg_sha256"],
        c14_receipt_sha256=sha256(
            (work / "c14-control/receipt.json").read_bytes()
        ).hexdigest(),
    )

    output = work / scope
    output.mkdir(exist_ok=frozen is None)
    gate_path = work / "c17-overlap.json"
    recovery, saved_documents = None, {}
    if frozen is not None:
        if (
            file_sha256(work / "budget.jsonl")
            != frozen.document["development_budget_sha256"]
        ):
            raise ValueError(
                "Confirmation must start once from the completed development ledger"
            )
        execution["freeze_sha256"] = frozen.sha256
        cases, gate = frozen.cases, None
    elif args.phase in ("overlap", "overlap-resume"):
        if gate_path.exists() or (
            args.phase == "overlap" and any(output.glob("*.json"))
        ):
            raise ValueError(
                "The 11 overlap conditions require an empty development scope"
            )
        if args.phase == "overlap-resume":
            recovery, saved_documents = read_overlap_recovery(
                work, output, plan, execution
            )
        cases = plan.overlap[len(saved_documents) :]
        gate = OverlapCheck(work / "c14-control", plan.settings, legacy)
    else:
        proof = json.loads(gate_path.read_bytes())
        if proof["execution"] != execution or list(proof["conditions"]) != sorted(
            case.label for case in plan.overlap
        ):
            raise ValueError(
                "The remaining development conditions require the 11 C17 parity checks"
            )
        for label, row in proof["conditions"].items():
            if (
                sha256((output / f"{label}.json").read_bytes()).hexdigest()
                != row["result_sha256"]
            ):
                raise ValueError(f"Verified overlap result changed: {label}")
        cases, gate = plan.remaining, None

    root = (
        Path(os.environ["DATA_ROOT"])
        / "tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6"
    )
    benchmark = FrozenRelease.read(root, V6_MANIFEST)
    sums = (root / "SHA256SUMS").read_bytes()
    settings = read_settings(SETTINGS)
    if sha256(sums).hexdigest() != V6_SUMS or settings.sha256 != SETTINGS_SHA256:
        raise ValueError(
            "V6 checksums or match settings differ from the preregistration"
        )
    fixed_inputs = {
        "manifest_sha256": V6_MANIFEST,
        "sha256sums_sha256": V6_SUMS,
        "auto_links_sha256": V6_IDENTITY_LINKS,
        "settings_sha256": settings.sha256,
    }
    if frozen is not None and fixed_inputs != frozen.document["fixed_inputs"]:
        raise ValueError("The V6 replay inputs do not match the confirmation freeze")
    sidecars = read_auto_identities(
        root.with_name("multiview-v6-identity") / V6_MANIFEST / "match_default",
        V6_IDENTITY_LINKS,
        V6_MANIFEST,
    )
    source = read_auto_release(
        root,
        V6_MANIFEST,
        settings,
        sidecars,
        development=frozen is None,
    )
    if Counter(clip.split for clip in source.clips) != plan.settings[
        f"{scope}_split_counts"
    ] or bool(source.score_gap_before_clip) != (frozen is None):
        raise ValueError(
            f"The clip inventory or P0 timeline differs from the registered {scope} stage"
        )
    ordinal = {name: number for number, name in enumerate(sorted(benchmark.rows))}
    fit_inputs = {
        clip.clip.clip_id: MeasuredFit.wrap(
            read_ball_fit_input(root, benchmark.rows[clip.clip.clip_id])
        )
        for clip in source.clips
    }
    files = _BenchmarkFiles(root, sums)
    annotations = {
        clip.clip.clip_id: AnnotatedContacts.read(benchmark, files, clip)
        for clip in source.clips
    }
    # Keep the archived C14 identity policy while passing only development rows to ingest.
    sidecars = replace(
        sidecars,
        links={
            **sidecars.links,
            "links": [
                row for row in sidecars.links["links"] if row["clip_id"] in annotations
            ],
        },
        per_clip={name: sidecars.per_clip[name] for name in annotations},
    )
    alignment: dict[str, tuple[AlignedContact, ...]] = {}
    if any(case.control == "E-control" for case in cases):
        alignment = {
            clip.clip.clip_id: align_contact_hypotheses(
                clip.observed, annotations[clip.clip.clip_id].contacts
            )
            for clip in source.clips
        }
        write_json_atomic(
            work / f"{scope}-e-alignment.json",
            {
                name: [
                    dict(asdict(row), offset_frames=row.offset_frames) for row in rows
                ]
                for name, rows in alignment.items()
            },
        )

    engine = analytics_engine()
    owner = int(os.environ["OWNER"])
    budget = Budget(engine, work, plan, c14, recovery=recovery)
    if frozen is not None:
        estimate = frozen.document["budget_before_replay"]
        budget.previous_wall = estimate["cumulative_wall_seconds"]
        expected = {f"development/{case.label}" for case in plan.development}
        if budget.completed.keys() != expected:
            raise ValueError(
                "Confirmation requires the 90 completed development conditions"
            )
        measured = budget.measure()
        if (
            measured["scopes_in_scope_database"] != 0
            or measured["cumulative_wall_seconds"]
            + len(cases) * estimate["estimated_wall_seconds_per_condition"]
            + estimate["scoring_wall_seconds_reserved"]
            > plan.settings["max_wall_seconds"]
            or measured["database_bytes"]
            + len(cases) * estimate["estimated_db_bytes_per_condition"]
            > plan.settings["max_database_bytes"]
        ):
            raise ValueError(
                "The live database or elapsed wall time would exceed the frozen budget projection"
            )
    else:
        estimate = {
            "estimated_wall_seconds_per_condition": 47.13,
            "estimated_db_bytes_per_condition": 0,
            "scoring_wall_seconds_reserved": 0,
        }
    overlap_results = {}
    control_document = None
    try:
        if recovery is not None:
            if gate is None:
                raise ValueError("Saved conditions require C17 parity before recovery")
            control_document = saved_documents["B-control-0-s42"]
            for case in plan.overlap[: len(saved_documents)]:
                key = f"development/{case.label}"
                result_sha256 = recovery["saved_result_sha256"][case.label]
                original_receipt = budget.completed.get(key)
                if key != recovery["condition"] and (
                    original_receipt is None
                    or original_receipt["result_sha256"] != result_sha256
                ):
                    raise ValueError(f"The saved budget receipt differs: {case.label}")
                overlap_results[case.label] = dict(
                    gate.verify(
                        case, saved_documents[case.label], control_document, engine
                    ),
                    result_sha256=result_sha256,
                    rechecked_from_saved=True,
                )
                print(f"{case.label} passed C17 parity from stored data", flush=True)
            recovered_label = recovery["condition"].split("/", 1)[1]
            budget.finish_case(
                budget.records[-1], overlap_results[recovered_label]["result_sha256"]
            )
            write_json_atomic(
                work / "c17-overlap-rechecked.json",
                {
                    "execution": execution,
                    "conditions": overlap_results,
                    "recovered_from_job": recovery["failed_job_id"],
                },
            )
        for case in cases:
            key = f"{scope}/{case.label}"
            path = output / f"{case.label}.json"
            if path.exists():
                raise ValueError(f"Refusing to rerun a stored condition: {case.label}")
            started = budget.start_case(
                key,
                estimate["estimated_wall_seconds_per_condition"],
                expected_scopes=2
                * sum(name.startswith(f"{scope}/") for name in budget.completed),
                minimum_database_increment_bytes=estimate[
                    "estimated_db_bytes_per_condition"
                ],
                reserved_wall_seconds=estimate["scoring_wall_seconds_reserved"],
            )
            began = perf_counter()
            print(f"{case.label} start, remaining wall and DB recorded", flush=True)
            for fit in fit_inputs.values():
                fit.evidence.clear()
                fit.samples.clear()
            if case.control == "B-control":
                projected = _case_clips(
                    source.clips,
                    fit_inputs,
                    {} if frozen is not None else annotations,
                    benchmark,
                    case,
                )
            else:
                projected = event_clips(
                    source.clips, annotations, alignment, ordinal, case
                )
            clips, receipts = zip(*projected, strict=True)
            condition_pin = digest_json(
                {
                    "condition": asdict(case),
                    **execution,
                    **fixed_inputs,
                    "scope": scope,
                }
            )
            indexes, contexts, reports = store_scopes(
                engine,
                owner,
                replace(source, clips=clips),
                settings,
                sidecars,
                condition_pin,
            )
            diag, details = {}, {}
            pooled = defaultdict(lambda: defaultdict(list))
            for original, clip, receipt in zip(
                source.clips, clips, receipts, strict=True
            ):
                name = clip.clip.clip_id
                diag[name] = {
                    **receipt,
                    "observation_sha256": clip.observed.observation_sha256,
                    "stream_sha256": digest_json(asdict(clip.stream)),
                    "selected_contacts": len(clip.stream.events),
                    "eligible_contacts": sum(
                        row.statistical_eligible for row in clip.stream.events
                    ),
                }
                if frozen is None:
                    diag[name]["contact_evaluation"] = _event_accuracy(
                        clip, annotations[name]
                    )
                else:
                    diag[name]["contacts_for_scoring"] = {
                        "frames": clip.stream.frames,
                        "coverage": clip.stream.coverage,
                        "eligible": [
                            (row.contact.frame, row.contact.kind)
                            for row in clip.stream.events
                            if row.statistical_eligible
                        ],
                    }
                details[name] = evidence_for_clip(
                    original, clip, fit_inputs[name], pooled[clip.split]
                )
            pooled_data = {
                split: {
                    key: distribution(np.concatenate(samples))
                    for key, samples in pool.items()
                }
                for split, pool in pooled.items()
            }
            pooled_data[scope] = {
                key: distribution(
                    np.concatenate(
                        [array for pool in pooled.values() for array in pool[key]]
                    )
                )
                for key in set().union(*(pool.keys() for pool in pooled.values()))
            }
            document = {
                "condition": asdict(case),
                "condition_sha256": condition_pin,
                "execution": execution,
                "fixed_inputs": fixed_inputs,
                "scope": scope,
                "score_gap_before_clip": source.score_gap_before_clip,
                "diagnostic_by_clip": diag,
                "measurements_by_clip": details,
                "pooled_distributions": pooled_data,
                "contexts": contexts,
                "reports": reports,
                "indexes": indexes,
                "seconds": perf_counter() - began,
            }
            write_json_atomic(path, document)
            result_sha256 = sha256(path.read_bytes()).hexdigest()
            if gate is not None:
                if case.axis == "B-control" and case.seed == 42:
                    control_document = document
                if control_document is None:
                    raise ValueError("C17 parity requires the seed-42 B control first")
                overlap_results[case.label] = dict(
                    gate.verify(case, document, control_document, engine),
                    result_sha256=result_sha256,
                )
            budget.finish_case(started, result_sha256)
            print(
                f"{case.label} completed both boundaries"
                + (" and C17 parity" if gate else ""),
                flush=True,
            )
        if gate is not None:
            check_execution()
            write_json_atomic(
                gate_path, {"execution": execution, "conditions": overlap_results}
            )
            print(
                f"C22 development overlap verified: {len(overlap_results)} conditions, 22 boundaries",
                flush=True,
            )
        if frozen is not None:
            check_execution()
            resources = budget.measure()
            if (
                resources["scopes_in_scope_database"] != 2 * len(cases)
                or resources["cumulative_wall_seconds"]
                > plan.settings["max_wall_seconds"]
                or resources["database_bytes"] > plan.settings["max_database_bytes"]
            ):
                raise ValueError(
                    "Confirmation did not finish within the registered resources"
                )
            verified = {
                case.label: budget.completed[f"{scope}/{case.label}"]["result_sha256"]
                for case in cases
            }
            write_json_atomic(
                work / "confirmation-replay.json",
                {
                    "freeze_sha256": frozen.sha256,
                    "execution": execution,
                    "conditions": verified,
                    "budget_sha256": file_sha256(work / "budget.jsonl"),
                    "e_alignment_sha256": file_sha256(
                        work / "confirmation-e-alignment.json"
                    ),
                    "scopes": 2 * len(cases),
                    "test_scoring": "deferred",
                    "resources": resources,
                },
            )
            print(
                f"C22 confirmation replay complete: {len(cases)} conditions, 96 boundaries",
                flush=True,
            )
    finally:
        if gate is not None:
            gate.close()
        engine.dispose()


if __name__ == "__main__":
    main()
