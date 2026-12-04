"""Score the frozen test clips once and report all-clip C5 cells separately."""

from __future__ import annotations

import gzip
import json
import os
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from assess import Scope, assess_scope, read_scope
from assessment_inputs import read_reference
from assessment_outputs import write_csv
from assessment_rules import CELL_RULES, compare_metric
from budget import Budget
from freeze import FrozenConfirmation, file_sha256, read_freeze
from pilot import V6_MANIFEST, V6_SUMS, AnnotatedContacts, Condition
from plan import read_plan
from replay import check_execution, read_approval

from src.tennis_scene.analytics.comparison.inputs import (
    CONTACT_TOLERANCE_FRAMES,
    DATASET,
    FrozenRelease,
)
from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.events import validate_coverage
from src.tennis_scene.analytics.ingest.v4_reader import _BenchmarkFiles, _read_clip
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    annotation_events,
)
from src.tennis_scene.ball_events.rules import EVENT_KINDS
from src.utils.io import write_json_atomic
from src.utils.physics.ball.events import match_event_pairs

Row = dict[str, Any]


def score_contacts(captured: Row, reference: AnnotatedContacts) -> Row:
    frames = captured["frames"]
    intervals = captured["coverage"]
    validate_coverage(intervals, frames)
    if len(reference.coverage) != frames:
        raise ValueError("Contact reference and observed frames disagree")
    coverage = np.zeros(frames, dtype=np.bool_)
    for start, stop in intervals:
        coverage[start:stop] = True
    captured_events = captured["eligible"]
    if any(
        not (0 <= frame < frames and coverage[frame]) or kind not in EVENT_KINDS
        for frame, kind in captured_events
    ):
        raise ValueError("Stored eligible contacts must lie in the replay coverage")
    report = {}
    for kind in EVENT_KINDS:
        truth = np.array(
            [frame for frame, typ in reference.contacts if typ == kind], dtype=np.int64
        )
        candidates = [frame for frame, typ in captured_events if typ == kind]
        predictions = [frame for frame in candidates if reference.coverage[frame]]
        pairs = match_event_pairs(
            np.array(predictions, dtype=np.int64), truth, CONTACT_TOLERANCE_FRAMES
        )
        matched = set(pairs[:, 1].tolist())
        report[kind] = {
            "tp": len(pairs),
            "fp": len(predictions) - len(pairs),
            "fn": len(truth) - len(pairs),
            "offset_frames": (pairs[:, 0] - pairs[:, 1]).tolist(),
            "fn_outside_detector_coverage": sum(
                frame not in matched and not coverage[frame] for frame in truth
            ),
            "prediction_outside_reference_coverage": len(candidates) - len(predictions),
        }
    return report


def read_contact_references(
    names: set[str], split: str
) -> dict[str, AnnotatedContacts]:
    root = (
        Path(os.environ["DATA_ROOT"])
        / "tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6"
    )
    release = FrozenRelease.read(root, V6_MANIFEST)
    if names != {
        name for name, timeline in release.timeline.items() if timeline[0] == split
    }:
        raise ValueError(
            "The held-out contact inventory differs from the pinned release"
        )
    sums = root / "SHA256SUMS"
    if file_sha256(sums) != V6_SUMS:
        raise ValueError("The V6 contact reference checksums differ from the freeze")
    files = _BenchmarkFiles(root, sums.read_bytes())
    references = {}
    for name in sorted(names):
        row = release.rows[name]
        clip = _read_clip(
            files,
            row,
            split,
            DATASET,
            scene_evidence="component",
            scene_schema_version=5,
        )
        contacts = tuple(
            sorted(
                (event.frame, event.kind)
                for event in annotation_events(clip.events)
                if event.kind in EVENT_KINDS and clip.coverage[event.frame]
            )
        )
        references[name] = AnnotatedContacts(
            clip.coverage, contacts, row["ball_events"]["component"]["sha256"]
        )
    return references


def validate_replays(work: Path, frozen: FrozenConfirmation, budget: Budget) -> Row:
    proof = json.loads((work / "confirmation-replay.json").read_bytes())
    expected = {
        case.label: budget.completed[f"confirmation/{case.label}"]["result_sha256"]
        for case in frozen.cases
    }
    if (
        proof["freeze_sha256"] != frozen.sha256
        or proof["conditions"] != expected
        or proof["budget_sha256"] != file_sha256(work / "budget.jsonl")
        or proof["e_alignment_sha256"]
        != file_sha256(work / "confirmation-e-alignment.json")
        or proof["scopes"] != 2 * len(frozen.cases)
        or proof["test_scoring"] != "deferred"
        or len(budget.completed) != 138
        or any(
            file_sha256(work / "confirmation" / f"{label}.json") != pin
            for label, pin in expected.items()
        )
    ):
        raise ValueError(
            "Test scoring requires all frozen replays recorded exactly once"
        )
    return proof


def read_replayed_case(
    work: Path, frozen: FrozenConfirmation, proof: Row, case: Condition
) -> Row:
    path = work / "confirmation" / f"{case.label}.json"
    document = json.loads(path.read_bytes())
    if (
        file_sha256(path) != proof["conditions"][case.label]
        or document["scope"] != "confirmation"
        or document["condition"] != asdict(case)
        or document["execution"] != proof["execution"]
        or document["fixed_inputs"] != frozen.document["fixed_inputs"]
        or document["score_gap_before_clip"] is not None
        or set(document["contexts"]) != set(frozen.document["settings"]["boundaries"])
        or any(
            "contact_evaluation" in row or "contacts_for_scoring" not in row
            for row in document["diagnostic_by_clip"].values()
        )
        or Counter(row["split"] for row in document["measurements_by_clip"].values())
        != frozen.document["settings"]["replay_split_counts"]
    ):
        raise ValueError(
            f"The confirmation scope differs from the frozen replay: {case.label}"
        )
    return document


def main() -> None:
    work = Path(os.environ["C22_OUTPUT"])
    execution = check_execution()
    plan = read_plan()
    frozen = read_freeze(work, plan, execution)
    c14, _ = read_approval(work, plan)
    engine = analytics_engine()
    ref_engine = analytics_engine(os.environ["C22_REFERENCE_DATABASE_URL"])
    owner = int(os.environ["OWNER"])
    budget = Budget(engine, work, plan, c14)
    proof = validate_replays(work, frozen, budget)
    budget.previous_wall = proof["resources"]["cumulative_wall_seconds"]
    before = budget.measure()
    if (
        before["scopes_in_scope_database"] != proof["scopes"]
        or before["database_bytes"] > plan.settings["max_database_bytes"]
        or before["cumulative_wall_seconds"] > plan.settings["max_wall_seconds"]
    ):
        raise ValueError("Frozen replay scope or budget does not allow test scoring")
    output = work / "confirmation-assessment"
    output.mkdir(exist_ok=False)
    write_json_atomic(
        output / "started.json",
        {
            "freeze_sha256": frozen.sha256,
            "replay_receipt_sha256": file_sha256(work / "confirmation-replay.json"),
            "execution": execution,
        },
    )
    split = frozen.document["settings"]["independent_scoring_split"]
    split_counts = frozen.document["settings"]["replay_split_counts"]
    with ref_engine.connect().execution_options(postgresql_readonly=True) as conn:
        references = read_reference(
            conn, work / "c14-control", plan.settings, {split: split_counts[split]}
        )
    clips = sorted(references)
    contacts = read_contact_references(set(clips), split)
    alignment = json.loads((work / "confirmation-e-alignment.json").read_bytes())
    controls: dict[str, tuple[Row, dict[str, Scope]]] = {}
    summaries, held_points, match_statistics = [], [], []
    for case in frozen.cases:
        document = read_replayed_case(work, frozen, proof, case)
        for name, source in contacts.items():
            row = document["diagnostic_by_clip"][name]
            row["contact_evaluation"] = score_contacts(
                row["contacts_for_scoring"], source
            )
        with engine.connect().execution_options(postgresql_readonly=True) as conn:
            scopes = {
                boundary: read_scope(
                    conn, owner, document, boundary, references, split_counts, (split,)
                )
                for boundary in frozen.document["settings"]["boundaries"]
            }
        control_label = Condition(case.control, 0, case.seed).label
        if control_label == case.label:
            controls[case.label] = (document, scopes)
        baseline_document, baselines = controls[control_label]
        evidence = {}
        for boundary, scope in scopes.items():
            baseline = baselines[boundary]
            summary, detail = assess_scope(
                case,
                boundary,
                split,
                document,
                baseline_document,
                references,
                baseline,
                scope,
                alignment if case.control == "E-control" else None,
                clips,
            )
            summaries.append(summary)
            for cohort, hold in summary["held_points"].items():
                for metric in ("winner", "cause", "score_after"):
                    held_points.append(
                        {
                            "label": case.label,
                            "boundary": boundary,
                            "cohort": cohort,
                            "metric": metric,
                            "points": hold["points"],
                            **hold[metric],
                        }
                    )
            match_index = scope.indexes_by_split["confirmation"]
            control_index = baseline.indexes_by_split["confirmation"]
            match_comparison = {
                metric: compare_metric(control_index[metric], match_index[metric], rule)
                for metric, rule in CELL_RULES.items()
            }
            match_statistics.append(
                {
                    "label": case.label,
                    "boundary": boundary,
                    "clips": sum(split_counts.values()),
                    "comparison": {
                        metric: {
                            key: item[key]
                            for key in ("coverage", "checks", "comparable_scalars")
                        }
                        for metric, item in match_comparison.items()
                    },
                    "report": document["reports"][boundary],
                }
            )
            evidence[boundary] = {
                "test": detail,
                "whole_match_statistics": {
                    "c5_cells": match_index,
                    "comparison": match_comparison,
                },
            }
        original = json.dumps(evidence, sort_keys=True, allow_nan=False).encode()
        (output / f"{case.label}-evidence.json.gz").write_bytes(
            gzip.compress(original, mtime=0)
        )
        print(
            f"{case.label} scored once for {len(clips)} held-out clips in both boundaries",
            flush=True,
        )
    write_json_atomic(output / "test-scores.json", summaries)
    write_json_atomic(output / "whole-match-statistics.json", match_statistics)
    write_csv(
        output / "test-criteria.csv",
        [
            {
                **{
                    key: item[key]
                    for key in (
                        "label",
                        "axis",
                        "strength",
                        "seed",
                        "boundary",
                        "split",
                    )
                },
                **check,
            }
            for item in summaries
            for check in item["checks"]
        ],
    )
    write_csv(output / "test-e-held-points.csv", held_points)
    after = budget.measure()
    if (
        after["cumulative_wall_seconds"] > plan.settings["max_wall_seconds"]
        or after["database_bytes"] > plan.settings["max_database_bytes"]
    ):
        raise ValueError("Test scoring exceeded the registered resource budget")
    write_json_atomic(
        output / "receipt.json",
        {
            **after,
            "freeze_sha256": frozen.sha256,
            "execution": execution,
            "confirmed_conditions": len(frozen.cases),
            "total_conditions": len(budget.completed),
            "test_scores_sha256": file_sha256(output / "test-scores.json"),
            "whole_match_statistics_sha256": file_sha256(
                output / "whole-match-statistics.json"
            ),
            "point_reference_sha256": digest_json(
                {name: asdict(ref) for name, ref in references.items()}
            ),
            "contact_reference_component_hashes": {
                name: source.component_sha256 for name, source in contacts.items()
            },
            "test_score_runs": 1,
            "test_clips": clips,
            "scoring_process_cpu_seconds": after["process_cpu_seconds"]
            - before["process_cpu_seconds"],
            "scoring_postgres_cpu_seconds": after["postgres_cpu_seconds"]
            - before["postgres_cpu_seconds"],
        },
    )
    print(
        f"C22 test scored once: {len(clips)} held-out clips, {len(summaries)} condition/boundary summaries",
        flush=True,
    )


if __name__ == "__main__":
    main()
