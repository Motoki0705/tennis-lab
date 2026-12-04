"""Audit E-control's input boundary after measurement, without writing replays."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
from typing import Any
from unittest.mock import patch

import assessment_inputs
import pilot
from plan import read_plan
from reaggregate_game_rates import read_stages
from replay import event_clips

from src.tennis_scene.analytics.comparison.contact_alignment import (
    align_contact_hypotheses,
)
from src.tennis_scene.analytics.comparison.inputs import FrozenRelease
from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.events import stream_coverage
from src.tennis_scene.analytics.ingest.auto import (
    read_auto_identities,
    read_auto_release,
    read_settings,
)
from src.tennis_scene.analytics.ingest.v4_reader import V4Clip, _BenchmarkFiles
from src.tennis_scene.analytics.point_outcome.auto_point import (
    BOUNDARY_KINDS,
    infer_points,
)
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.profiles import resolve_profile
from src.utils.io import write_json_atomic

Row = dict[str, Any]
_NATIVE_READ = pilot._read_clip
_NATIVE_ROWS = assessment_inputs._rows


def swap_annotations(changes: Counter[str], *args: Any, **kwargs: Any) -> V4Clip:
    clip = _NATIVE_READ(*args, **kwargs)
    edits = []
    for event in clip.events:
        if not event.adopted_in_v4:
            edits.append(event)
            continue
        subtype = {
            "shot": "serve_underhand"
            if event.subtype == "serve_overhead"
            else "serve_overhead",
            "net": "net_fault" if event.subtype == "net_in" else "net_in",
        }.get(event.kind, event.subtype)
        side = event.court_side
        if event.kind == "shot":
            side = 1 if side is None or side <= 0 else -1
        status = "probable" if event.status == "certain" else "certain"
        changes["subtype"] += subtype != event.subtype
        changes["hitter_side"] += side != event.court_side
        changes["label_status"] += status != event.status
        edits.append(replace(event, subtype=subtype, court_side=side, status=status))
    return replace(clip, events=tuple(edits))


def swap_scoring_rows(db, query: str, *params: Any) -> list[Row]:
    rows = _NATIVE_ROWS(db, query, *params)
    if "FROM point_outcome_gt_labels" in query:
        return [
            {
                **row,
                "terminal_cause": "double_fault"
                if row["terminal_cause"] == "net_error"
                else "net_error",
            }
            for row in rows
        ]
    if "FROM points" in query:
        return [
            {
                **row,
                "winner_team": {"A": "B", "B": "A"}[row["winner_team"]],
                "score_after_json": {
                    key: list(reversed(value))
                    for key, value in row["score_after_json"].items()
                },
            }
            for row in rows
        ]
    return rows


def snapshots(source, annotations, ordinal, case, profile, settings):
    alignment = {
        clip.clip.clip_id: align_contact_hypotheses(
            clip.observed, annotations[clip.clip.clip_id].contacts
        )
        for clip in source.clips
    }
    streams, predictions = {}, {}
    point_inputs: Row = {boundary: {} for boundary in BOUNDARY_KINDS}
    for clip, _ in event_clips(source.clips, annotations, alignment, ordinal, case):
        name = clip.clip.clip_id
        streams[name] = digest_json(asdict(clip.stream))
        predictions[name] = {}
        for boundary in BOUNDARY_KINDS:
            points = infer_points(
                clip.observed.hitter_scene(),
                clip.observed.trajectory(stream_coverage(clip.stream)),
                clip.stream,
                profile=profile,
                match_format=settings.match_format,
                boundaries=boundary,
            )
            point_inputs[boundary].update(
                {(name, point.point_key): point.input_sha256 for point in points}
            )
            predictions[name][boundary] = digest_json(
                [
                    {
                        **asdict(point),
                        "retry_candidates": sorted(point.retry_candidates),
                    }
                    for point in points
                ]
            )
    return streams, predictions, point_inputs


def saved_point_inputs(work_doc: Row) -> Row:
    engine = analytics_engine(os.environ["C22_DEVELOPMENT_DATABASE_URL"])
    try:
        with engine.connect().execution_options(postgresql_readonly=True) as db:
            return {
                boundary: {
                    (name, key): digest
                    for name, key, digest in db.exec_driver_sql(
                        """
                        SELECT c.clip_id, p.point_key, p.input_sha256
                        FROM point_outcome_predictions p JOIN clips c ON c.id = p.clip_id
                        WHERE c.match_context_id = %s
                        """,
                        (context["match_context_id"],),
                    )
                }
                for boundary, context in work_doc["contexts"].items()
            }
    finally:
        engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = read_plan()
    frozen, (stage, _) = read_stages(args.work)
    case = pilot.Condition("E-control", 0, 42)
    path = args.work / stage.name / f"{case.label}.json"
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != stage.hashes[case.label]:
        raise ValueError("Saved E control differs from its condition receipt")
    saved = json.loads(raw)
    root = (
        Path(os.environ["DATA_ROOT"])
        / "tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6"
    )
    benchmark = FrozenRelease.read(root, pilot.V6_MANIFEST)
    sums = (root / "SHA256SUMS").read_bytes()
    settings = read_settings(pilot.SETTINGS)
    if (
        sha256(sums).hexdigest() != pilot.V6_SUMS
        or settings.sha256 != pilot.SETTINGS_SHA256
    ):
        raise ValueError("V6 checksums or match settings differ from the measurement")
    sidecars = read_auto_identities(
        root.with_name("multiview-v6-identity") / pilot.V6_MANIFEST / "match_default",
        pilot.V6_IDENTITY_LINKS,
        pilot.V6_MANIFEST,
    )
    source = read_auto_release(
        root, pilot.V6_MANIFEST, settings, sidecars, development=True
    )
    if (
        Counter(clip.split for clip in source.clips)
        != plan.settings["development_split_counts"]
    ):
        raise ValueError("V6 leakage audit is limited to train and validation")
    profile = resolve_profile(dataset_id=source.dataset_id, sport_type="soft_tennis")
    ordinal = {name: index for index, name in enumerate(sorted(benchmark.rows))}
    reference_engine = analytics_engine(os.environ["C22_REFERENCE_DATABASE_URL"])
    changes: Counter[str] = Counter()
    estimates, references = [], []
    try:
        for variant in ("original", "labels_swapped"):
            read = (
                _NATIVE_READ
                if variant == "original"
                else lambda *a, **kw: swap_annotations(changes, *a, **kw)
            )
            rows = _NATIVE_ROWS if variant == "original" else swap_scoring_rows
            with (
                patch.object(pilot, "_read_clip", read),
                patch.object(assessment_inputs, "_rows", rows),
                reference_engine.connect().execution_options(
                    postgresql_readonly=True
                ) as db,
            ):
                references.append(
                    assessment_inputs.read_reference(
                        db, args.work / "c14-control", plan.settings, stage.split_counts
                    )
                )
                files = _BenchmarkFiles(root, sums)
                annotations = {
                    clip.clip.clip_id: pilot.AnnotatedContacts.read(
                        benchmark, files, clip
                    )
                    for clip in source.clips
                }
            estimates.append(
                snapshots(source, annotations, ordinal, case, profile, settings)
            )
            print(
                f"{case.label}: {variant} projected and inferred in memory", flush=True
            )
    finally:
        reference_engine.dispose()
    first, second = references
    for field in ("winner", "cause", "score_after"):
        changes[field] = sum(
            getattr(row, field) != getattr(second[name], field)
            for name, row in first.items()
        )
    for field in (
        "subtype",
        "hitter_side",
        "label_status",
        "winner",
        "cause",
        "score_after",
    ):
        if not changes[field]:
            raise ValueError(f"The input audit did not change {field}")
    original, swapped = estimates
    stored_streams = {
        name: row["stream_sha256"] for name, row in saved["diagnostic_by_clip"].items()
    }
    original_streams_match = original[0] == stored_streams
    original_point_inputs_match = original[2] == saved_point_inputs(saved)
    mismatches = {
        name
        for name, hashes in original[1].items()
        if hashes != swapped[1].get(name) or original[0][name] != swapped[0].get(name)
    }
    if original[0].keys() != swapped[0].keys():
        raise ValueError("Input variants changed the clip inventory")
    passed = original_streams_match and original_point_inputs_match and not mismatches
    write_json_atomic(
        args.output,
        {
            "status": "passed" if passed else "mismatch",
            "implementation_head": check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "freeze_sha256": frozen.sha256,
            "condition": case.label,
            "clips": len(original[0]),
            "swapped": dict(changes),
            "original_streams_match_saved": original_streams_match,
            "original_point_inputs_match_saved": original_point_inputs_match,
            "stream_sha256": {
                "original": digest_json(original[0]),
                "swapped": digest_json(swapped[0]),
            },
            "inference_sha256": {
                "original": digest_json(original[1]),
                "swapped": digest_json(swapped[1]),
            },
            "mismatched_clips": sorted(mismatches),
        },
    )
    if not passed:
        raise SystemExit("E-control inference mismatched. Parent decision required.")
    print(f"{len(original[0])} streams and both point boundaries match", flush=True)


if __name__ == "__main__":
    main()
