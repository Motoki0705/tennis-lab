"""Compare the fixed review cohort across two replay implementations."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from study import dump, read_json


def compare_clip(
    reference: Path,
    rerun: Path,
    scene_sha256: str,
    clip: str,
    old_head: str,
    new_head: str,
) -> dict[str, Any]:
    differences: dict[str, Any] = {}
    same_fields: list[str] = []
    with (
        np.load(reference / "stages.npz", allow_pickle=False) as old,
        np.load(rerun / "stages.npz", allow_pickle=False) as new,
    ):
        for trace, head in ((old, old_head), (new, new_head)):
            if (
                str(trace["scene_index_sha256"]) != scene_sha256
                or str(trace["clip_id"]) != clip
                or str(trace["replay_code_commit"]) != head
            ):
                raise ValueError(
                    f"Trace source or implementation does not match for {clip}"
                )
        for key in sorted((set(old.files) | set(new.files)) - {"replay_code_commit"}):
            if key not in old or key not in new:
                differences[key] = {
                    "reference_present": key in old,
                    "rerun_present": key in new,
                }
                continue
            a, b = old[key], new[key]
            if a.shape != b.shape or a.dtype != b.dtype:
                differences[key] = {
                    "reference_shape": a.shape,
                    "rerun_shape": b.shape,
                    "reference_dtype": str(a.dtype),
                    "rerun_dtype": str(b.dtype),
                }
                continue
            floating = a.dtype.kind in "fc"
            if np.array_equal(a, b, equal_nan=floating):
                same_fields.append(key)
                continue
            differs = a != b
            if floating:
                differs &= ~(np.isnan(a) & np.isnan(b))
            first = int(np.flatnonzero(differs)[0])
            differences[key] = {
                "different_elements": int(np.count_nonzero(differs)),
                "first_flat_index": first,
                "reference_value": str(a.flat[first]),
                "rerun_value": str(b.flat[first]),
            }

    old_metrics = read_json(reference / "metrics.json")
    new_metrics = read_json(rerun / "metrics.json")
    for key in ("config", "S0_parity", "saved_coverage", "replay_coverage"):
        if old_metrics[key] != new_metrics[key]:
            differences[key] = {
                "reference": old_metrics[key],
                "rerun": new_metrics[key],
            }

    effort = {}
    for key in ("solver_effort", "saved_solver_effort"):
        old_effort = old_metrics[key]
        new_effort = new_metrics[key].copy()
        work = new_effort.pop("work")
        expected_work = {
            "intervals_recorded": 0,
            "intervals_missing": old_effort["intervals"],
            "totals": {},
        }
        if old_effort != new_effort or work != expected_work:
            differences[key] = {"reference": old_effort, "rerun": new_metrics[key]}
        effort[key] = {"work": work, "legacy_evaluations": new_effort["evaluations"]}
    return {"identical_fields": same_fields, "differences": differences, **effort}


def verify(args: argparse.Namespace) -> None:
    manifest = read_json(args.manifest, args.manifest_sha256)
    review_clips = [
        *manifest["split"]["validation"],
        *manifest["split"]["test"],
        "video_000/clip_016",
    ]
    if (
        len(set(review_clips)) != 9
        or "video_000/clip_016" not in manifest["split"]["diagnostic"]
    ):
        raise ValueError("Unexpected review cohort in the pinned manifest")
    for root, expected in (
        (args.reference, args.old_head),
        (args.rerun, args.new_head),
    ):
        summary = read_json(root / "summary.json")
        if (
            summary["code_commit"] != expected
            or summary["pin_manifest_sha256"] != args.manifest_sha256
            or summary["overrides"]
            or not set(review_clips).issubset(summary["clips"])
        ):
            raise ValueError(f"Unexpected replay identity or cohort in {root}")
    results = {
        clip: compare_clip(
            args.reference / Path(clip).name,
            args.rerun / Path(clip).name,
            manifest["clips"][clip]["scene"]["sha256"],
            clip,
            args.old_head,
            args.new_head,
        )
        for clip in review_clips
    }
    changed = {
        clip: list(row["differences"])
        for clip, row in results.items()
        if row["differences"]
    }
    dump(
        args.output,
        {
            "schema_version": 1,
            "manifest_sha256": args.manifest_sha256,
            "reference_code_commit": args.old_head,
            "rerun_code_commit": args.new_head,
            "clips": results,
            "identical_clip_count": len(results) - len(changed),
            "compared_array_count": sum(
                len(row["identical_fields"]) for row in results.values()
            ),
            "changed_fields_by_clip": changed,
        },
    )
    if changed:
        raise SystemExit(f"Replay differences: {changed}")
    print(
        f"{len(results)} clips: matching stage arrays, coverage, rejection codes and legacy solver counts"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "reference", "rerun", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("manifest-sha256", "old-head", "new-head"):
        parser.add_argument(f"--{name}", required=True)
    verify(parser.parse_args())
