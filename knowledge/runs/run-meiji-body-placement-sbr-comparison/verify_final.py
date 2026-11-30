"""Check the final decision, held-out receipts and recovered-window videos."""

from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path
from typing import Any

import av
from fixed_inputs import PROTOCOL, read_json
from render_comparison import timestamps
from render_recovery import recovery_windows
from replay_holdout import frozen_decision

from src.utils.checksum import dual_sha256


def verify_test(output: Path, plan: dict[str, Any], archive: Path) -> None:
    test = output / "test"
    summary = test / "summary"
    receipt_path = archive / "test-replay.json"
    receipt = read_json(receipt_path, dual_sha256(summary / receipt_path.name))
    identity = receipt["identity"]
    freeze = identity["decision_commit"]
    decision = frozen_decision(freeze, plan)
    opened = read_json(test / "opened.json", receipt["opened_sha256"])
    if (
        opened["identity"] != identity
        or opened["code_commit"] != receipt["code_commit"]
        or opened["cases"] != receipt["conditions"]
        or list(opened["cases"]) != decision["test_cases_in_order"]
        or receipt["clips"] != opened["clips"]
        or receipt["clips"] != plan["test"]
        or set(receipt["clip_reports_sha256"]) != set(plan["test"])
        or set(receipt["metrics_sha256"]) != {"test-heading.json", "test-metrics.json"}
        or receipt["selected_before_test"] != decision["selected"]
    ):
        raise ValueError("Test evidence changed from the committed decision or opening")
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", freeze, opened["code_commit"]],
        check=True,
    )
    subprocess.run(
        [
            "git",
            "merge-base",
            "--is-ancestor",
            opened["code_commit"],
            receipt["reporting_commit"],
        ],
        check=True,
    )
    for filename, digest in receipt["metrics_sha256"].items():
        for folder in (archive, summary):
            if dual_sha256(folder / filename) != digest:
                raise ValueError(
                    f"Test summary checksum changed in {folder / filename}"
                )
    for name, sha in receipt["clip_reports_sha256"].items():
        row = read_json(test / name / "report.json", sha)
        if row["clip"] != name or list(row["cases"]) != decision["test_cases_in_order"]:
            raise ValueError(f"Incomplete test report for {name}")
        for relative, digest in row["files_sha256"].items():
            if dual_sha256(test / name / relative) != digest:
                raise ValueError(f"Saved test artifact changed in {name}/{relative}")
    print(
        f"Verified the frozen decision and {len(plan['test'])} × {len(opened['cases'])} test receipts"
    )


def verify_recovery(
    output: Path,
    plan: dict[str, Any],
    pinned: dict[str, Any],
    benchmark: Path,
    archive: Path,
) -> None:
    recovery = output / "recovery-review"
    filename = "recovery-videos.json"
    receipt = read_json(archive / filename, dual_sha256(recovery / filename))
    ledger = PROTOCOL.parent / "phase1/coverage-changes.csv"
    windows = recovery_windows(ledger, set(pinned["clips"]) - set(plan["test"]))
    if receipt["ledger_sha256"] != dual_sha256(ledger) or windows != [
        video["window"] for video in receipt["videos"]
    ]:
        raise ValueError(
            "Recovered-window evidence does not match the phase one ledger"
        )
    for clip, checksum in receipt["phase1_clip_reports_sha256"].items():
        read_json(output / "replay" / clip / "report.json", checksum)
    for clip, shots in receipt["shot_sha256"].items():
        for relative, digest in shots.items():
            if dual_sha256(recovery / "shots" / clip / relative) != digest:
                raise ValueError(
                    f"Recovery geometry checksum changed in {clip}/{relative}"
                )
    for video in receipt["videos"]:
        name = video["window"]["clip"]
        clip = pinned["clips"][name]
        media = recovery / video["file"]
        if (
            dual_sha256(media) != video["sha256"]
            or media.stat().st_size != video["bytes"]
        ):
            raise ValueError(f"Recovery video checksum changed in {media}")
        expected_pts = {}
        for camera in clip["cameras"]:
            pts, time_base = timestamps(
                benchmark / camera["path"], camera, clip["fps"], clip["frames"]
            )
            expected_pts[camera["camera_id"]] = {
                "sha256": camera["sha256"],
                "time_base": time_base,
                "first_pts": int(pts[video["first_frame"]]),
                "last_pts": int(pts[video["last_frame"]]),
            }
        if expected_pts != video["source_media"]:
            raise ValueError(f"Camera PTS did not match {media}")
        with av.open(str(media)) as container:
            (stream,) = container.streams.video
            if (
                stream.frames != video["frames"]
                or stream.frames != video["last_frame"] - video["first_frame"] + 1
                or stream.average_rate is None
                or not math.isclose(
                    float(stream.average_rate), video["fps"], rel_tol=0.0, abs_tol=1e-9
                )
                or video["fps"] != clip["fps"] / 2
            ):
                raise ValueError(f"Unexpected output timeline in {media}")
    print(f"Verified {len(windows)} recovered-window videos and four-camera PTS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plan = read_json(PROTOCOL)
    pin_path = PROTOCOL.with_name("input-receipt.json")
    pinned = read_json(pin_path, dual_sha256(args.output / pin_path.name))
    read_json(args.benchmark / "manifest.json", plan["manifest_sha256"])
    archive = PROTOCOL.parent / "final"
    verify_test(args.output, plan, archive)
    verify_recovery(args.output, plan, pinned, args.benchmark, archive)


if __name__ == "__main__":
    main()
