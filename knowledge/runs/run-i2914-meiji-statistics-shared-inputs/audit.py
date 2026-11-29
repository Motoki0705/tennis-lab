"""Audit the 69 score and shared geometry inputs before S3 attribution."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from sqlalchemy import insert

from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.db.models import Organization, Team

V4 = "8e012944b1407d696a1ab1d325ae3c6b60cf26f071752510ea2fc688b031893c"
V5 = "50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7"
PROJECTS = "950cf57ec383aec1899898c01b43f3fb549732c1becc0383441d24f7a73a94d0"


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def read_manifest(root: Path, pin: str) -> dict:
    raw = (root / "manifest.json").read_bytes()
    if digest(raw) != pin:
        raise ValueError(f"Unexpected manifest SHA-256 at {root}")
    return json.loads(raw)


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = args.data_root.resolve()
    path = data / "tennis_multiview/processed/meiji_4cam"
    v4, v5 = (path / f"benchmarks/multiview-v{version}" for version in (4, 5))
    events, identity = read_manifest(v4, V4), read_manifest(v5, V5)
    cols = ("clip_id", "clip_json", "ball_events", "ball", "cameras", "fps", "frames")
    if (
        identity["base"]["manifest_sha256"] != V4
        or events["splits"] != identity["splits"]
        or len(events["clips"]) != len(identity["clips"])
        or len(events["clips"]) != 69
        or any(
            left[key] != right[key]
            for left, right in zip(events["clips"], identity["clips"], strict=True)
            for key in cols
        )
    ):
        raise ValueError("V5 does not refer to the pinned 69 shared inputs")
    args.output.mkdir(parents=True, exist_ok=False)
    source_head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "src"], check=True)
    timings = {}

    def analytics(label: str, *arguments: str) -> bytes:
        start = time.monotonic()
        result = subprocess.check_output(
            [sys.executable, "-m", "src.tennis_scene.analytics", *arguments],
        )
        timings[label] = round(time.monotonic() - start, 3)
        return result

    analytics("db_upgrade", "db", "upgrade")
    analytics("db_check", "db", "check")
    engine = analytics_engine()
    try:
        with engine.begin() as connection:
            org = connection.scalar(
                insert(Organization)
                .values(slug="analytics-audit", name="Analytics audit")
                .returning(Organization.id)
            )
            owner = str(
                connection.scalar(
                    insert(Team)
                    .values(
                        organization_id=org,
                        slug="analytics-audit",
                        name="Analytics audit",
                    )
                    .returning(Team.id)
                )
            )
    finally:
        engine.dispose()

    ingest = json.loads(
        analytics(
            "ingest",
            "ingest",
            "--data-root",
            str(data),
            "--v4-root",
            str(v4),
            "--projects",
            str(path / "projects.json"),
            "--projects-sha256",
            PROJECTS,
            "--owner-team",
            owner,
            "--manifest-sha256",
            V4,
        )
    )
    analytics(
        "geometry",
        "geometry",
        "--benchmark",
        str(v4),
        "--manifest-sha256",
        V4,
        "--owner-team",
        owner,
        "--ingest-run",
        str(ingest["ingest_run_id"]),
    )
    command = (
        "metrics",
        "generate",
        "--owner-team",
        owner,
        "--match-context",
        str(ingest["match_context_id"]),
        "--manifest-sha256",
        V4,
    )
    first, second = analytics("generate_1", *command), analytics("generate_2", *command)
    if first != second:
        raise ValueError("Statistics replay changed the output")
    report = json.loads(first)
    if report["clip_count"] != 69:
        raise ValueError("Incomplete PostgreSQL ingest")
    cell = max(
        (
            row
            for row in report["metric_snapshots"]
            if row["metric_id"] == "conditional.point_win_rate"
            and row["subject_id"] == "A"
            and "contact_height" in row["filters"]["bins"]
            and row["numerator"]
        ),
        key=lambda row: (row["denominator"], -row["id"]),
    )
    result = json.loads(
        analytics(
            "evidence",
            "metrics",
            "evidence",
            "--id",
            str(cell["id"]),
            "--owner-team",
            owner,
        )
    )
    point_rows = [
        row for row in result["evidence"] if row["group"] == "numerator_point_ids"
    ]
    shot_rows = [
        row["record"]
        for row in result["evidence"]
        if row["group"] == "denominator_support_ball_event_ids"
    ]
    if [row["id"] for row in point_rows] != cell["source_ids"][
        "numerator_point_ids"
    ] or [row["event"]["id"] for row in shot_rows] != cell["source_ids"][
        "denominator_support_ball_event_ids"
    ]:
        raise ValueError("Cell evidence does not contain the recorded IDs")
    locators = []
    for row in shot_rows:
        clip = row["clip"]
        meta = clip["provenance"]
        source = row["source"]
        origin = json.loads((v4 / meta["clip_json"]["path"]).read_bytes())
        expected = {
            camera["camera_id"]: round(
                (
                    origin["global_start_sec"]
                    + source["clip_frame"] / origin["fps"]
                    + camera["offset_sec"]
                )
                * camera["source_fps"]
            )
            for camera in origin["cameras"]
        }
        observed = {
            camera["camera_id"]: camera["source_frame"] for camera in source["cameras"]
        }
        if expected != observed or len(observed) != 4:
            raise ValueError(f"Original camera frame mismatch for {clip['clip_id']}")
        if (
            not meta["annotation_provenance"]
            or not (v4 / meta["scene_npz"]["path"]).is_file()
        ):
            raise ValueError(
                f"Missing annotation or V4 scene reference for {clip['clip_id']}"
            )
        locators.append(
            {
                "clip_id": clip["clip_id"],
                "event_id": row["event"]["source_event_id"],
                "clip_frame": source["clip_frame"],
                "camera_frames": observed,
                "scene_npz": meta["scene_npz"]["path"],
            }
        )

    summarized = {
        "source_head": source_head,
        "v4_manifest_sha256": V4,
        "v5_manifest_sha256": V5,
        "projects_json_sha256": PROJECTS,
        "clip_count": report["clip_count"],
        "clips_by_split": report["clips_by_split"],
        "snapshot_count": len(report["metric_snapshots"]),
        "generation": report["generation"],
        "replay_sha256": digest(first),
        "availability": report["availability"],
        "net_crossing_status_counts": report["net_crossing_status_counts"],
        "net_crossings_outside_span": report["net_crossings_outside_span"],
        "landing_missing_by_reason": report["landing_missing_by_reason"],
        "team_point_win": [
            row
            for row in report["metric_snapshots"]
            if row["metric_id"] == "point.win_rate"
        ],
        "sample_cell": cell,
        "sample_source_locations": locators,
        "timing_seconds": timings,
    }
    (args.output / "coverage.json").write_text(
        json.dumps(summarized, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "head": summarized["source_head"],
                "clips": summarized["clip_count"],
                "snapshot_count": summarized["snapshot_count"],
                "replay_sha256": summarized["replay_sha256"],
                "source_locations": len(locators),
                "timings": timings,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    run()
