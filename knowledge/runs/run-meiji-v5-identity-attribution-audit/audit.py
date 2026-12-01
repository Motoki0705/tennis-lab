"""Compare persisted analytics to visual pair/side and service-taker labels."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import groupby, pairwise, product
from math import ceil
from pathlib import Path

import numpy as np

GT_ROOT = Path("knowledge/runs/run-i2746-cross-clip-player-id-ablation")
HITTER_ROOT = Path("knowledge/runs/run-i2759-v4-hitter-rule-eval")
MANIFEST_SHA = "50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7"
PROJECTS_SHA = "950cf57ec383aec1899898c01b43f3fb549732c1becc0383441d24f7a73a94d0"


def read_json(path, expected=None):
    raw = path.read_bytes()
    if expected and sha256(raw).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return json.loads(raw)


def truth_by_side(gt):
    opening = gt["clips"]["clip_000"]["players"]
    members = {
        side: tuple(
            sorted(row["gt_global_player_id"] for row in opening if row["side"] == side)
        )
        for side in (-1, 1)
    }
    return {
        row["clip_id"]: {
            side: members[-side if row["end_flipped_vs_clip000"] else side]
            for side in (-1, 1)
        }
        for row in gt["clips"].values()
    }


def compare_dev(benchmark, manifest, truth):
    dev = {
        clip
        for split in ("train", "val")
        for clip in manifest["splits"][split]["clip_ids"]
    }
    candidates = {
        (guard, duration): Counter()
        for guard, duration in product((0.15, 0.35, 0.70), (0.10, 0.25, 0.50))
    }
    ids = manifest["player_identities"]["registry_ids"]
    for clip in manifest["clips"]:
        if clip["clip_id"] not in dev:
            continue
        with np.load(
            benchmark / clip["exports"]["scene/scene"]["path"], allow_pickle=False
        ) as scene:
            y = scene["player_position"][:, :, 1]
            valid = scene["player_valid"]
            identity = scene["player_frame_global_id_index"]
            serves = scene["ball_event_frame"][
                (scene["ball_event_subtype"] < 2) & (scene["ball_event_status"] == 0)
            ]
        expected = truth[clip["clip_id"]]
        for (guard, duration), counts in candidates.items():
            sides = np.where(valid & (np.abs(y) >= guard), np.sign(y), 0)
            minimum = max(2, ceil(duration * clip["fps"]))
            frame_pairs = []
            for slot, side in zip(identity.T, sides.T, strict=True):
                members = tuple(
                    tuple(sorted(ids[i] for i in slot[side == sign] if i >= 0))
                    for sign in (-1, 1)
                )
                if (
                    (side != 0).sum() == 4
                    and tuple(map(len, members)) == (2, 2)
                    and len(set(sum(members, ()))) == 4
                ):
                    frame_pairs.append(members)
                else:
                    frame_pairs.append(None)
            start = 0
            paired = bad = supported = 0
            for members, spans in groupby(frame_pairs):
                length = sum(1 for _ in spans)
                if members and length >= minimum:
                    paired += length
                    bad += length * (members != (expected[-1], expected[1]))
                    supported += int(
                        ((serves >= start) & (serves < start + length)).sum()
                    )
                start += length
            counts.update(
                clips=1,
                frames=start,
                paired_frames=paired,
                wrong_pair_frames=bad,
                clips_with_pairs=int(paired > 0),
                clips_with_wrong_pairs=int(bad > 0),
                certain_serves=len(serves),
                serves_inside_pair_span=supported,
            )
    return [
        {"net_deadband_m": guard, "min_stable_seconds": seconds, **counts}
        for (guard, seconds), counts in candidates.items()
    ]


def independent_servers(export, gt, projects, scoring_teams, hitter_labels):
    gt_by_clip_id = {row["clip_id"]: row for row in gt["clips"].values()}
    clips = {row["id"]: row["clip_id"] for row in export["clips"]}
    event_by_id = {
        (clips[row["clip_id"]], row["source_event_id"]): row
        for row in export["ball_events"]
    }
    scores = {row["name"]: row["score"] for row in projects["clips"]}
    counts = defaultdict(Counter)
    for row in hitter_labels:
        if not row["subtype"].startswith("serve_"):
            continue
        clip_id = row["clip_id"]
        event = event_by_id[clip_id, row["source_event_id"]]
        if not event["in_point"]:
            continue
        assert row["visibility_status"].startswith("confirmed") and event[
            "frame"
        ] == int(row["frame"])
        person = next(
            p
            for p in gt_by_clip_id[clip_id]["players"]
            if p["scene_track_id"] == int(row["gt_local_player_id"])
        )
        gid = person["gt_global_player_id"]
        if gid is None and person["mixed_interval"]:
            gid = next(
                (
                    key
                    for key, (start, end) in person["mixed_interval"].items()
                    if start <= event["frame"] < end
                ),
                None,
            )
        summary = counts[row["split"]]
        summary["checked"] += 1
        if gid is None:
            summary["identity_unresolved"] += 1
            continue
        reference_team = scores[clip_id.split("/")[-1]]["server"]
        pair = gt["player_definitions"][gid]["team"]
        member_ids = sorted(
            key
            for key, info in gt["player_definitions"].items()
            if info["team"] == pair
        )
        key = json.dumps(member_ids, separators=(",", ":"))
        summary[
            "agree" if scoring_teams.get(key) == reference_team else "disagree"
        ] += 1
    return counts


def measure(export, report, gt, project, truth, hitter_labels):
    clips = {row["id"]: row for row in export["clips"]}
    by_clip = {row["clip_id"]: row for row in report["clips"]}
    by_split = defaultdict(Counter)
    for clip in by_clip.values():
        stats = by_split[clip["split"]]
        stats.update(
            clips=1,
            frames=clip["frames"],
            paired_frames=clip["paired_frames"],
            held_frames=clip["frames"] - clip["paired_frames"],
            clips_with_pairs=int(clip["paired_frames"] > 0),
        )
    scored_teams = report["scoring_teams"]
    assignments = defaultdict(dict)
    for row in export["team_pair_assignments"]:
        if row["pair_key"] is None:
            continue
        clip_id = clips[row["clip_id"]]["clip_id"]
        side = row["court_side"]
        members = tuple(row["evidence_json"]["global_player_ids"])
        correct = truth[clip_id][side] == members
        stats = by_split[by_clip[clip_id]["split"]]
        stats["pair_side_intervals"] += 1
        stats[
            "correct_pair_side_intervals" if correct else "wrong_pair_side_intervals"
        ] += 1
        if not correct:
            by_clip[clip_id].setdefault("wrong_pair_side_intervals", []).append(
                {
                    "side": side,
                    "start": row["start_frame"],
                    "end": row["end_frame"],
                    "members": members,
                }
            )
        assignments[(clip_id, side)][row["start_frame"]] = [
            row["pair_key"],
            row["scoring_team"],
        ]

    server_checks = independent_servers(
        export, gt, project, scored_teams, hitter_labels
    )
    scores = {row["name"]: row["score"] for row in project["clips"]}
    anchors = Counter()
    for row in report["anchors"]:
        clip_id = row["clip_id"]
        anchor = truth[clip_id][row["serve_court_side"]]
        score = scores[clip_id.split("/")[-1]]
        match = (
            tuple(row["serving_members"]) == anchor
            and row["server_team"] == score["server"]
        )
        anchors["agree" if match else "disagree"] += 1
        if row["hitter_global_id"] is not None:
            anchors["with_s2_hitter"] += 1
        if row["conflict"]:
            anchors["conflict"] += 1

    boundaries = {}
    ordered = sorted(by_clip)
    for previous, boundary in pairwise(ordered):
        if not gt["clips"][boundary.split("/")[-1]]["is_end_change_boundary"]:
            continue
        ok = True
        for side in (-1, 1):
            old = assignments[previous, side]
            new = assignments[boundary, -side]
            ok = ok and bool(old and new and old[max(old)] == new[min(new)])
        boundaries[boundary] = {
            "previous_clip": previous,
            "same_pair_and_team_on_opposite_side": ok,
        }

    diagnostics = {}
    for field in (
        "pair_unresolved_frames",
        "anchor_holds",
        "serve_unknown_numbers",
        "serve_unknown_replays",
        "serve_unknown_results",
    ):
        joined = Counter()
        for row in by_clip.values():
            joined.update(row[field])
        diagnostics[field] = joined
    attempts = export["serve_attempts"]
    shots = export["shot_attributions"]
    return {
        "splits": by_split,
        "anchors": anchors,
        "independent_visual_serve_checks": server_checks,
        "scoring_teams": scored_teams,
        "court_changes": boundaries,
        "counts": {
            key: len(export[key])
            for key in (
                "player_identity_maps",
                "team_pair_assignments",
                "serve_attempts",
                "shot_attributions",
            )
        },
        "attempts": {
            "serve_number": Counter(str(row["serve_number"]) for row in attempts),
            "result": Counter(row["result"] for row in attempts),
            "explicit_double_fault_points": sum(
                values == {1, 2} for values in _fault_numbers(attempts).values()
            ),
        },
        "shots": {
            field: Counter(row[field] or "available" for row in shots)
            for field in (
                "identity_missing_reason",
                "pair_missing_reason",
                "scoring_team_missing_reason",
            )
        },
        "diagnostics": diagnostics,
        "clips": list(by_clip.values()),
    }


def _fault_numbers(attempts):
    faults = defaultdict(set)
    for attempt in attempts:
        if attempt["result"] == "fault":
            faults[attempt["point_id"]].add(attempt["serve_number"])
    return faults


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("v5-root", "projects", "export", "report"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    manifest = read_json(args.v5_root / "manifest.json", MANIFEST_SHA)
    projects = read_json(args.projects, PROJECTS_SHA)["projects"]["video_000"]
    gt_path = GT_ROOT / "gt_cross_clip.json"
    gt = read_json(gt_path)
    report = read_json(args.report)
    export = read_json(args.export)
    assert report["manifest_sha256"] == MANIFEST_SHA
    assert export["ingest_runs"][0]["projects_json_sha256"] == PROJECTS_SHA
    hitter_path = HITTER_ROOT / "visual_ground_truth.csv"
    with hitter_path.open(encoding="utf-8", newline="") as handle:
        hitter_labels = list(csv.DictReader(handle))
    truth = truth_by_side(gt)
    output = {
        "input_sha256": {
            "v4_manifest": export["ingest_runs"][0]["v4_manifest_sha256"],
            "v5_manifest": MANIFEST_SHA,
            "projects_json": PROJECTS_SHA,
            "identity_links": report["links_sha256"],
            "cross_clip_visual_gt": sha256(gt_path.read_bytes()).hexdigest(),
            "hitter_visual_gt": sha256(hitter_path.read_bytes()).hexdigest(),
        },
        "threshold_sweep_train_val": compare_dev(args.v5_root, manifest, truth),
        "all_clips": measure(export, report, gt, projects, truth, hitter_labels),
    }
    print(json.dumps(output, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
