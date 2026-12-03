"""Audit the fixed inputs and rebind the C5 visual hitter reference to V6 tracks."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict, fields, replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.hitter_eval.evaluation import (
    VisualLabel,
    read_visual_labels,
)
from src.tennis_scene.analytics.identity.benchmark import IdentityBenchmark
from src.tennis_scene.analytics.identity.pairs import identity_spans
from src.tennis_scene.meiji_v6.release import verify_ball_events
from src.tennis_scene.schema import SceneResult


def rebind(
    label: VisualLabel, old: SceneResult, new: SceneResult
) -> tuple[VisualLabel, str]:
    if label.gt_local_player_id is None:
        return label, "visually_unidentifiable"
    index = label.gt_local_player_index
    assert (
        index is not None
        and old.player_track_ids is not None
        and new.player_track_ids is not None
    )
    assert old.player_frame_global_id_index is not None
    assert new.player_frame_global_id_index is not None
    if int(old.player_track_ids[index]) != label.gt_local_player_id:
        raise ValueError(f"C5 visual label disagrees with the V5 track at {label.key}")
    slot = int(old.player_frame_global_id_index[index, label.frame])
    matches = np.flatnonzero(new.player_frame_global_id_index[:, label.frame] == slot)
    if slot < 0 or len(matches) != 1:
        reason = (
            "v5_frame_identity_unresolved" if slot < 0 else "no_unique_v6_frame_track"
        )
        return replace(
            label,
            gt_local_player_id=None,
            gt_local_player_index=None,
            visibility_status="unidentifiable",
            audit_note=f"{label.audit_note} V6 track held ({reason}).",
        ), reason
    new_index = int(matches[0])
    track = int(new.player_track_ids[new_index])
    if (track, new_index) == (label.gt_local_player_id, index):
        return label, "unchanged"
    return replace(
        label, gt_local_player_id=track, gt_local_player_index=new_index
    ), "remapped"


def run(args: argparse.Namespace) -> None:
    old = IdentityBenchmark.load(args.v5_root, args.v5_sha)
    new = IdentityBenchmark.load(args.v6_root, args.v6_sha)
    if (
        old.clips.keys() != new.clips.keys()
        or old.sidecars.links["identity_registry_sha256"]
        != new.sidecars.links["identity_registry_sha256"]
        or {old.sidecars.links["source"], new.sidecars.links["source"]}
        != {"annotation"}
    ):
        raise ValueError(
            "V5 and V6 must share the annotated clip inventory and identity registry"
        )
    labels, label_sha = read_visual_labels(
        args.hitter_reference,
        {key: clip.split for key, clip in old.clips.items()},
    )
    if label_sha != args.hitter_sha:
        raise ValueError("C5 hitter reference SHA-256 mismatch")
    by_clip: dict[str, list[VisualLabel]] = defaultdict(list)
    for label in labels.values():
        by_clip[label.clip_id].append(label)
    remapped, changed, gaps = [], [], []
    parity: Counter[str] = Counter()
    statuses: dict[str, Counter[str]] = defaultdict(Counter)
    for name in sorted(new.clips):
        before, after = old.clips[name], new.clips[name]
        if (
            before.split,
            before.frames,
            before.fps,
            before.source_start_s,
            before.source_end_s,
            before.annotation_sha256,
        ) != (
            after.split,
            after.frames,
            after.fps,
            after.source_start_s,
            after.source_end_s,
            after.annotation_sha256,
        ):
            raise ValueError(
                f"V5 and V6 have different annotation or timeline pins for {name}"
            )
        old_events = before.component.read_json()["payload"]["event_evidence"]
        new_events = after.component.read_json()["payload"]["event_evidence"]
        same = verify_ball_events(
            name, before.scene.path, after.scene.path, old_events, new_events
        )
        parity.update(
            ball_arrays=len(same["ball_npy_sha256"]),
            adopted_events=same["events"],
            excluded_events=len(new_events["excluded_events"]),
        )
        with np.load(after.scene.path, allow_pickle=False) as archive:
            placed = archive["player_smpl_valid"]
            missing = int(
                np.count_nonzero(placed & (archive["player_frame_global_id_index"] < 0))
            )
        if not missing and name not in by_clip:
            continue
        v6_scene, signatures = after.read_scene(new.sidecars)
        if missing:
            totals = 0
            for span in identity_spans(v6_scene):
                if span.global_id is None:
                    count = int(placed[span.local_index, span.start : span.end].sum())
                    totals += count
                    gaps.append(
                        {
                            "clip_id": name,
                            "track_id": span.track_id,
                            "start": span.start,
                            "end_exclusive": span.end,
                            "placed_frames": count,
                            "status": span.evidence["identity_status"],
                            "reason": span.evidence["reason"],
                        }
                    )
            if totals != missing:
                raise ValueError(
                    f"V6 identity spans do not cover all placed, unassigned rows in {name}"
                )
        if name not in by_clip:
            continue
        v5_scene, _ = before.read_scene(old.sidecars)
        events = {
            (event, frame, subtype) for event, frame, _, subtype, *_ in signatures
        }
        for label in by_clip[name]:
            if (label.source_event_id, label.frame, label.subtype) not in events:
                raise ValueError(
                    f"V6 annotation disagrees with the visual shot at {label.key}"
                )
            result, status = rebind(label, v5_scene, v6_scene)
            remapped.append(result)
            statuses[label.split][status] += 1
            if result != label:
                changed.append(
                    {
                        "clip_id": name,
                        "event": label.source_event_id,
                        "frame": label.frame,
                        "split": label.split,
                        "v5_local_id": label.gt_local_player_id,
                        "v5_local_index": label.gt_local_player_index,
                        "v6_local_id": result.gt_local_player_id,
                        "v6_local_index": result.gt_local_player_index,
                        "status": status,
                    }
                )
    hitter = args.out / "hitter-reference-v6.csv"
    with hitter.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file, [field.name for field in fields(VisualLabel)], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(asdict(label) for label in remapped)
    (args.out / "v6-input-audit.json").write_text(
        json.dumps(
            {
                "clip_count": len(new.clips),
                "identical_ball_and_event_inputs": parity,
                "v5_manifest_sha256": old.manifest_sha256,
                "v6_manifest_sha256": new.manifest_sha256,
                "v6_annotation_links_sha256": new.sidecars.links_sha256,
                "v5_hitter_reference_sha256": label_sha,
                "v6_hitter_reference_sha256": sha256(hitter.read_bytes()).hexdigest(),
                "hitter_reference_by_split": statuses,
                "hitter_reference_changes": changed,
                "placed_frames_without_gt_id": sum(
                    row["placed_frames"] for row in gaps
                ),
                "placed_gt_identity_gaps": gaps,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("v5-root", "v6-root", "hitter-reference", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    for arg in ("v5-sha", "v6-sha", "hitter-sha"):
        parser.add_argument(f"--{arg}", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
