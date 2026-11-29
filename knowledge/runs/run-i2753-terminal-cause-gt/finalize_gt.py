"""Apply the owner's clip_008 ruling to the frozen Meiji V4 draft."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from build_draft import (
    CAUSES,
    DRAFT_NAME,
    OUT_DIR,
    Observation,
    build_point,
    read_observations,
    read_service_observations,
)
from gt_inputs import ROOT, read_inputs

DRAFT_SHA256 = "37a788d235ad2e79d8e93571288ed1524445bed681db44f4fcb22550dcac54c2"
FINAL_NAME = "terminal_cause_gt.v1.json"
CORRECTED_CLIP = "video_000/clip_008"
OWNER_OBSERVATION = Observation(
    cause="out_long",
    detail=None,
    undetermined=None,
    confidence="high",
    contact="e012",
    terminal="e013",
    cameras=("cam0", "cam1", "cam2"),
    frames=(522, 526, 530, 580, 582, 584, 586),
    observation=(
        "プロジェクト所有者の確認でバックハンドボレーはロング。cam1・2のf526付近で"
        "+1Y側のボレーを確認し、cam1のf582付近の第1バウンドを終端とした。"
        "AI下書きは影の中にあるベースライン際の着地をインと見誤った。"
    ),
    review_reason=None,
)


def freeze(path: Path, data: bytes) -> None:
    """Create the publication atomically, or verify the existing file bytes."""
    with TemporaryDirectory(dir=path.parent, prefix=".terminal-cause-gt-") as directory:
        candidate = Path(directory) / path.name
        candidate.write_bytes(data)
        try:
            path.hardlink_to(candidate)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(
                    f"Different bytes at the frozen path: {path}"
                ) from None


def make_final(data_root: Path) -> dict[str, Any]:
    out = data_root / OUT_DIR
    raw_draft = (out / DRAFT_NAME).read_bytes()
    if sha256(raw_draft).hexdigest() != DRAFT_SHA256:
        raise ValueError("Draft SHA-256 differs from the reviewed version")
    draft = json.loads(raw_draft)
    scored = read_inputs(data_root)
    if draft["inputs"] != {
        "v4_manifest_sha256": scored.release.manifest_sha256,
        "projects_sha256": scored.projects_sha256,
    }:
        raise ValueError("The V4 or score input differs from the reviewed draft")

    directory = out / "observations_v1"
    observations = read_observations(directory / "decisions.tsv")
    services = read_service_observations(directory / "serves.tsv")
    originals = {point["clip_id"]: point for point in draft["points"]}
    expected = {clip.v4.clip_id for clip in scored.clips}
    if (
        len(draft["points"]) != 69
        or originals.keys() != expected
        or observations.keys() != expected
        or not services.keys() <= expected
    ):
        raise ValueError("The clip inventory differs from the reviewed draft")

    final_points = []
    splits = {split: Counter[str]() for split in ("train", "val", "test")}
    for clip in sorted(scored.clips, key=lambda item: item.v4.clip_id):
        clip_id = clip.v4.clip_id
        point = originals[clip_id]
        observed_serves = services.get(clip_id, {})
        regenerated = build_point(
            clip, observations[clip_id], observed_serves, "gpt-6.2-sol"
        )
        if regenerated != point:
            raise ValueError(
                f"{clip_id}: draft references disagree with the pinned inputs"
            )
        if clip_id == CORRECTED_CLIP:
            last_contact, first_bounce = [
                event for event in clip.v4.events if event.in_point
            ][-2:]
            if (
                last_contact.source_event_id,
                last_contact.subtype,
                last_contact.frame,
            ) != ("e012", "volley_backhand", 526) or (
                first_bounce.source_event_id,
                first_bounce.kind,
                first_bounce.frame,
            ) != ("e013", "bounce", 582):
                raise ValueError(
                    "The reviewed volley and its first bounce differ from V4"
                )
            corrected = build_point(
                clip, OWNER_OBSERVATION, observed_serves, "gpt-6.2-sol"
            )
            for key in (
                "winner_team",
                "winner_side",
                "point_key",
                "match_point_key",
                "serve_attempts",
            ):
                if corrected[key] != point[key]:
                    raise ValueError(f"Owner correction changed the pinned {key}")
            point = {
                **corrected,
                "provenance": "human_corrected",
                "reviewer": "human:owner",
            }
        if point["winner_consistency"] != "consistent":
            raise ValueError(f"{clip_id}: cause and recorded winner still disagree")
        final_points.append(point)
        splits[clip.v4.split][point["terminal_cause"]] += 1

    document = {**draft, "points": final_points}
    data = (
        json.dumps(document, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    ).encode()
    path = out / FINAL_NAME
    freeze(path, data)
    return {
        "path": (OUT_DIR / FINAL_NAME).as_posix(),
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "points": len(final_points),
        "inputs": draft["inputs"],
        "by_split": {
            split: {cause: counts[cause] for cause in CAUSES}
            for split, counts in splits.items()
        },
        "confidence": dict(Counter(p["confidence"] for p in final_points)),
        "provenance": dict(Counter(p["provenance"] for p in final_points)),
        "with_terminal_frame": sum(
            p["terminal_frame"] is not None for p in final_points
        ),
        "winner_conflicts": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    print(
        json.dumps(make_final(args.data_root.resolve()), ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
