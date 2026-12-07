"""Time video-wide identity linking with the 69 archived T2 tracks."""

from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path

import torch
from run import CONDITION, REPO, cpu_only, head, read_json, timed

from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef
from src.tennis_scene.player_identity.meiji_tracking_inputs import (
    load_meiji_tracking_clips,
)
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.io import json_value, write_json_atomic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("i2363", "v6-work", "v5", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    v6 = args.v6_work.resolve(strict=True)
    allowed = (REPO / "outputs").resolve(strict=True)
    if output == allowed or not output.is_relative_to(allowed):
        parser.error("Use a dedicated worktree output")
    if any(
        output.is_relative_to(path.resolve(strict=True))
        for path in (args.i2363, v6, args.v5)
    ):
        parser.error("Output overlaps an archived input")

    with cpu_only():
        revision = head()
        release = v6 / "release"
        tracking = v6 / "tracking"
        gt = read_json(release / "manifest.json")["player_identities"][
            "tracking_annotation"
        ]
        records = read_json(v6 / "place.json")["clips"]
        timing = {}
        clips = timed(
            timing,
            "load_video_inputs",
            load_meiji_tracking_clips,
            args.v5.resolve(strict=True),
            args.i2363.resolve(strict=True) / "i2363-all-v1/inputs/dataset/videos",
        )
        if len(records) != 69 or len(clips) != 69:
            raise ValueError("Video-wide linking requires all 69 original clips")

        def track_references() -> dict[str, ArtifactRef]:
            refs = {}
            for clip, record in records.items():
                old = record["track"]
                store = StoreReader(tracking / clip / "scene.json")
                ref = store.references["multiview_tracking"]
                if any(
                    ref[key] != old[key]
                    for key in ("artifact_id", "execution_key", "sha256")
                ):
                    raise ValueError(f"#3113 tracking receipt does not match {clip}")
                refs[clip] = ArtifactRef(**ref)
            return refs

        refs = timed(timing, "bind_tracking_refs", track_references)
        auto = timed(
            timing,
            "prepare_descriptors_and_link",
            import_module(
                "knowledge.runs.run-i3114-meiji-t2-identity-review.tracking_identity",
            ).build_tracking_auto_links,
            clips,
            tracking,
            refs,
            annotation=release / gt["path"],
            annotation_sha256=gt["sha256"],
            visual_review_sha256=gt["visual_review_sha256"],
        )
        output.mkdir(parents=True)
        digests = timed(
            timing,
            "write",
            auto.write,
            output,
            base_manifest_sha256=auto.inputs["tracking_sha256"],
        )
        write_json_atomic(
            output / "timing.json",
            {
                "head": revision,
                "main_commit": CONDITION["main_commit"],
                "cuda_visible_devices": "",
                "cuda_initialized": torch.cuda.is_initialized(),
                "threads": CONDITION["threads"],
                "clips": len(clips),
                "annotation_sha256": gt["sha256"],
                "tracking_sha256": auto.inputs["tracking_sha256"],
                "outputs": json_value(digests),
                "timing": timing,
            },
        )
        print(f"ID linking: {len(clips)} clips", flush=True)


if __name__ == "__main__":
    main()
