"""Replay the production linker on the release's tracked detector rows."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.tennis_scene.player_identity.frozen_release import tracked_release_descriptors

from src.tennis_scene.analytics.point_outcome.inputs import read_unlabeled_observations
from src.tennis_scene.player_identity.export import write_identity_outputs
from src.tennis_scene.player_identity.linking import ClipDescriptors, link_players
from src.tennis_scene.player_identity.linking_config import PlayerIdentityLinkingConfig
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import write_json_atomic


def descriptors(
    root: Path, tracking_root: Path, row: dict[str, Any]
) -> tuple[ClipDescriptors, dict[str, Any]]:
    observations = read_unlabeled_observations(root, row, extra_columns=("human_kp_vis",))
    return tracked_release_descriptors(
        root, tracking_root, row, observations.arrays["player_track_ids"],
        observations.arrays["human_kp_vis"],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("release", type=Path)
    parser.add_argument("manifest_sha256")
    parser.add_argument("tracking_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    release = read_pinned_json(args.release / "manifest.json", args.manifest_sha256)
    config = PlayerIdentityLinkingConfig.preset("match_default")
    inputs, evidence = zip(
        *(
            descriptors(args.release, args.tracking_root, row)
            for row in release["clips"]
        ),
        strict=True,
    )
    scope = f"meiji_4cam/{inputs[0].clip_id.split('/')[0]}"
    result = link_players(inputs, config, identity_scope=scope)
    args.output.mkdir(parents=True, exist_ok=False)
    pins = write_identity_outputs(
        args.output, result, config, base_manifest_sha256=args.manifest_sha256
    )
    write_json_atomic(
        args.output / "tracking-inputs.json",
        {
            "manifest_sha256": args.manifest_sha256,
            "links_sha256": pins.links_sha256,
            "gallery_sha256": pins.gallery_sha256,
            "inputs": list(evidence),
        },
    )
    print(pins.links_sha256)


if __name__ == "__main__":
    main()
