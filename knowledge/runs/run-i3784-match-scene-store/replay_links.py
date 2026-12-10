"""Recover numeric scores for the existing automatic links from cached features."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from src.tennis_scene.multiview_tracking.schema import PoseTracks
from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec, restore_type
from src.tennis_scene.pipeline.storage.scene_index import read_component_descriptor
from src.tennis_scene.player_identity.export import identity_link_settings
from src.tennis_scene.player_identity.frozen_release import tracked_observation_descriptors
from src.tennis_scene.player_identity.linking import link_players
from src.tennis_scene.player_identity.linking_config import PlayerIdentityLinkingConfig
from src.tennis_scene.player_identity.remap_tracking import SelectedTrackRows
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.io import write_json_atomic


def read_pinned(path: Path, expected: str) -> dict:
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch: {path.name}")
    return json.loads(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--automatic-links", type=Path, required=True)
    parser.add_argument("--links-sha256", required=True)
    parser.add_argument("--observations", type=Path, required=True, help="Source videos directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = read_pinned(args.release / "manifest.json", args.manifest_sha256)
    links = read_pinned(args.automatic_links / "player_identity_links.json", args.links_sha256)
    receipt = read_pinned(args.automatic_links / "auto_link_inputs.json", links["identity_inputs_sha256"])
    config = PlayerIdentityLinkingConfig.preset("match_default")
    if links["settings"] != identity_link_settings(config):
        raise ValueError("Saved settings differ from the selected linker")
    features = []
    for row in manifest["clips"]:
        clip_id = row["clip_id"]
        video, name = clip_id.split("/")
        info = receipt["clips"][clip_id]
        index_path = args.release / row["scene"]["path"]
        index = read_pinned(index_path, row["scene"]["sha256"])
        source = restore_type(index["source"], ClipSource)
        tracking = row["tracking"]
        if (tracking["artifact_id"], tracking["sha256"]) != (
            info["tracking_artifact_id"], info["tracking_sha256"]
        ):
            raise ValueError(f"{name}: tracking reference differs from the automatic links")
        tracking_path = args.release / tracking["path"]
        data = read_pinned(tracking_path, tracking["sha256"])
        tracks = ArtifactCodec(PoseTracks).load(data["payload"], tracking_path.parent, data["arrays"])
        observation_path = args.observations / video / "clips" / name / "annotations/tennis_scene/scene.json"
        appearance = row["upstream"]["appearance"]
        observations = {**row["upstream"]["observations"], **appearance}
        preview = StoreReader(observation_path, document={**index, "artifacts": observations})
        observed, evidence = tracked_observation_descriptors(
            source,
            SelectedTrackRows.from_tracks(tracks),
            preview,
            row["upstream"]["observations"],
            start_sec=row["source_range"]["global_start_sec"],
            tracking_sha256=tracking["sha256"],
            visibility_threshold=info["visibility_threshold"],
        )
        if evidence != {key: info[key] for key in ("clip_id", "tracking_sha256", "cameras")}:
            raise ValueError(f"{name}: appearance observations differ from the automatic links")
        features.append(observed)
    result = link_players(
        features, config, identity_scope=links["identity_scope"], warmup_roster_size=len(links["registry_ids"])
    )
    digest = document_digest(result.links)
    if digest != links["decision_scores_sha256"] or result.anchor_clip_id != links["anchor_clip_id"]:
        raise ValueError(f"Decision score proof differs: {digest}")
    for row in links["links"]:
        decision = result.links[row["clip_id"]][row["local_player_index"]]
        if (decision.track_id, decision.global_player_id, decision.status, decision.reason) != (
            row["player_track_id"], row["global_player_id"], row["status"], row["reason"]
        ):
            raise ValueError(f"Link row disagreement: {row['clip_id']}")
    write_json_atomic(args.output, {
        "decision_scores_sha256": digest,
        "clips": {key: [asdict(value) for value in records] for key, records in result.links.items()},
    })
    print(json.dumps({"clips": len(result.links), "links": len(links["links"]), "decision_scores_sha256": digest}))


if __name__ == "__main__":
    main()
