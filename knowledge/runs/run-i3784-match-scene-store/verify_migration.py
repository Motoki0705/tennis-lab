"""Read each migrated scene via the normal API and check automatic identity arrays."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))

from src.tennis_scene.archive import load_scene_result  # noqa: E402
from src.tennis_scene.match_manifest import read_match_inventory  # noqa: E402
from src.tennis_scene.pipeline.provenance.artifacts import document_digest  # noqa: E402
from src.tennis_scene.player_identity.sidecars import read_match_identity_sidecars  # noqa: E402

LEGACY_TEXT = re.compile(r"\b(?:meiji_4cam|multiview-v\d+|video_000)\b|(?:^|\s)/(?:home|mnt|media|tmp|opt)/|^[A-Za-z]:[\\/]")


def check_text(value, file: str):
    if isinstance(value, str):
        if LEGACY_TEXT.search(value):
            raise ValueError(f"Legacy name or absolute path in {file}")
    elif isinstance(value, dict):
        for key, item in value.items():
            check_text(key, file)
            check_text(item, file)
    elif isinstance(value, list):
        for item in value:
            check_text(item, file)


def verify(match: Path, migration: Path, scores_path: Path) -> dict:
    inventory = read_match_inventory(match)
    links = read_match_identity_sidecars(inventory)
    receipt = json.loads(migration.read_bytes())
    source_scores = json.loads(scores_path.read_bytes())["clips"]
    scores = {
        inventory.layout.clip_id(key.split("/")[1]): rows
        for key, rows in source_scores.items()
    }
    if (
        not receipt["applied"] or receipt["clips"].keys() != inventory.clips.keys()
        or scores.keys() != inventory.clips.keys()
        or document_digest(scores) != links.links["decision_scores_sha256"]
    ):
        raise ValueError("Scene inventory and migration proof disagree")
    identical = Counter()
    identity_rows = 0
    for clip_id, proof in receipt["clips"].items():
        name = inventory.layout.clip_name(clip_id)
        scene = load_scene_result(inventory.layout.clip_scene_dir(name))
        links.validate_scene(clip_id, scene)
        rows = scores[clip_id]
        ids = [row["track_id"] for row in rows]
        if not np.array_equal(scene.player_track_ids, ids):
            raise ValueError(f"{clip_id}: track IDs differ from the pinned decision scores")
        for field in ("score", "margin"):
            values = np.asarray([row[field] for row in rows], dtype=np.float32)
            if not np.array_equal(getattr(scene, "player_identity_" + field), values):
                raise ValueError(f"{clip_id}: automatic {field} array differs from its sidecar")
        identity_rows += len(rows)
        for member, hashes in proof["arrays"].items():
            if hashes["published_sha256"] != hashes["relocated_sha256"]:
                raise ValueError(f"{clip_id}: non-identity member differs: {member}")
            identical[member] += 1
    documents = 0
    for name in inventory.checksums:
        path = Path(name)
        if "scene" in path.parts and path.suffix in (".json", ".yaml"):
            check_text(inventory.read_json(inventory.layout.root / path), name)
            documents += 1
    return {
        "clips_loaded": len(inventory.clips), "non_identity_arrays": sum(identical.values()),
        "identical_by_array": dict(identical), "automatic_identity_rows": identity_rows,
        "portable_scene_documents": documents,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("match", type=Path)
    parser.add_argument("migration_receipt", type=Path)
    parser.add_argument("identity_scores", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.match, args.migration_receipt, args.identity_scores), sort_keys=True))
