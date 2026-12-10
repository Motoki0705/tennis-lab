"""Verify and publish the split and visual identity reference for match_001."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
from tempfile import TemporaryDirectory
import argparse
import json

from src.tennis_scene.evaluation.match import (
    MatchEvaluationSplits,
    PlayerIdentityReference,
    read_match_splits,
    read_player_identity_reference,
)
from src.tennis_scene.match_layout import MatchLayout, match_lock


def read_json(path: Path, *, expected: str | None = None) -> dict:
    raw = path.read_bytes()
    if expected is not None and sha256(raw).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch at {path.name}")
    return json.loads(raw)


def migrate(layout: MatchLayout, release: Path, *, publish: bool, check_match: bool, staging: Path | None) -> None:
    manifest_path = release / "manifest.json"
    manifest = read_json(manifest_path, expected="24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955")
    pins = manifest["player_identities"]["tracking_annotation"]
    reference = read_json(release / pins["path"], expected=pins["sha256"])
    clip_names = {row["clip_id"]: row["clip_id"].split("/")[1] for row in manifest["clips"]}
    partitions = {role: [clip_names[key] for key in manifest["splits"][role]["clip_ids"]]
                  for role in ("train", "val", "test")}
    if {role: len(keys) for role, keys in partitions.items()} != {"train": 47, "val": 11, "test": 11}:
        raise ValueError("Unexpected split counts")
    if len(clip_names) != 69 or set(clip_names.values()) != set(reference["clips"]) or reference["source"] != "annotation":
        raise ValueError("Expected the complete independent identity annotations")
    clips = {}
    for row in manifest["clips"]:
        name = clip_names[row["clip_id"]]
        truth = reference["clips"][name]
        clip = read_json(layout.clip_json(name))
        if ((truth["clip_id"], truth["num_frames"], truth["tracking_artifact_id"], truth["tracking_sha256"])
            != (row["clip_id"], row["frames"], row["tracking"]["artifact_id"], row["tracking"]["sha256"])
            or [player["player_track_id"] for player in truth["per_player"]] != row["players"]["track_ids"]
            or (clip["clip_id"], clip["num_frames"], clip["fps"])
            != (layout.clip_id(name), row["frames"], row["fps"])):
            raise ValueError(f"Identity truth or clip timeline disagrees with the release at {name}")
        clips[name] = {key: value for key, value in truth.items() if key != "clip_id"}

    splits = MatchEvaluationSplits.model_validate(
        {"schema_version": 1, "match_id": layout.match_id, "splits": partitions}
    )
    identity = PlayerIdentityReference.model_validate({
        "schema_version": 1, "match_id": layout.match_id, "source": reference["source"],
        "method": reference["method"], "registry_ids": reference["registry_ids"],
        "source_annotation_sha256": pins["sha256"], "visual_review_sha256": reference["visual_review_sha256"],
        "clips": clips,
    })
    if staging is not None and staging.resolve().is_relative_to(layout.root.resolve()):
        raise ValueError("Choose a staging directory outside the match")
    with TemporaryDirectory(prefix="tennis-match-evaluation-", dir=staging) as directory:
        stage = MatchLayout(Path(directory) / layout.match_id)
        stage.evaluation_dir.mkdir(parents=True)
        for name in layout.clip_names():
            stage.clip_dir(name).mkdir(parents=True)
        stage.evaluation_splits_json.write_bytes(splits.canonical_bytes() + b"\n")
        stage.evaluation_player_identity_json.write_bytes(identity.canonical_bytes() + b"\n")
        loaded_splits, split_digest = read_match_splits(stage)
        loaded_identity = read_player_identity_reference(stage)
        if loaded_splits.model_dump() != partitions or loaded_identity.model_dump()["clips"] != clips:
            raise ValueError("Split or identity data changed through serialization")
        identity_digest = sha256(stage.evaluation_player_identity_json.read_bytes()).hexdigest()
        if check_match:
            with match_lock(layout, exclusive=False):
                for path in (layout.evaluation_splits_json, layout.evaluation_player_identity_json):
                    layout.relative(path)
                    if path.read_bytes() != (stage.evaluation_dir / path.name).read_bytes():
                        raise ValueError(f"Installed evaluation data differs: {path.name}")
        if publish:
            with match_lock(layout):
                if layout.evaluation_dir.exists() or layout.evaluation_dir.is_symlink():
                    raise FileExistsError("The match already has an evaluation directory")
                if stage.evaluation_dir.stat().st_dev != layout.root.stat().st_dev:
                    raise ValueError("Staging and match must be on the same filesystem for atomic publication")
                stage.evaluation_dir.rename(layout.evaluation_dir)
        print(json.dumps({
            "published": publish,
            "installed_checked": check_match,
            "clips": len(clips),
            "splits": {role: len(keys) for role, keys in partitions.items()},
            "identity_rows": dict(Counter(row["status"] for value in clips.values() for row in value["per_player"])),
            "mismatches": 0,
            "manifest_sha256": sha256(manifest_path.read_bytes()).hexdigest(),
            "splits_sha256": split_digest,
            "player_identity_sha256": identity_digest,
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--staging-directory", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--publish", action="store_true")
    mode.add_argument("--check-match", action="store_true")
    args = parser.parse_args()
    migrate(
        MatchLayout(args.match), args.release, publish=args.publish,
        check_match=args.check_match, staging=args.staging_directory,
    )
