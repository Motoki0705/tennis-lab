"""Assemble a candidate containing only the scene generations reached by the standard readers."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from time import monotonic
from typing import Any
from unittest.mock import patch

from transfer import FileHashes, inventory_delta

from src.tennis_scene.analytics.ingest.match_reader import read_annotated_match
from src.tennis_scene.match_layout import match_lock
from src.tennis_scene.match_manifest import MatchInventory, generate_match_manifest, read_match_inventory, verify_match_manifest
from src.tennis_scene.pipeline.provenance.source_identity import source_commit
from src.tennis_scene.pipeline.storage import scene_index
from src.utils.io import write_json_atomic

GENERATIONS = ("components", "configs", "exports")
WRITE_LIMIT = 1_000_000_000


def orphaned_generations(inventory: MatchInventory) -> set[str]:
    """Observe the descriptor and array paths used by the native lineage validator."""
    layout = inventory.layout
    visited: set[Path] = set()

    class VisitedChecksums(dict[Path, str]):
        def get(self, path: Path, default: Any = None) -> Any:
            visited.add(path)
            return super().get(path, default)

    checksums = VisitedChecksums({layout.root / name: digest for name, digest in inventory.checksums.items()})
    read_descriptor = scene_index.read_component_descriptor

    def visit_descriptor(root: Path, reference: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        path = (root / reference["path"]).resolve()
        if checksums.get(path) != reference["sha256"]:
            raise ValueError(f"Component reference does not match the inventory: {layout.relative(path)}")
        return read_descriptor(root, reference, **kwargs)

    declared: set[Path] = set()
    with patch.object(scene_index, "read_component_descriptor", visit_descriptor):
        for clip_id, row in inventory.clips.items():
            root, index = inventory.scene_index(clip_id)
            resolved = scene_index.resolve_indexed_scene(index, root, file_checksums=checksums)
            # Also include indexed components which are not direct dependencies of the export.
            scene_index.assert_current_component_lineage(index, root, index["artifacts"], file_checksums=checksums)
            marker = inventory.read_json(root / "annotation.json")
            config = root / marker["pipeline_config"]
            if (resolved.relative_to(root).as_posix() != marker["scene_result"]
                    or not config.resolve().is_relative_to(root / "configs")
                    or inventory.reference(config) != row["config"]):
                raise ValueError(f"The completion marker does not match the scene inventory: {clip_id}")
            visited.add(config)
            for name in GENERATIONS:
                for path in (root / name).rglob("*"):
                    if path.is_symlink() or not (path.is_file() or path.is_dir()):
                        raise ValueError(f"Expected a physical generation path: {layout.relative(path)}")
                    if path.is_file():
                        declared.add(path)
    return {path.relative_to(layout.root).as_posix() for path in declared - visited}


def active_paths(inventory: MatchInventory, clip_id: str) -> dict[str, dict[str, str]]:
    layout = inventory.layout
    root, index = inventory.scene_index(clip_id)
    export = index["exports"]["scene"]["files"]
    component = index["artifacts"]["event_detection"]
    return {
        "annotation": inventory.reference(layout.ball_events_json(layout.clip_name(clip_id))),
        "event_component": inventory.reference(root / component["path"]),
        "pipeline_config": inventory.clips[clip_id]["config"],
        "scene_metadata": inventory.reference(root / export["metadata"]["path"]),
        "scene_archive": inventory.reference(root / export["scene"]["path"]),
    }


def identity(path: Path) -> tuple[int, int]:
    info = path.stat()
    return info.st_dev, info.st_ino


def retirement_plan(original: MatchInventory, prior: MatchInventory) -> dict[str, Any]:
    already_orphaned = orphaned_generations(original)
    if already_orphaned:
        raise ValueError(f"Source generations already lack an active reference: {sorted(already_orphaned)}")
    obsolete = orphaned_generations(prior)
    expected = set()
    clip_provenance = {}
    for clip_id in original.clips:
        old, new = (active_paths(inventory, clip_id) for inventory in (original, prior))
        if old["scene_archive"]["sha256"] != new["scene_archive"]["sha256"]:
            raise ValueError(f"The new generation has a different archive: {clip_id}")
        event_path = original.layout.root / old["event_component"]["path"]
        descriptor = original.read_json(event_path)
        names = {original.layout.relative(event_path.parent / name) for name in descriptor["arrays"]}
        roles = ("event_component", "pipeline_config", "scene_metadata", "scene_archive")
        if any(old[role]["path"] == new[role]["path"] for role in roles):
            raise ValueError(f"The old generation still has an adopted path: {clip_id}")
        names.update(old[role]["path"] for role in roles)
        if any(original.checksums[name] != prior.checksums.get(name) for name in names):
            raise ValueError(f"A previous generation differs from its source: {clip_id}")
        provenance = descriptor["payload"]["metadata"]["ball_events"]["provenance"]
        clip_provenance[clip_id] = {
            "before": old, "after": new, "remove": names,
            "previous_annotation_hashes": {key: value for key, value in provenance.items() if key.endswith("_sha256")},
        }
        expected.update(names)
    if obsolete != expected:
        raise ValueError(f"Unattributed generation paths: {sorted(obsolete ^ expected)}")
    return clip_provenance


def inventory_with_sums(inventory: MatchInventory) -> dict[str, str]:
    return {**inventory.checksums, "SHA256SUMS": inventory.checksums_sha256}


def rebuild(
    original: MatchInventory, prior: MatchInventory, starting_receipt: dict[str, Any], folder: Path,
    clip_provenance: dict[str, Any], estimate: int,
) -> dict[str, Any]:
    started = monotonic()
    source = original.layout.root
    previous = prior.layout.root
    root = folder / original.layout.match_id
    if (folder.exists() or any(folder.is_relative_to(path) or path.is_relative_to(folder) for path in (source, previous))
            or not identity(source)[0] == identity(previous)[0] == identity(folder.parent)[0]):
        raise ValueError("Use a fresh output directory outside both inputs on the same filesystem")
    obsolete = {name for clip in clip_provenance.values() for name in clip["remove"]}
    active_sums = {name: digest for name, digest in prior.checksums.items() if name not in obsolete}
    retained_inodes = set()
    folder.mkdir(mode=0o700)
    for name in active_sums:
        path = previous / name
        prior.layout.relative(path)
        if path.is_symlink() or not path.is_file() or Path(name).name.endswith(".lock"):
            raise ValueError(f"Expected a regular inventoried input: {name}")
        if name != "manifest.json":
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.hardlink_to(path)
            retained_inodes.add(identity(target))

    generated = generate_match_manifest(root)
    verified = verify_match_manifest(root)
    current = read_match_inventory(root, manifest_sha256=prior.manifest_sha256)
    if generated != verified or current.checksums != active_sums or (root / "manifest.json").read_bytes() != (
        previous / "manifest.json"
    ).read_bytes():
        raise ValueError("The new match differs from the previous candidate outside the retired paths")
    if orphaned_generations(current) or next(root.rglob("*.lock"), None) is not None:
        raise ValueError("The assembled candidate contains an orphaned generation or a runtime lock")
    annotated = read_annotated_match(root, manifest_sha256=current.manifest_sha256)
    if len(annotated.clips) != 69:
        raise ValueError("Expected 69 readable annotated clips")

    changes = inventory_delta(inventory_with_sums(original), inventory_with_sums(current))
    if {name for name, (_, after) in changes.items() if after is None} != obsolete:
        raise ValueError("The application plan differs from the retirement plan")
    hash_file = FileHashes()
    with match_lock(original.layout, exclusive=False):
        for name, (before, _) in changes.items():
            if hash_file(source / name) != before:
                raise ValueError(f"The source path differs from its application precondition: {name}")

    kinds: Counter[str] = Counter()
    logical_bytes = 0
    retained = 0
    for clip in clip_provenance.values():
        groups: dict[str, dict[str, list[Any]]] = {}
        for name in sorted(clip.pop("remove")):
            path = source / name
            size = path.stat().st_size
            shared = identity(path) in retained_inodes
            if path.suffix in {".npy", ".npz"} and not shared:
                raise ValueError(f"Retiring the path would drop an unreused array: {name}")
            relative = Path(name)
            groups.setdefault(relative.parent.as_posix(), {})[relative.name] = [size, shared]
            kinds[path.suffix] += 1
            logical_bytes += size
            retained += int(shared)
        clip["removed_files"] = groups

    proof = {
        "old_checksums_sha256": prior.checksums_sha256,
        "old_inventory_files": len(prior.checksums),
        "result_inventory_files": len(current.checksums),
        "baseline_inventory_files": len(original.checksums),
        "paths_removed": len(obsolete), "removed_by_suffix": dict(kinds),
        "logical_bytes_removed": logical_bytes, "removed_paths_reused_by_inode": retained,
        "runtime_locks_excluded": sum(1 for _ in previous.rglob("*.lock")),
        "runtime_locks_in_candidate": 0, "runtime_locks_in_plan": 0,
        "source_paths_rechecked": sum(before is not None for before, _ in changes.values()),
        "byte_identical_paths_reused_from_previous_candidate": len(current.checksums),
        "write_bytes_upper_bound": estimate,
        "new_inventory_bytes": (root / "manifest.json").stat().st_size + (root / "SHA256SUMS").stat().st_size,
        "clips": clip_provenance,
    }
    receipt = {
        **starting_receipt,
        "candidate": {"manifest_sha256": current.manifest_sha256, "checksums_sha256": current.checksums_sha256},
        "candidate_verify": verified, "standard_clip_reads": len(annotated.clips), "files": changes,
        "retirements": {key: value for key, value in proof.items() if key != "clips"},
        "seconds": round(monotonic() - started, 3),
    }
    write_json_atomic(folder / "retirements.json", proof)
    write_json_atomic(folder / "receipt.json", receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--estimate", action="store_true")
    args = parser.parse_args()
    if not args.estimate and args.output is None:
        parser.error("rebuilding requires --output")
    receipt = json.loads((args.previous / "receipt.json").read_bytes())
    if receipt["source_head"] != source_commit():
        raise ValueError("Use the source checkout that built the previous candidate")
    original = read_match_inventory(args.match, manifest_sha256=receipt["baseline"]["manifest_sha256"])
    prior = read_match_inventory(args.previous / original.layout.match_id,
                                 manifest_sha256=receipt["candidate"]["manifest_sha256"])
    if (original.checksums_sha256 != receipt["baseline"]["checksums_sha256"]
            or prior.checksums_sha256 != receipt["candidate"]["checksums_sha256"]
            or inventory_delta(inventory_with_sums(original), inventory_with_sums(prior)) != receipt["files"]):
        raise ValueError("The source and previous candidate disagree with the verified receipt")
    plan = retirement_plan(original, prior)
    count = sum(len(clip["remove"]) for clip in plan.values())
    estimate = 4096 * (len(prior.checksums) + 1024) + 3 * (
        prior.layout.checksums.stat().st_size + prior.layout.manifest_json.stat().st_size
        + (args.previous / "receipt.json").stat().st_size
    )
    if estimate > WRITE_LIMIT:
        raise ValueError(f"Estimated writes {estimate} exceed {WRITE_LIMIT} bytes")
    print(json.dumps({"retirements": count, "write_bytes_upper_bound": estimate}), flush=True)
    if not args.estimate:
        result = rebuild(original, prior, receipt, args.output.resolve(), plan, estimate)
        print(json.dumps({key: result[key] for key in (
            "candidate", "candidate_verify", "standard_clip_reads", "retirements", "seconds",
        )}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
