"""Stage the match-local annotation wording migration using the saved CPU scene inputs."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import fields
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any

import numpy as np

from src.tennis_scene.ball_events.annotation import BallEventAnnotation
from src.tennis_scene.match_layout import MatchLayout, match_lock
from src.tennis_scene.match_manifest import (
    MatchInventory,
    generate_match_manifest,
    read_match_inventory,
    verify_match_manifest,
)
from src.tennis_scene.pipeline.components.events.event_detection import (
    EVENT_DETECTION,
    EventDetectionConfig,
    EventDetectionInputAssembler,
    EventDetectionModule,
    EventDetectionResult,
)
from src.tennis_scene.pipeline.contracts import AssemblyContext, ComponentIO
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.provenance.saved_configuration import pipeline_config_bytes
from src.tennis_scene.pipeline.provenance.source_identity import source_commit, source_digests
from src.tennis_scene.pipeline.runtime.execution_plan import ClipExecution, ComponentNode, ExecutionPlan
from src.tennis_scene.pipeline.runtime.runner import PlanExecutor
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef, ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_export import adopt_scene_export, stage_scene_export
from src.tennis_scene.pipeline.storage.scene_source import read_scene_source
from src.tennis_scene.point_outcomes import (
    PointOutcomeReview,
    apply_point_reviews,
    draft_point,
    outcome_annotation_sha256,
    read_match_point_outcomes,
    review_input_sha256,
)
from src.tennis_scene.schema import SceneResult
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic
from src.utils.paths import PROJECT_ROOT

BASE_HEAD = "259f5a4fffcb65d1ecedfbc5f70446b4c9176ad4"
BASE_MANIFEST = "da5fda32774e7668c3976230e737b2911572c994a5a331704d1383529cc6bf6d"
BASE_CHECKSUMS = "8f0b56697256bc0b7eb3d1cda4c99a64c1848e92cb37d64572d140248641d100"
WRITE_LIMIT = 2_000_000_000
ASSEMBLY = "scene_assembly"
WORDING = {
    "[v2再注釈]": "[再注釈]",
    "元v1注釈": "元の注釈",
    "元v1の": "元の注釈の",
    "V4注釈": "移行元の注釈",
}
EXPECTED = {"[v2再注釈]": 69, "元v1注釈": 249, "元v1の": 1, "V4注釈": 7}
VERSION_TEXT = re.compile(
    r"v(?:er(?:sion)?)?[ ._-]*[0-9０-９]+|[0-9０-９]+版|バージョン|旧(?:公開)?版|"
    r"multiview(?:[ ._-]*v[0-9]+)?|meiji|明治|video_[0-9]+",
    re.IGNORECASE,
)


def wording_update(document: dict[str, Any], *, outcome: bool) -> Counter[str]:
    counts: Counter[str] = Counter()

    def change(row: dict[str, Any], key: str, term: str) -> None:
        value = row.get(key)
        if value is None:
            return
        if not isinstance(value, str):
            raise ValueError(f"Expected annotation text in {key}")
        counts[term] += value.count(term)
        row[key] = value.replace(term, WORDING[term])
        if VERSION_TEXT.search(row[key]):
            raise ValueError(f"Annotation still has a source version in {key}")

    change(document, "notes", "[v2再注釈]")
    for row in document["excluded_events"]:
        change(row, "reason", "元v1注釈")
    for row in document["events"]:
        change(row, "recheck_notes", "元v1の")
    if outcome:
        change(document["point_outcome"], "rationale", "V4注釈")
    return counts


def rewrite_annotation(raw: bytes) -> tuple[bytes, Counter[str]]:
    expected = json.loads(raw)
    counts = wording_update(expected, outcome=True)
    converted = raw
    for old, new in WORDING.items():
        token = old.encode()
        if raw.count(token) != counts[old]:
            raise ValueError(f"Expected literal occurrences only in the selected fields for {old}")
        converted = converted.replace(token, new.encode())
    if json.loads(converted) != expected:
        raise ValueError("The annotation changed outside the selected text")
    return converted, counts


def replace_bytes(path: Path, data: bytes) -> None:
    """Replace the directory entry without writing to the shared inode."""
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_bytes(data)
        temporary.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o600)
        temporary.replace(path)


def rebind_reviews(original: MatchLayout, target: MatchLayout) -> int:
    prior = read_match_point_outcomes(original)
    drafts = {}
    digests = {}
    for name in target.clip_names():
        annotation = BallEventAnnotation.model_validate_json(target.ball_events_json(name).read_bytes())
        drafts[annotation.clip_id] = draft_point(annotation)
        digests[annotation.clip_id] = outcome_annotation_sha256(annotation)

    path = original.point_outcome_review_json
    raw = path.read_bytes()
    expected = json.loads(raw)
    points = drafts
    hashes = {}
    for old_round, round_document in zip(prior.review.rounds, expected["rounds"], strict=True):
        entries = []
        for row, entry in zip(round_document["points"], old_round.points, strict=True):
            clip_id = target.clip_id(entry.clip_name)
            digest = review_input_sha256(points[clip_id], digests[clip_id])
            if entry.input_sha256 in hashes or digest == entry.input_sha256:
                raise ValueError("Unexpected review input hash in the saved rounds")
            hashes[entry.input_sha256] = digest
            row["input_sha256"] = digest
            entries.append(entry.model_copy(update={"input_sha256": digest}))
        new_round = old_round.model_copy(update={"points": entries})
        points = apply_point_reviews(points, prior.review.model_copy(update={"rounds": [new_round]}), digests)

    pattern = rb'("input_sha256"\s*:\s*")([0-9a-f]{64})(")'
    converted, count = re.subn(
        pattern, lambda match: match[1] + hashes[match[2].decode()].encode() + match[3], raw,
    )
    if count != len(hashes) or count != 38 or json.loads(converted) != expected:
        raise ValueError("Expected exactly the 38 review input hashes to change")
    validated = PointOutcomeReview.model_validate_json(converted)
    if points != apply_point_reviews(drafts, validated, digests):
        raise ValueError("Converted review does not replay")
    if len(points) != 69 or {
        key: {field: value for field, value in row.items() if field != "rationale"} for key, row in points.items()
    } != {
        key: {field: value for field, value in row.items() if field != "rationale"} for key, row in prior.points.items()
    }:
        raise ValueError("Final point outcomes changed outside rationale text")
    replace_bytes(target.point_outcome_review_json, converted)
    return count


class LinkedEventStore(ClipStore):
    """Run the normal component publisher with verified, reusable arrays."""

    def publish(
        self, node: str, value: EventDetectionResult, codec: ArtifactCodec[EventDetectionResult], *,
        schema: str, version: int, identity: Mapping[str, Any],
        dependencies: Mapping[str, ArtifactRef], provenance: Mapping[str, Any], adopt: bool = True,
    ) -> ArtifactRef:
        previous = self.active(EVENT_DETECTION)
        if node != EVENT_DETECTION or previous is None or codec.output_type is not EventDetectionResult:
            raise ValueError("Only the adopted event stage can reuse these arrays")
        old = self.descriptor(previous)
        expected_evidence = deepcopy(old["payload"]["event_evidence"])
        wording_update(expected_evidence, outcome=False)
        if value.event_evidence != expected_evidence:
            raise ValueError(f"Event evidence disagrees with the selected wording change: {self.source['clip_id']}")
        old_metadata = {**old["payload"]["metadata"], "ball_events": value.metadata["ball_events"]}
        if value.metadata != old_metadata:
            raise ValueError(f"Replaying events changed other scene metadata: {self.source['clip_id']}")

        old_directory = self.root / Path(previous.path).parent
        links = {}
        names = set()
        for field in fields(value):
            array = getattr(value, field.name)
            if not isinstance(array, np.ndarray):
                continue
            name = old["payload"][field.name]["array"]
            if Path(name).name != name or name not in old["arrays"]:
                raise ValueError(f"Invalid saved event array: {field.name}")
            saved = old_directory / name
            old_array = np.load(saved, mmap_mode="r", allow_pickle=False)
            if (array.shape != old_array.shape or array.dtype != old_array.dtype
                    or not np.array_equal(array.view(f"V{array.itemsize}"), old_array.view(f"V{array.itemsize}"))):
                raise ValueError(f"Replaying events changed {self.source['clip_id']} {field.name}")
            names.add(name)
            links[id(array)] = saved
        if names != old["arrays"].keys():
            raise ValueError("The event component array list changed")
        return super().publish(
            node, value, ArtifactCodec(EventDetectionResult, linked_arrays=links), schema=schema, version=version,
            identity=identity, dependencies=dependencies, provenance=provenance, adopt=adopt,
        )


def execute_event_stage(store: ClipStore, match: MatchLayout, implementation: str, commit: str) -> ArtifactRef:
    source = read_scene_source(store.root, store.source)
    context = AssemblyContext(source)
    assembly = store.references()[ASSEMBLY]
    if (assembly.schema, assembly.version) != ("scene_result", 2):
        raise ValueError("Replaying annotated events requires the saved scene assembly")
    store.descriptor(assembly)
    # The assembly is already materialized. The executor loads it through the declared input port.
    input_node = ComponentNode(
        ASSEMBLY, None, ComponentIO(ASSEMBLY, type(None), SceneResult, {}, assembly.schema, assembly.version),
        None, {}, context, {}, implementation, source="load",
    )
    module = EventDetectionModule(EventDetectionConfig("annotation", match_directory=match.root), source.clip_id,
                                  code_commit=commit)
    event_node = ComponentNode(
        EVENT_DETECTION, module, module.io, EventDetectionInputAssembler(), {"scene": ASSEMBLY},
        context, {**module.cache_identity(), "models": {}}, implementation,
        require_component=module.require_inputs, component_origin_only=True,
    )
    plan = ExecutionPlan([ClipExecution(source.clip_id, (input_node, event_node), store, overwrite=True)])
    plan.references[(source.clip_id, ASSEMBLY)] = assembly
    plan.statuses[(source.clip_id, ASSEMBLY)] = "loaded"
    return PlanExecutor(plan, code_commit=commit).execute((source.clip_id, EVENT_DETECTION))


def scene_updates(
    target: MatchLayout, name: str, implementation: str, commit: str,
) -> tuple[dict[str, Any], dict[str, str]]:
    root = target.clip_scene_dir(name)
    index = json.loads((root / "scene.json").read_bytes())
    marker_path = root / "annotation.json"
    marker = json.loads(marker_path.read_bytes())
    old = index["artifacts"][EVENT_DETECTION]
    old_export = index["exports"]["scene"]
    files = old_export["files"]
    if old_export["inputs"] != {EVENT_DETECTION: old} or marker["scene_result"] != files["scene"]["path"]:
        raise ValueError(f"Unexpected adopted event export: {name}")
    store = LinkedEventStore(root, index["source"], memory_entries=0)
    old_descriptor = store.descriptor(ArtifactRef(**old))
    new = execute_event_stage(store, target, implementation, commit)
    new_descriptor = store.descriptor(new)
    if new_descriptor["arrays"] != old_descriptor["arrays"]:
        raise ValueError(f"The event array declarations changed: {name}")

    metadata = json.loads((root / files["metadata"]["path"]).read_bytes())
    if metadata["ball_events"] != old_descriptor["payload"]["metadata"]["ball_events"]:
        raise ValueError(f"Export event metadata disagrees with the adopted component: {name}")
    metadata["ball_events"] = new_descriptor["payload"]["metadata"]["ball_events"]
    metadata_bytes = json.dumps(metadata, ensure_ascii=False, indent=2).encode()
    archive = root / files["scene"]["path"]
    with stage_scene_export(store) as folder:
        staging = Path(folder)
        (staging / "scene.npz").hardlink_to(archive)
        (staging / "scene.metadata.json").write_bytes(metadata_bytes)
        new_export = adopt_scene_export(store, new, staging, node=EVENT_DETECTION, checksums={
            "scene.npz": files["scene"]["sha256"], "scene.metadata.json": sha256(metadata_bytes).hexdigest(),
        })

    original_config = root / marker["pipeline_config"]
    configuration = json.loads(original_config.read_bytes())
    if marker["publication_identity_sha256"] != document_digest(configuration):
        raise ValueError(f"Unexpected completion marker configuration hash: {name}")
    configuration["settings"]["components"][EVENT_DETECTION] = new_descriptor["identity"]["settings"]
    config_bytes = pipeline_config_bytes(configuration["settings"], configuration["path_roots"])
    relative_config = Path("configs") / f"{sha256(config_bytes).hexdigest()}.yaml"
    (root / relative_config).write_bytes(config_bytes)
    marker.update(
        pipeline_config=relative_config.as_posix(),
        scene_result=new_export.relative_to(root).as_posix(),
        publication_identity_sha256=document_digest(json.loads(config_bytes)),
    )
    write_json_atomic(marker_path, marker)

    return {
        "event_component": [old["sha256"], new.sha256],
        "scene_metadata": [files["metadata"]["sha256"], sha256(metadata_bytes).hexdigest()],
        "scene_archive": files["scene"]["sha256"],
        "event_arrays": {key: item["sha256"] for key, item in new_descriptor["arrays"].items()},
    }, {"archive": target.relative(archive), "after_archive": target.relative(new_export)}


def staged_replay(
    original: MatchLayout, target: MatchLayout, folder: Path, name: str, implementation: str, commit: str,
) -> str:
    """Verify the descriptor with the standard writer in a two-node CPU plan."""
    with TemporaryDirectory(dir=folder) as directory:
        scratch = MatchLayout(Path(directory) / original.match_id)
        source = original.clip_scene_dir(name)
        saved_index = json.loads((source / "scene.json").read_bytes())
        root = scratch.clip_scene_dir(name)
        root.mkdir(parents=True)
        # The selected stage consumes the saved assembly and the converted JSON. The media SHA-256
        # and frame grid are supplied by the pinned scene source and checked by the event module.
        assembly = Path(saved_index["artifacts"][ASSEMBLY]["path"])
        for path in (source / assembly.parent).iterdir():
            dest = root / assembly.parent / path.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.hardlink_to(path)
        write_json_atomic(root / "scene.json", saved_index)
        annotation = scratch.ball_events_json(name)
        annotation.parent.mkdir(parents=True)
        annotation.hardlink_to(target.ball_events_json(name))
        store = ClipStore(root, saved_index["source"], memory_entries=0)
        reference = execute_event_stage(store, scratch, implementation, commit)
        current = json.loads((target.clip_scene_dir(name) / "scene.json").read_bytes())["artifacts"][EVENT_DETECTION]
        if reference != ArtifactRef(**current) or (root / reference.path).read_bytes() != (
            target.clip_scene_dir(name) / current["path"]
        ).read_bytes():
            raise ValueError(f"The standard executor and the hardlink publisher differ: {name}")
        return reference.sha256


def estimate(inventory: MatchInventory, replay: str) -> dict[str, int]:
    """Bound the text writes, directory metadata and the standard replay's temporary arrays."""
    text_bytes = 3 * (inventory.layout.checksums.stat().st_size + inventory.layout.manifest_json.stat().st_size
                      + inventory.layout.point_outcome_review_json.stat().st_size)
    replay_bytes = 0
    for name in inventory.layout.clip_names():
        root, index = inventory.scene_index(inventory.layout.clip_id(name))
        marker_path = root / "annotation.json"
        marker = inventory.read_json(marker_path)
        descriptor_path = root / index["artifacts"][EVENT_DETECTION]["path"]
        metadata_path = root / index["exports"]["scene"]["files"]["metadata"]["path"]
        paths = (root / "scene.json", marker_path, descriptor_path, metadata_path,
                 root / marker["pipeline_config"], inventory.layout.ball_events_json(name))
        text_bytes += 3 * sum(path.stat().st_size + 4096 for path in paths)
        if name == replay:
            replay_bytes = sum(path.stat().st_size + 4096 for path in descriptor_path.parent.glob("*.npy"))
    if not replay_bytes:
        raise ValueError("Expected the replay clip in the source inventory")
    directory_bytes = 4096 * (len(inventory.checksums) + 512)
    total = text_bytes + replay_bytes + directory_bytes
    if total >= WRITE_LIMIT:
        raise ValueError(f"Estimated writes {total} exceed {WRITE_LIMIT} bytes")
    return {"text_bytes_upper_bound": text_bytes, "replay_bytes_upper_bound": replay_bytes,
            "directory_bytes_allowance": directory_bytes, "total_bytes_upper_bound": total}


def stage(inventory: MatchInventory, folder: Path, replay: str, sizing: dict[str, int]) -> dict[str, Any]:
    started = monotonic()
    original = inventory.layout
    target = MatchLayout(folder / original.match_id)
    if (folder.is_relative_to(original.root) or folder.exists()
            or folder.parent.stat().st_dev != original.root.stat().st_dev):
        raise ValueError("Stage into a new directory on the same filesystem outside the match")
    commit = source_commit()
    if commit != BASE_HEAD:
        raise ValueError(f"Use the pinned source checkout {BASE_HEAD}")
    implementation = document_digest(source_digests(PROJECT_ROOT / "src"))
    annotation_changes = {}
    counts: Counter[str] = Counter()
    with match_lock(original, exclusive=False):
        for name in original.clip_names():
            path = original.ball_events_json(name)
            raw = path.read_bytes()
            if sha256(raw).hexdigest() != inventory.reference(path)["sha256"]:
                raise ValueError(f"Annotation bytes differ from the pinned inventory: {name}")
            new, file_counts = rewrite_annotation(raw)
            counts.update(file_counts)
            annotation_changes[name] = new
        if counts != EXPECTED or len(annotation_changes) != 69:
            raise ValueError("Annotation wording count differs from the approved input")
        folder.mkdir(mode=0o700)
        for relative in (*inventory.checksums, "SHA256SUMS"):
            source_path = original.root / relative
            original.relative(source_path)
            if source_path.is_symlink() or not source_path.is_file():
                raise ValueError(f"Expected a regular match file: {relative}")
            link = target.root / relative
            link.parent.mkdir(parents=True, exist_ok=True)
            link.hardlink_to(source_path)

    for name, data in annotation_changes.items():
        replace_bytes(target.ball_events_json(name), data)
    review_count = rebind_reviews(original, target)
    scenes = {}
    archives = {}
    for i, name in enumerate(annotation_changes, 1):
        scenes[name], archives[name] = scene_updates(target, name, implementation, commit)
        print(f"Published {name} ({i}/69)", flush=True)
    replay_sha = staged_replay(original, target, folder, replay, implementation, commit)
    manifest = generate_match_manifest(target.root)
    candidate = read_match_inventory(target.root, manifest_sha256=manifest["manifest_sha256"])
    for relative, digest in inventory.checksums.items():
        if relative.endswith((".npy", ".npz", ".mp4")) and candidate.checksums.get(relative) != digest:
            raise ValueError(f"An original array or video changed: {relative}")
    for name, paths in archives.items():
        old, new = (target.root / paths[key] for key in ("archive", "after_archive"))
        if not os.path.samefile(old, new) or candidate.reference(new)["sha256"] != scenes[name]["scene_archive"]:
            raise ValueError(f"An adopted archive was not reused byte for byte: {name}")

    original_check = verify_match_manifest(original.root)
    candidate_check = verify_match_manifest(target.root)
    from src.tennis_scene.analytics.ingest.match_reader import read_annotated_match

    release = read_annotated_match(target.root, manifest_sha256=candidate.manifest_sha256)
    if (len(release.clips) != 69 or original_check["manifest_sha256"] != inventory.manifest_sha256
            or dual_sha256(original.checksums) != inventory.checksums_sha256):
        raise ValueError("Unexpected clip or source inventory after staging")
    old_sums = {**inventory.checksums, "SHA256SUMS": inventory.checksums_sha256}
    new_sums = {**candidate.checksums, "SHA256SUMS": candidate.checksums_sha256}
    changes = {relative: [old_sums.get(relative), value] for relative, value in new_sums.items()
               if old_sums.get(relative) != value}
    if old_sums.keys() - new_sums.keys():
        raise ValueError("Staging withdrew an original file")
    binary = {path for path in old_sums if path.endswith((".npy", ".npz", ".mp4"))}
    binary_hashes = {old_sums[path] for path in binary}
    if any(new not in binary_hashes for path, (_, new) in changes.items()
           if path.endswith((".npy", ".npz", ".mp4"))):
        raise ValueError("An added array or video lacks an original byte-identical file")
    written_bytes = sum((target.root / path).stat().st_size for path in changes
                        if not path.endswith((".npy", ".npz", ".mp4")))
    receipt = {
        "source_head": commit, "write_estimate": sizing, "wording_counts": dict(counts),
        "review_input_count": review_count, "reviewed_points_compared": 69,
        "baseline": {"manifest_sha256": inventory.manifest_sha256, "checksums_sha256": inventory.checksums_sha256},
        "candidate": {"manifest_sha256": candidate.manifest_sha256, "checksums_sha256": candidate.checksums_sha256},
        "source_verify": original_check, "candidate_verify": candidate_check, "standard_clip_reads": len(release.clips),
        "native_replay": {"clip": replay, "descriptor_sha256": replay_sha},
        "original_array_and_video_paths": len(binary), "new_text_bytes": written_bytes,
        "archive_paths": archives,
        "scene_pins": scenes, "files": changes, "seconds": round(monotonic() - started, 3),
    }
    write_json_atomic(folder / "receipt.json", receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("estimate", "stage"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--replay-clip", default="clip_027")
    args = parser.parse_args()
    inventory = read_match_inventory(args.source, manifest_sha256=BASE_MANIFEST)
    if inventory.checksums_sha256 != BASE_CHECKSUMS:
        raise ValueError("The input checksum inventory differs from the audited match")
    sizing = estimate(inventory, args.replay_clip)
    print(json.dumps(sizing, sort_keys=True), flush=True)
    if args.mode == "stage":
        if args.output is None:
            parser.error("stage requires --output")
        receipt = stage(inventory, args.output.resolve(), args.replay_clip, sizing)
        print(json.dumps({key: receipt[key] for key in (
            "candidate", "source_verify", "candidate_verify", "standard_clip_reads", "seconds",
        )}, sort_keys=True))


if __name__ == "__main__":
    main()
