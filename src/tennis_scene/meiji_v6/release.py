"""Assemble and verify Meiji v6 archives against the work store and frozen release."""

from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, BinaryIO
from zipfile import ZipFile

import numpy as np

from src.tennis_scene.archive import load_scene_result
from src.tennis_scene.ball_event_schema import BALL_EVENT_FIELDS
from src.tennis_scene.ball_events.annotation import (
    ANNOTATION_SCHEMA_FILENAME_V2,
    MEIJI_V3_MANIFEST_SHA256,
    annotation_path,
)
from src.tennis_scene.ball_events.meiji_benchmark import (
    ANNOTATION_SCHEMA_V2_SHA256,
    CLIP_IDS,
    SPLIT_SIZES,
    V4_MANIFEST_SHA256,
    V4_SUMS_SHA256,
    BenchmarkInputs,
    read_benchmark_sums,
)
from src.tennis_scene.meiji_v6.identity import (
    TRACKING_ANNOTATION_PATH,
    GroundTruth,
    ReleaseAnnotations,
)
from src.tennis_scene.meiji_v6.inputs import (
    MANIFEST,
    PROGRESS_SHA256,
    SUMS,
    V5_MANIFEST_SHA256,
    V5_SUMS_SHA256,
    FixedClip,
    FixedInputs,
    PinnedArtifact,
    read_published_tracking,
    regular_file,
    sha256_file,
)
from src.tennis_scene.meiji_v6.reconstruction import (
    ASSEMBLY,
    ASSEMBLY_RECEIPT,
    PLACEMENT,
    SCENE_NODES,
    TRACKING,
    _input_pins,
    _recorded_reference,
    body_implementations,
    body_store,
    configure_body,
    offline_gpu_settings,
    placement_overrides,
    track_store,
    verified_track,
    verify_body_lineage,
    verify_current_body_keys,
    verify_observed,
    work_path,
)
from src.tennis_scene.multiview_scene.configuration import MultiviewSceneConfig
from src.tennis_scene.multiview_scene.inputs import INPUT_NODE, FrozenInputs
from src.tennis_scene.pipeline.components.events.event_detection import (
    EVENT_DETECTION,
    EventDetectionConfig,
)
from src.tennis_scene.pipeline.imports.scene_events import (
    replay_scene_events,
    verify_archive_extension,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.provenance.source_identity import source_commit
from src.tennis_scene.pipeline.storage.scene_export import (
    validate_scene_export,
    verify_scene_archive_extension,
    write_scene_archive_extension,
)
from src.tennis_scene.pipeline.storage.scene_index import resolve_indexed_scene
from src.tennis_scene.player_identity.meiji_benchmark import LINKS_PATH, REGISTRY_PATH
from src.tennis_scene.player_identity.tracking_sidecars import tracking_pins
from src.tennis_scene.player_identity_schema import PLAYER_IDENTITY_FIELDS
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.inference_benchmark_inputs import read_pinned_bytes, read_pinned_json
from src.utils.inference_recording import InferenceRecorder, recording_context, span
from src.utils.io import json_value, write_json_atomic
from src.utils.paths import PROJECT_ROOT

BALL_FIELDS = ("ball_uv", "ball_vis", "ball_3d", "ball_3d_valid", "ball_rejection_code")


class ParityError(ValueError):
    def __init__(self, clip: str, differences: dict[str, int]) -> None:
        super().__init__(f"{clip}: ball or event parity with v5 failed: {differences}")
        self.differences = differences


def member_hashes(archive: Path | BinaryIO, fields: tuple[str, ...]) -> dict[str, str]:
    with ZipFile(archive) as stream:
        members = stream.namelist()
        if len(set(members)) != len(members):
            raise ValueError(f"Duplicate NPY members: {archive}")
        hashes = {}
        for field in fields:
            name = f"{field}.npy"
            if name in members:
                digest = sha256()
                with stream.open(name) as member:
                    for block in iter(lambda: member.read(1024**2), b""):
                        digest.update(block)
                hashes[field] = digest.hexdigest()
        return hashes


def _event_keys(
    rows: list[dict[str, Any]],
) -> Counter[tuple[str, int, str, str | None]]:
    return Counter(
        (row["source_event_id"], row["frame"], row["kind"], row["subtype"])
        for row in rows
    )


def verify_ball_events(
    clip: str,
    base: Path | BinaryIO,
    archive: Path,
    before: dict[str, Any],
    after: dict[str, Any],
) -> dict[str, Any]:
    ball = member_hashes(base, BALL_FIELDS)
    new_ball = member_hashes(archive, BALL_FIELDS)
    old_events = member_hashes(base, BALL_EVENT_FIELDS)
    new_events = member_hashes(archive, BALL_EVENT_FIELDS)
    diffs = {
        field: 1
        for field in (*BALL_FIELDS, *(old_events.keys() | new_events.keys()))
        if (
            field in BALL_FIELDS
            and (field not in ball or ball.get(field) != new_ball.get(field))
        )
        or (field not in BALL_FIELDS and old_events.get(field) != new_events.get(field))
    }
    original, reissued = _event_keys(before["events"]), _event_keys(after["events"])
    if original != reissued:
        diffs["missing_event_frame_label_or_source_id"] = (original - reissued).total()
        diffs["additional_event_frame_label_or_source_id"] = (
            reissued - original
        ).total()
    if before.get("excluded_events", []) != after.get("excluded_events", []):
        diffs["excluded_event_records"] = max(
            len(before.get("excluded_events", [])),
            len(after.get("excluded_events", [])),
        )
    if diffs:
        raise ParityError(clip, diffs)
    return {"ball_npy_sha256": ball, "events": original.total(), "event_mismatches": 0}


def _verify_frozen_releases(inputs: FixedInputs, v4: BenchmarkInputs) -> None:
    for base in (v4, inputs.v5):
        for file, digest in base.files.items():
            inputs.checks.check(regular_file(base.root, file), digest)
    read_benchmark_sums(regular_file(v4.root, SUMS), expected_sha256=V4_SUMS_SHA256)
    read_benchmark_sums(
        regular_file(inputs.v5.root, SUMS), expected_sha256=V5_SUMS_SHA256
    )


def _inventory(root: Path) -> set[Path]:
    found = set()
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f"Unexpected non-regular release path: {path}")
        if path.is_file():
            found.add(path.relative_to(root))
    return found


@dataclass(frozen=True)
class ReleaseClip:
    clip: FixedClip
    track: PinnedArtifact
    store: StoreReader
    scene: Path
    components: dict[str, PinnedArtifact]


def _body_clips(
    inputs: FixedInputs,
    rows: list[dict[str, Any]],
    work: Path,
    receipt: dict[str, Any],
    config: MultiviewSceneConfig,
    implementations: dict[str, str],
) -> list[ReleaseClip]:
    clips = []
    gpu = offline_gpu_settings(config)
    for row in rows:
        clip = inputs.read_clip(row, verify_upstream=False)
        evidence = receipt["clips"][clip.key]
        track_root = track_store(work, clip)
        tracking = verified_track(
            clip,
            track_root,
            inputs.checks,
            expected=_recorded_reference(work, track_root, evidence["track"]),
        )
        body_root = body_store(work, clip)
        index = regular_file(body_root, "scene.json")
        store = StoreReader(
            index, document=read_pinned_json(index, evidence["scene_index"]["sha256"])
        )
        components = verify_body_lineage(
            store,
            _input_pins(clip, tracking),
            implementations,
            SCENE_NODES,
            checks=inputs.checks,
            expected={
                node: _recorded_reference(work, body_root, evidence["components"][node])
                for node in SCENE_NODES
            },
        )
        verify_current_body_keys(clip, store, components, config, implementations, gpu)
        if (
            components[PLACEMENT].descriptor["identity"]["settings"]["placement"]
            != receipt["placement"]
        ):
            raise ValueError(
                f"{clip.key}: body placement settings differ from the requested build"
            )
        scene = resolve_indexed_scene(
            store.document,
            body_root,
            required_components={ASSEMBLY: components[ASSEMBLY].reference},
        )
        inputs.checks.check(scene, evidence["scene"]["sha256"])
        clips.append(ReleaseClip(clip, tracking, store, scene, components))
    return clips


def _media(record: ReleaseClip) -> list[dict[str, Any]]:
    return [record.clip.row["clip_json"], *record.clip.row["cameras"]]


def _snapshot_annotations(
    inputs: FixedInputs, clips: list[ReleaseClip], destination: Path
) -> EventDetectionConfig:
    manifest = destination / "manifest.json"
    manifest.write_bytes(
        read_pinned_bytes(inputs.annotation_manifest, MEIJI_V3_MANIFEST_SHA256)
    )
    schema = ANNOTATION_SCHEMA_FILENAME_V2
    (destination / schema).write_bytes(
        read_pinned_bytes(inputs.annotation_dir / schema, ANNOTATION_SCHEMA_V2_SHA256)
    )
    for record in clips:
        clip = record.clip
        relative = annotation_path(destination, clip.source.clip_id)
        relative.parent.mkdir(parents=True, exist_ok=True)
        relative.write_bytes(
            read_pinned_bytes(
                annotation_path(inputs.annotation_dir, clip.source.clip_id),
                clip.row["ball_events"]["annotation_sha256"],
            )
        )
    return EventDetectionConfig(
        "annotation",
        annotation_directory=destination,
        annotation_benchmark_manifest=manifest,
    )


def _stage_assembly(
    staging: Path, inputs: FixedInputs, v4: BenchmarkInputs, record: ReleaseClip
) -> Path:
    for ref in _media(record):
        source = inputs.release_file(ref)
        target = staging / ref["path"]
        old = regular_file(v4.root, ref["path"])
        if not source.samefile(old) or v4.files[Path(ref["path"])] != ref["sha256"]:
            raise ValueError(
                f"V4 and V5 media are not the same pinned file: {ref['path']}"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.hardlink_to(source)
    target_root: Path = staging / record.clip.index.relative_to(inputs.v5.root).parent
    target_root.mkdir()
    write_json_atomic(target_root / "scene.json", record.store.document)
    for artifact in (*record.components.values(), record.track):
        ref = artifact.reference
        target = target_root / ref["path"]
        target.parent.mkdir(parents=True)
        shutil.copyfile(regular_file(artifact.directory, target.name), target)
        inputs.checks.check(target, ref["sha256"])
        for name, declaration in artifact.descriptor["arrays"].items():
            shutil.copyfile(
                regular_file(artifact.directory, name), target.parent / name
            )
            inputs.checks.check(target.parent / name, declaration["sha256"])
    for kind in ("scene", "metadata"):
        ref = record.store.document["exports"]["scene"]["files"][kind]
        source = regular_file(record.store.root, ref["path"])
        target = target_root / ref["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        inputs.checks.check(target, ref["sha256"])
    return target_root


def _event_base(root: Path, store: StoreReader) -> Path:
    artifact_id = store.references[EVENT_DETECTION]["artifact_id"]
    archive: Path = regular_file(root, Path("exports") / artifact_id / "scene.npz")
    return archive


def _adopt_gt(store: StoreReader, archive: Path, gt: ReleaseAnnotations) -> None:
    expected = gt.promote(load_scene_result(archive))
    export_id = document_digest(
        {
            "scene_schema_version": 5,
            "event_archive_sha256": sha256_file(archive),
            "links_sha256": gt.sidecars.links_sha256,
        }
    )
    output = store.root / "exports" / export_id / "scene.npz"
    output.parent.mkdir()
    write_scene_archive_extension(
        archive,
        output,
        arrays={name: getattr(expected, name) for name in PLAYER_IDENTITY_FIELDS},
        metadata=expected.metadata,
    )
    index = store.document
    files = {
        kind: {
            "path": path.relative_to(store.root).as_posix(),
            "sha256": sha256_file(path),
        }
        for kind, path in (
            ("scene", output),
            ("metadata", output.with_suffix(".metadata.json")),
        )
    }
    index["revision"] += 1
    index["exports"]["scene"]["files"] = files
    write_json_atomic(store.index_path, index)


def _verify_annotation_pins(
    clip: FixedClip, descriptor: dict[str, Any], assembly_commit: str
) -> None:
    settings = descriptor["identity"]["settings"]
    provenance = descriptor["payload"]["metadata"]["ball_events"]["provenance"]
    pins = {
        "annotation_sha256": clip.row["ball_events"]["annotation_sha256"],
        "annotation_schema_sha256": ANNOTATION_SCHEMA_V2_SHA256,
        "annotation_benchmark_sha256": MEIJI_V3_MANIFEST_SHA256,
    }
    if (
        settings["method"] != "annotation"
        or any(
            settings.get(name) != digest or provenance.get(name) != digest
            for name, digest in pins.items()
        )
        or provenance["code_commit"] != assembly_commit
        or provenance["source_v1_annotation_sha256"]
        != clip.row["ball_events"]["source_v1_annotation_sha256"]
    ):
        raise ValueError(
            f"{clip.key}: generated events do not use the fixed v4 annotation"
        )


def _verify_clip(
    root: Path,
    inputs: FixedInputs,
    v4: BenchmarkInputs,
    record: ReleaseClip,
    gt: ReleaseAnnotations | None,
    digests: dict[Path, str],
    assembly_commit: str,
) -> tuple[dict[str, Any], set[Path]]:
    clip = record.clip
    index_rel = clip.index.relative_to(inputs.v5.root)
    expected = {index_rel}
    for ref in _media(record):
        rel = Path(ref["path"])
        shared = regular_file(root, rel)
        if not shared.samefile(inputs.v5.root / rel) or not shared.samefile(
            v4.root / rel
        ):
            raise ValueError(f"Release media do not share the frozen v4/v5 file: {rel}")
        if digests[rel] != ref["sha256"]:
            raise ValueError(f"Release media digest disagrees with v5: {rel}")
        expected.add(rel)
    index_path = regular_file(root, index_rel)
    store = StoreReader(
        index_path, document=read_pinned_json(index_path, digests[index_rel])
    )
    if set(store.references) != set(SCENE_NODES) | {EVENT_DETECTION} or any(
        store.references[node] != artifact.reference
        for node, artifact in record.components.items()
    ):
        raise ValueError(
            f"{clip.key}: published scene has different T2 body components"
        )
    event_ref = store.references[EVENT_DETECTION]
    archive = resolve_indexed_scene(
        store.document, store.root, required_components={EVENT_DETECTION: event_ref}
    )
    event = PinnedArtifact.read(
        store.root,
        event_ref,
        store.source_sha256,
        nodes=(EVENT_DETECTION,),
        checks=inputs.checks,
    )
    old_assembly = regular_file(store.root, record.scene.relative_to(record.store.root))
    if sha256_file(old_assembly) != sha256_file(record.scene):
        raise ValueError(f"{clip.key}: original SceneResult assembly bytes changed")
    event_archive = _event_base(store.root, store)
    verify_archive_extension(old_assembly, event_archive)
    _verify_annotation_pins(clip, event.descriptor, assembly_commit)
    with inputs.checks.open(
        clip.archive, clip.row["exports"]["scene/scene"]["sha256"]
    ) as base:
        parity = verify_ball_events(
            clip.key,
            base,
            archive,
            clip.events.descriptor["payload"]["event_evidence"],
            event.descriptor["payload"]["event_evidence"],
        )
    if parity["events"] != clip.row["ball_events"]["events"]:
        raise ValueError(
            f"{clip.key}: event counts disagree with the fixed v5 manifest"
        )
    if gt is not None:
        verify_scene_archive_extension(
            event_archive, archive, added_fields=PLAYER_IDENTITY_FIELDS
        )
        validate_scene_export(gt.promote(load_scene_result(event_archive)), archive)
    elif archive != event_archive:
        raise ValueError(
            f"{clip.key}: pilot must publish the annotation scene with identities pending"
        )
    scene = load_scene_result(archive)
    observed = record.components[INPUT_NODE].load(FrozenInputs)
    verify_observed(clip.key, observed, scene)
    if scene.schema_version != (4 if gt is None else 5):
        raise ValueError(f"{clip.key}: unexpected published SceneResult schema")
    track_ref = {
        **record.track.reference,
        "path": (index_rel.parent / record.track.reference["path"]).as_posix(),
    }
    tracking = read_published_tracking(
        root, {**clip.row, "tracking": track_ref}, inputs.checks
    )
    for artifact in (*record.components.values(), event, tracking):
        relative = (
            Path(track_ref["path"])
            if artifact is tracking
            else index_rel.parent / artifact.reference["path"]
        )
        if digests[relative] != artifact.reference["sha256"]:
            raise ValueError(f"Component checksum differs from the index: {relative}")
        expected.add(relative)
        for name, array in artifact.descriptor["arrays"].items():
            relative_array = relative.parent / name
            if digests[relative_array] != array["sha256"]:
                raise ValueError(
                    f"Component array checksum differs from the descriptor: {relative_array}"
                )
            expected.add(relative_array)
    for a in (old_assembly, event_archive, archive):
        expected.update(
            path.relative_to(root) for path in (a, a.with_suffix(".metadata.json"))
        )
    exports = {
        f"scene/{role}": {
            **asset,
            "path": (index_rel.parent / asset["path"]).as_posix(),
        }
        for role, asset in store.document["exports"]["scene"]["files"].items()
    }
    valid_mesh = scene.player_smpl_valid
    assert valid_mesh is not None
    all_placed = (
        int(np.count_nonzero(valid_mesh.all(axis=0))) if valid_mesh.shape[0] == 4 else 0
    )
    row = {
        **clip.row,
        "source_range": clip.source_range(),
        "split": inputs.splits[clip.key],
        "scene": {
            **clip.row["scene"],
            "sha256": digests[index_rel],
            "revision": store.document["revision"],
        },
        "exports": exports,
        "ball": {**clip.row["ball"], "npy_sha256": parity["ball_npy_sha256"]},
        "ball_events": {
            **clip.row["ball_events"],
            "component": event_ref,
            "v5_mismatches": 0,
        },
        "players": {
            "players_per_side": 2,
            "track_ids": observed.people.grouped.identities.tolist(),
            "all_four_placed_frames": all_placed,
            "all_four_placed_ratio": all_placed / scene.num_frames,
        },
        "tracking": track_ref,
        "body_stages": {
            node: {
                "execution_key": artifact.reference["execution_key"],
                "code_commit": artifact.descriptor["provenance"]["code_commit"],
            }
            for node, artifact in record.components.items()
        },
        "multiview_scene_inputs": record.components[INPUT_NODE].reference,
        "upstream": {
            **{
                key: clip.pins[key]
                for key in (
                    "calibration",
                    "alignment",
                    "ball",
                    "candidates",
                    "observations",
                )
            },
            "appearance": clip.appearance,
        },
    }
    return row, expected


def _manifest(
    inputs: FixedInputs,
    rows: list[dict[str, Any]],
    receipt: dict[str, Any],
    gt: ReleaseAnnotations | None,
    profile: str,
    digests: dict[Path, str],
    root: Path,
    assembly_commit: str,
    implementations: dict[str, str],
) -> dict[str, Any]:
    by_clip = {row["clip_id"]: row for row in rows}
    pilot = gt is None
    splits = inputs.v5.manifest["splits"]
    if pilot:
        selected = {}
        for split in SPLIT_SIZES:
            selection = [key for key in splits[split]["clip_ids"] if key in by_clip]
            selected[split] = {
                "clip_ids": selection,
                "clips": len(selection),
                "events": sum(
                    by_clip[key]["ball_events"]["events"] for key in selection
                ),
            }
        splits = selected
    event_summaries = [row["ball_events"] for row in rows]
    event_totals = {
        name: sum(summary[name] for summary in event_summaries)
        for name in ("events", "excluded_events", "unlabelable_frames")
    }
    for axis in ("by_kind", "by_subtype", "by_status"):
        event_totals[axis] = {
            key: sum(summary[axis][key] for summary in event_summaries)
            for key in event_summaries[0][axis]
        }
    payload = set(digests) - {MANIFEST, SUMS}
    return {
        "schema": inputs.v5.manifest["schema"],
        "benchmark_id": "meiji_4cam/multiview-v6",
        "pilot": pilot,
        "scene_schema_version": 4 if pilot else 5,
        "base": {
            "manifest_sha256": V5_MANIFEST_SHA256,
            "sha256sums_sha256": V5_SUMS_SHA256,
            "v4_manifest_sha256": V4_MANIFEST_SHA256,
            "v4_sha256sums_sha256": V4_SUMS_SHA256,
            "v2_manifest_sha256": inputs.v5.manifest["base"]["v2_manifest_sha256"],
            "shared_files": "hardlinks",
        },
        "provenance": {
            "method": "annotation",
            "code_commit": assembly_commit,
            "body_implementations": implementations,
            "progress_sha256": receipt["progress_sha256"],
            "tracking_config": receipt["tracking_config"],
            "placement": {
                "profile": profile,
                "confirmed": not pilot,
                "settings": receipt["placement"],
            },
        },
        "player_identities": {"status": "pending", "reason": "pilot_without_gt"}
        if gt is None
        else {**gt.fields, "status": "joined"},
        "clips": rows,
        "splits": splits,
        "ball_events": event_totals,
        "totals": {
            "clips": len(rows),
            "frames": sum(row["frames"] for row in rows),
            "files": len(payload) + 2,
            "bytes": sum((root / path).stat().st_size for path in payload),
        },
        "verification": {
            "v5_ball_clips": len(rows),
            "v5_event_clips": len(rows),
            "event_mismatches": 0,
        },
    }


def build_release(
    inputs: FixedInputs,
    rows: list[dict[str, Any]],
    v4_root: Path,
    work: Path,
    output: Path,
    profile: str,
    *,
    gt: GroundTruth | None,
) -> dict[str, Any]:
    overrides = placement_overrides(profile, publish=gt is not None)
    keys = [row["clip_id"] for row in rows]
    if gt is not None and tuple(keys) != CLIP_IDS:
        raise ValueError(
            "V6 release with GT requires the fixed 69 clips and 47/11/11 split"
        )
    if gt is None and output != work / "release":
        raise ValueError("Pilot release must use the work store")
    config = configure_body(inputs.progress["pipeline_config_yaml"], overrides)
    placement = json_value(config.player_placement)
    v4 = BenchmarkInputs.read_v4(v4_root)
    if any(
        inputs.v5.manifest["splits"][name]["clip_ids"]
        != v4.manifest["splits"][name]["clip_ids"]
        for name in SPLIT_SIZES
    ):
        raise ValueError("V4 and V5 47/11/11 split assignments differ")
    receipt_path = regular_file(work, ASSEMBLY_RECEIPT)
    receipt = json.loads(receipt_path.read_bytes())
    if (
        receipt["status"] != "complete"
        or receipt["v5_manifest_sha256"] != V5_MANIFEST_SHA256
        or receipt["progress_sha256"] != PROGRESS_SHA256
        or receipt["tracking_config"] != json_value(TRACKING)
        or receipt["placement_profile"] != profile
        or receipt["placement"] != placement
        or set(receipt["clips"]) != set(keys)
    ):
        raise ValueError(
            "Body build receipt does not cover this V6 clip selection and placement profile"
        )
    implementations = body_implementations(PROJECT_ROOT / "src")
    clips = _body_clips(inputs, rows, work, receipt, config, implementations)
    if gt is not None:
        gt.verify_tracking(
            tracking_pins(
                (
                    clip.clip.key,
                    clip.track.reference["artifact_id"],
                    clip.track.reference["sha256"],
                )
                for clip in clips
            )
        )
    timing: dict[str, float] = {}
    failures: dict[str, dict[str, int]] = {}

    def verify(
        root: Path,
        *,
        create: bool,
        assembly_commit: str,
        annotations: ReleaseAnnotations | None = None,
    ) -> dict[str, Any]:
        results = []
        found = _inventory(root)
        existing = None
        if create:
            digests = {path: sha256_file(root / path) for path in found}
        else:
            digests = read_benchmark_sums(regular_file(root, SUMS))
            if set(digests) | {SUMS} != found or SUMS in digests:
                raise ValueError(
                    "SHA256SUMS must cover every release file exactly once"
                )
            for path, digest in digests.items():
                inputs.checks.check(regular_file(root, path), digest)
            existing = read_pinned_json(regular_file(root, MANIFEST), digests[MANIFEST])
            assembly_commit = existing["provenance"]["code_commit"]
            if gt is not None:
                annotations = ReleaseAnnotations.read(
                    root, gt, existing["player_identities"]
                )
        expected = (
            {REGISTRY_PATH, LINKS_PATH, TRACKING_ANNOTATION_PATH}
            if annotations is not None
            else set()
        )
        for clip in clips:
            try:
                row, paths = _verify_clip(
                    root, inputs, v4, clip, annotations, digests, assembly_commit
                )
            except ParityError as error:
                failures[clip.clip.key] = error.differences
                continue
            results.append(row)
            expected.update(paths)
        if failures:
            write_json_atomic(
                work_path(work, "release-mismatches.json"),
                {
                    "clips": failures,
                    "failed_clips": len(failures),
                },
            )
            raise ValueError(
                f"V5 ball/event parity failed for {len(failures)} clips: {failures}"
            )
        if annotations is not None:
            annotations.truth.verify_tracking(
                tracking_pins(
                    (
                        row["clip_id"],
                        row["tracking"]["artifact_id"],
                        row["tracking"]["sha256"],
                    )
                    for row in results
                )
            )
        if set(digests) != (expected if create else expected | {MANIFEST}):
            raise ValueError("Release has missing or unexpected files")
        manifest = _manifest(
            inputs,
            results,
            receipt,
            annotations,
            profile,
            digests,
            root,
            assembly_commit,
            implementations,
        )
        if create:
            write_json_atomic(root / MANIFEST, manifest)
            digests[MANIFEST] = sha256_file(root / MANIFEST)
            (root / SUMS).write_text(
                "".join(
                    f"{digests[path]}  {path.as_posix()}\n" for path in sorted(digests)
                ),
                encoding="utf-8",
            )
        elif existing != manifest:
            raise ValueError(
                "Existing manifest differs from the verified release inputs and scenes"
            )
        _verify_frozen_releases(inputs, v4)
        return manifest

    if output.exists():
        manifest = verify(output, create=False, assembly_commit=source_commit())
        status = "verified"
    else:
        commit = source_commit()
        code_identity = document_digest({"code_commit": commit, "method": "annotation"})
        recording = work_path(work, "release.recording.json")
        with (
            TemporaryDirectory(
                prefix=f".{output.name}-", dir=output.parent
            ) as directory,
            TemporaryDirectory(prefix=".annotations-", dir=work) as snapshots,
        ):
            config = _snapshot_annotations(inputs, clips, Path(snapshots))
            staging = Path(directory)
            annotations = None if gt is None else ReleaseAnnotations.write(staging, gt)
            with InferenceRecorder(
                recording, metadata={"phase": "release", "commit": commit}
            ):
                for clip in clips:
                    start = perf_counter()
                    with (
                        recording_context(clip_id=clip.clip.key),
                        span("publication", operation="replay_event_annotations"),
                    ):
                        destination = _stage_assembly(staging, inputs, v4, clip)
                        _, archive, _ = replay_scene_events(
                            destination,
                            config,
                            code_commit=commit,
                            code_identity=code_identity,
                        )
                        if annotations is not None:
                            _adopt_gt(
                                StoreReader(destination / "scene.json"),
                                archive,
                                annotations,
                            )
                        (destination / ".scene.lock").unlink()
                    timing[clip.clip.key] = perf_counter() - start
                manifest = verify(
                    staging,
                    create=True,
                    assembly_commit=commit,
                    annotations=annotations,
                )
            measurements = json.loads(recording.read_bytes())
            if measurements["status"] != "complete":
                raise ValueError(
                    f"Release recording failed: {measurements['measurement_errors']}"
                )
            os.rename(staging, output)
        write_json_atomic(
            work_path(work, "release.json"),
            {
                "status": "built",
                "commit": commit,
                "event_and_staging_seconds": timing,
                "recording": {
                    "path": recording.relative_to(work).as_posix(),
                    "sha256": sha256_file(recording),
                },
                "manifest_sha256": sha256_file(output / MANIFEST),
                "sha256sums_sha256": sha256_file(output / SUMS),
            },
        )
        status = "built"
    return {
        "status": status,
        "pilot": manifest["pilot"],
        "clips": len(clips),
        "manifest_sha256": sha256_file(output / MANIFEST),
        "sha256sums_sha256": sha256_file(output / SUMS),
    }
