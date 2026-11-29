"""Publish and verify the fixed Meiji multiview-v5 player annotations."""

from __future__ import annotations

import os
import tempfile
from collections import Counter
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.archive import load_scene_result
from src.tennis_scene.ball_events.meiji_benchmark import (
    SPLIT_SIZES,
    V4_MANIFEST_SHA256,
    V4_SUMS_SHA256,
    BenchmarkInputs,
    read_benchmark_sums,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.scene_export import (
    verify_scene_archive_extension,
    write_scene_archive_extension,
)
from src.tennis_scene.pipeline.storage.scene_index import (
    assert_current_component_lineage,
)
from src.tennis_scene.player_identity.sidecars import (
    IDENTITY_REGISTRY_SCHEMA,
    PLAYER_IDENTITY_LINKS_SCHEMA,
    PlayerIdentitySidecars,
    load_player_identity_sidecars,
)
from src.tennis_scene.player_identity_schema import (
    PLAYER_IDENTITY_FIELDS,
    PLAYER_IDENTITY_STATUSES,
)
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import write_json_atomic

GROUND_TRUTH_PATH = Path("knowledge/runs/run-i2746-cross-clip-player-id-ablation/gt_cross_clip.json")
GROUND_TRUTH_SHA256 = "830ed2e0cbfccc9e77ac8c3b5dbbb399dcd5e8a4a810098034c1ffac37661ee8"
IDENTITY_SCOPE = "meiji_4cam/video_000"
METHOD = "independent_4view_visual_gt"
REGISTRY_PATH = Path("videos/video_000/identity_registry.json")
LINKS_PATH = Path("videos/video_000/player_identity_links.json")
REGISTRY_IDS = ("player_01", "player_02", "player_03", "player_04")
MIXED_CLIP = "video_000/clip_062"
MIXED_INTERVALS = {"player_04": [0, 271], "player_02": [271, 430]}

_README = Path("README.md")
_MANIFEST = Path("manifest.json")
_SUMS = Path("SHA256SUMS")


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _ground_truth(
    path: Path, clip_ids: list[str],
) -> dict[str, list[dict[str, Any]]]:
    evidence = read_pinned_json(path, GROUND_TRUTH_SHA256)
    clips = evidence["clips"]
    if (
        evidence["schema_version"] != 1
        or evidence["identity_scope"] != IDENTITY_SCOPE
        or evidence["benchmark_version"] != "multiview-v4"
        or evidence["benchmark_manifest_sha256"] != V4_MANIFEST_SHA256
        or evidence["reid_model_independence"] is not True
        or set(evidence["player_definitions"]) != set(REGISTRY_IDS)
        or set(clips) != {clip.split("/")[1] for clip in clip_ids}
    ):
        raise ValueError("Independent player identity GT disagrees with the fixed benchmark")
    links = {}
    mixed = []
    for clip_id in clip_ids:
        clip = clips[clip_id.split("/")[1]]
        players = clip["players"]
        if clip["clip_id"] != clip_id or len(players) != len(REGISTRY_IDS):
            raise ValueError(f"Invalid GT clip ID or player count: {clip_id}")
        per_player = []
        accepted = set()
        for index, player in enumerate(players):
            if type(player["local_player_id"]) is not int or player["local_player_id"] != index:
                raise ValueError(f"GT local player IDs disagree with P-axis order: {clip_id}")
            gid, purity, intervals = (
                player["gt_global_player_id"], player["purity"], player["mixed_interval"],
            )
            if purity == "mixed" and player["status"] == "uncertain" and gid is None:
                if intervals != MIXED_INTERVALS:
                    raise ValueError(f"Unexpected mixed-track GT intervals: {clip_id}")
                mixed.append((clip_id, index))
                status, reason = "mixed_track", "upstream_mixed_track"
                frame_intervals = [
                    {"start_frame": start, "end_frame": stop, "global_player_id": identity}
                    for identity, (start, stop) in sorted(intervals.items(), key=lambda item: item[1])
                ]
            elif (
                purity == "pure" and player["status"] == "confirmed"
                and gid in REGISTRY_IDS and gid not in accepted and intervals is None
            ):
                status, reason = "accepted", METHOD
                accepted.add(gid)
                frame_intervals = []
            else:
                raise ValueError(f"Unexpected or duplicate player identity GT: {clip_id} P={index}")
            per_player.append({
                "local_player_index": index, "player_track_id": player["scene_track_id"],
                "status": status, "global_player_id": gid, "purity": purity,
                "frame_intervals": frame_intervals, "reason": reason,
            })
        links[clip_id] = per_player
    if mixed != [(MIXED_CLIP, 0)]:
        raise ValueError(f"Expected the single mixed GT node {MIXED_CLIP}/p0: got {mixed}")
    return links


def _sidecar(root: Path, path: Path, document: dict[str, Any], *, create: bool) -> dict[str, str]:
    if create:
        write_json_atomic(root / path, document)
    return {"path": path.as_posix(), "sha256": _sha256(root / path), "schema": document["schema"]}


def _identity_summary(
    root: Path, links: dict[str, list[dict[str, Any]]], *, create: bool,
) -> tuple[dict[str, Any], PlayerIdentitySidecars]:
    registry_fields = {
        "schema_version": 1, "identity_scope": IDENTITY_SCOPE,
        "registry_version": 1, "registry_ids": list(REGISTRY_IDS),
    }
    registry = {"schema": IDENTITY_REGISTRY_SCHEMA, **registry_fields}
    registry_ref = _sidecar(root, REGISTRY_PATH, registry, create=create)
    entries = [{"clip_id": clip, **p} for clip, players in links.items() for p in players]
    document = {
        "schema": PLAYER_IDENTITY_LINKS_SCHEMA, **registry_fields,
        "source": "annotation", "method": METHOD, "margin_kind": "none",
        "statuses": list(PLAYER_IDENTITY_STATUSES), "identity_registry_sha256": registry_ref["sha256"],
        "base_manifest_sha256": V4_MANIFEST_SHA256, "annotation_sha256": GROUND_TRUTH_SHA256,
        "links": entries,
    }
    links_ref = _sidecar(root, LINKS_PATH, document, create=create)
    sidecars = load_player_identity_sidecars(
        root / REGISTRY_PATH, root / LINKS_PATH,
        registry_sha256=registry_ref["sha256"], links_sha256=links_ref["sha256"],
    )
    if sidecars.registry != registry or sidecars.links != document:
        raise ValueError("Benchmark player identity sidecars disagree with pinned GT")
    counts = Counter(p["status"] for p in entries)
    return {
        **registry_fields, "source": "annotation", "method": METHOD, "margin_kind": "none",
        "nodes": len(entries), "by_status": {status: counts[status] for status in PLAYER_IDENTITY_STATUSES},
        "identity_registry": registry_ref, "player_identity_links": links_ref,
    }, sidecars


def _identity_arrays(
    players: list[dict[str, Any]], frames: int,
) -> dict[str, NDArray[Any]]:
    registry = {gid: index for index, gid in enumerate(REGISTRY_IDS)}
    indices: NDArray[np.int32] = np.full(len(players), -1, dtype=np.int32)
    statuses = np.asarray([PLAYER_IDENTITY_STATUSES.index(p["status"]) for p in players], dtype=np.uint8)
    frame_indices: NDArray[np.int32] = np.full((len(players), frames), -1, dtype=np.int32)
    for index, p in enumerate(players):
        if p["status"] == "accepted":
            indices[index] = frame_indices[index, :] = registry[p["global_player_id"]]
        for interval in p["frame_intervals"]:
            frame_indices[index, interval["start_frame"]:interval["end_frame"]] = registry[interval["global_player_id"]]
    return {
        "player_global_id_index": indices,
        "player_identity_status": statuses,
        "player_identity_score": np.zeros(len(players), dtype=np.float32),
        "player_identity_margin": np.zeros(len(players), dtype=np.float32),
        "player_frame_global_id_index": frame_indices,
    }


@dataclass(frozen=True)
class _ScenePromotion:
    row: dict[str, Any]
    index_path: Path
    base_index: dict[str, Any]
    arrays: dict[str, NDArray[Any]]
    metadata: dict[str, Any]
    archive: Path

    @property
    def base_archive(self) -> Path:
        return Path(self.row["exports"]["scene/scene"]["path"])

    def index(self, digests: dict[Path, str]) -> dict[str, Any]:
        files = {
            role: {"path": path.relative_to(self.index_path.parent).as_posix(), "sha256": digests[path]}
            for role, path in (("scene", self.archive), ("metadata", self.archive.with_suffix(".metadata.json")))
        }
        return {
            **self.base_index,
            "revision": self.base_index["revision"] + 1,
            "exports": {
                **self.base_index["exports"],
                "scene": {**self.base_index["exports"]["scene"], "files": files},
            },
        }

    def manifest_row(self, digests: dict[Path, str]) -> dict[str, Any]:
        index = self.index(digests)
        return {
            **self.row,
            "scene": {**self.row["scene"], "sha256": digests[self.index_path], "revision": index["revision"]},
            "exports": {
                f"scene/{role}": {**asset, "path": (self.index_path.parent / asset["path"]).as_posix()}
                for role, asset in index["exports"]["scene"]["files"].items()
            },
        }


def _promotions(
    base: BenchmarkInputs, indexes: dict[str, Path], links: dict[str, list[dict[str, Any]]], links_sha: str,
) -> list[_ScenePromotion]:
    promotions = []
    for row in base.manifest["clips"]:
        clip = row["clip_id"]
        index_path = indexes[clip]
        base_index = read_pinned_json(base.root / index_path, row["scene"]["sha256"])
        for asset in row["exports"].values():
            if base.files.get(Path(asset["path"])) != asset["sha256"]:
                raise ValueError(f"V4 export and SHA256SUMS disagree: {clip}")
        metadata_ref = row["exports"]["scene/metadata"]
        metadata = read_pinned_json(base.root / metadata_ref["path"], metadata_ref["sha256"])
        if metadata["scene_schema_version"] != 4 or metadata["dataset_clip_id"] != clip:
            raise ValueError(f"Unexpected base scene metadata: {clip}")
        identity = {
            "version": 1, "identity_scope": IDENTITY_SCOPE, "source": "annotation",
            "registry_version": 1, "registry_ids": list(REGISTRY_IDS),
            "statuses": list(PLAYER_IDENTITY_STATUSES), "method": METHOD, "margin_kind": "none",
            "links_manifest_sha256": links_sha, "per_player": links[clip],
        }
        export_id = document_digest({
            "scene_schema_version": 5,
            "base_archive_sha256": row["exports"]["scene/scene"]["sha256"],
            "links_manifest_sha256": links_sha,
        })
        promotions.append(_ScenePromotion(
            row, index_path, base_index, _identity_arrays(links[clip], row["frames"]),
            {**metadata, "scene_schema_version": 5, "player_identities": identity},
            index_path.parent / "exports" / export_id / "scene.npz",
        ))
    return promotions


def _write_scene(root: Path, promotion: _ScenePromotion, digests: dict[Path, str]) -> None:
    archive = root / promotion.archive
    archive.parent.mkdir()
    write_scene_archive_extension(
        root / promotion.base_archive, archive, arrays=promotion.arrays, metadata=promotion.metadata,
    )
    for path in (promotion.archive, promotion.archive.with_suffix(".metadata.json")):
        digests[path] = _sha256(root / path)
    write_json_atomic(root / promotion.index_path, promotion.index(digests))
    digests[promotion.index_path] = _sha256(root / promotion.index_path)


def _verify_scenes(
    root: Path, promotions: list[_ScenePromotion], digests: dict[Path, str],
    sidecars: PlayerIdentitySidecars,
) -> None:
    for promotion in promotions:
        index_path = root / promotion.index_path
        index = read_pinned_json(index_path, digests[promotion.index_path])
        if index != promotion.index(digests):
            raise ValueError(f"V5 scene index disagrees with the expected adoption: {index_path}")
        assert_current_component_lineage(index, index_path.parent, index["exports"]["scene"]["inputs"])
        archive = root / promotion.archive
        verify_scene_archive_extension(root / promotion.base_archive, archive, added_fields=PLAYER_IDENTITY_FIELDS)
        scene = load_scene_result(archive)
        sidecars.validate_scene(promotion.row["clip_id"], scene)
        if scene.metadata != promotion.metadata or any(
            not np.array_equal(getattr(scene, name), expected) for name, expected in promotion.arrays.items()
        ):
            raise ValueError(f"V5 scene identities disagree with the pinned GT: {index_path}")


def _files(root: Path) -> set[Path]:
    files = set()
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f"Unexpected non-regular benchmark path: {path}")
        if path.is_file():
            files.add(path.relative_to(root))
    return files


def _verify_sums(root: Path, digests: dict[Path, str]) -> None:
    # Historical revisions can share an inode more than once within the release.
    checked: dict[tuple[int, ...], str] = {}
    for path, expected in digests.items():
        file = root / path
        status = file.stat()
        key = (status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns)
        if key not in checked:
            checked[key] = _sha256(file)
        if checked[key] != expected:
            raise ValueError(f"SHA-256 mismatch: {file}")


def _manifest(
    root: Path, inputs: BenchmarkInputs, promotions: list[_ScenePromotion],
    digests: dict[Path, str], identities: dict[str, Any], shared_count: int,
) -> dict[str, Any]:
    payload = set(digests) - {_MANIFEST, _SUMS}
    return {
        **inputs.manifest,
        "benchmark_id": "meiji_4cam/multiview-v5",
        "created": "2026-11-29",
        "description": "Fixed multiview-v4 scenes with independent four-view player identity annotations.",
        "scene_schema_version": 5,
        "clips": [promotion.manifest_row(digests) for promotion in promotions],
        "base": {
            "benchmark_id": inputs.manifest["benchmark_id"],
            "manifest_sha256": V4_MANIFEST_SHA256,
            "sha256sums_sha256": V4_SUMS_SHA256,
            "v2_manifest_sha256": inputs.manifest["base"]["v2_manifest_sha256"],
            "shared_files": "hardlinks",
        },
        "provenance": {
            "method": "annotation", "identity_method": METHOD,
            "annotation_file": GROUND_TRUTH_PATH.as_posix(),
            "annotation_sha256": GROUND_TRUTH_SHA256,
        },
        "player_identities": identities,
        "totals": {
            **inputs.manifest["totals"], "files": len(payload) + 2,
            "bytes": sum((root / path).stat().st_size for path in payload),
        },
        "verification": {
            "bit_identical_v4_clips": len(promotions), "hardlinked_v4_files": shared_count,
            "new_files": len(payload) + 2 - shared_count, "sha256_entries": len(payload) + 1,
        },
    }


def _release(
    root: Path, inputs: BenchmarkInputs, indexes: dict[str, Path],
    links: dict[str, list[dict[str, Any]]], *, create: bool,
) -> dict[str, Any]:
    excluded = {_README, _MANIFEST}
    index_paths = set(indexes.values())
    shared = {
        path: digest for path, digest in inputs.files.items()
        if path not in excluded | index_paths and path.name != ".scene.lock"
    }
    if create:
        inputs.stage(root, index_paths, exclude=excluded)

    identities, sidecars = _identity_summary(root, links, create=create)
    links_sha = identities["player_identity_links"]["sha256"]
    promotions = _promotions(inputs, indexes, links, links_sha)
    expected_files = set(shared) | index_paths | {REGISTRY_PATH, LINKS_PATH, _README, _MANIFEST}
    for promotion in promotions:
        expected_files.update((promotion.archive, promotion.archive.with_suffix(".metadata.json")))

    if create:
        digests = dict(shared)
        for path in (REGISTRY_PATH, LINKS_PATH):
            digests[path] = _sha256(root / path)
        for promotion in promotions:
            _write_scene(root, promotion, digests)
        (root / _README).write_text(
            "# Meiji 4-camera multiview-v5\n\n"
            "The 69 fixed multiview-v4 clips include independent cross-clip player annotations "
            "in SceneResult v5. All original NPY members and the 47/11/11 split are preserved. "
            "The video-scope registry and identity links are under `videos/video_000/`.\n\n"
            "Run `sha256sum -c SHA256SUMS` from this directory or rebuild and verify from "
            "the repository with `.venv/bin/python -m "
            "src.tennis_scene.scripts.build_meiji_event_benchmark --version v5`.\n",
            encoding="utf-8",
        )
        digests[_README] = _sha256(root / _README)
    else:
        digests = read_benchmark_sums(root / _SUMS)
        if set(digests) != expected_files or _files(root) != expected_files | {_SUMS}:
            raise ValueError("V5 SHA256SUMS must describe every benchmark file exactly once")
        for path, digest in shared.items():
            if digests[path] != digest or not (root / path).samefile(inputs.root / path):
                raise ValueError(f"V5 benchmark changed a shared v4 file: {path}")
        _verify_sums(root, digests)

    _verify_scenes(root, promotions, digests, sidecars)
    manifest = _manifest(root, inputs, promotions, digests, identities, len(shared))
    if create:
        write_json_atomic(root / _MANIFEST, manifest)
        digests[_MANIFEST] = _sha256(root / _MANIFEST)
        if set(digests) != expected_files or _files(root) != expected_files:
            raise ValueError("Staged v5 file inventory differs from the release plan")
        (root / _SUMS).write_text(
            "".join(f"{digests[path]}  {path.as_posix()}\n" for path in sorted(digests)),
            encoding="utf-8",
        )
    elif read_pinned_json(root / _MANIFEST, digests[_MANIFEST]) != manifest:
        raise ValueError("V5 manifest disagrees with the pinned inputs and verified scenes")
    return manifest


def build_meiji_v5_benchmark(base: Path, annotations: Path, output: Path) -> dict[str, Any]:
    """Atomically publish v5 on the same filesystem as v4, or verify v5 in place."""
    base, annotations, output = base.resolve(), annotations.resolve(), output.resolve()
    if output.is_relative_to(base) or base.is_relative_to(output) or annotations.is_relative_to(output):
        raise ValueError("Use an output directory separate from the immutable inputs")
    inputs = BenchmarkInputs.read_v4(base)
    indexes = {row["clip_id"]: inputs.clip_paths(row) for row in inputs.manifest["clips"]}
    splits = inputs.manifest["splits"]
    ids = [clip_id for split in SPLIT_SIZES for clip_id in splits[split]["clip_ids"]]
    if (
        Counter(ids) != Counter(indexes.keys())
        or {split: len(splits[split]["clip_ids"]) for split in SPLIT_SIZES} != SPLIT_SIZES
    ):
        raise ValueError("Expected the disjoint pinned 47/11/11 Meiji v4 split")
    links = _ground_truth(annotations, list(indexes))
    if output.exists():
        return _release(output, inputs, indexes, links, create=False)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary)
        manifest = _release(staging, inputs, indexes, links, create=True)
        os.rename(staging, output)
    return manifest
