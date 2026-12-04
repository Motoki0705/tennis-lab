"""Verify fixed-seven artifact bytes, numerical deltas and normalized identities."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
from collections import Counter
from collections.abc import Callable, Iterator
from functools import cache
from pathlib import Path
from typing import Any, BinaryIO
from zipfile import ZipFile

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.pipeline.provenance.artifacts import document_digest

JSON = dict[str, Any]
Array = NDArray[Any]
RefNormalizer = Callable[[JSON], JSON]
FIELD = tuple[str, ...]
CLIPS = (
    "clip_027",
    "clip_037",
    "clip_007",
    "clip_030",
    "clip_041",
    "clip_022",
    "clip_035",
)
STORES = {
    "standard": "dataset/videos/video_000/clips/{clip}/annotations/tennis_scene",
    "multiview-input": "prefix/dataset/videos/video_000/clips/{clip}/annotations/tennis_scene",
    "multiview-pose": "prefix/candidates/video_000/{clip}",
    "multiview-tracking": "prefix/tracks/video_000/{clip}",
    "multiview-scene": "multiview/video_000/{clip}",
}
DOWNSTREAM = {"body_placement", "scene_assembly", "event_detection", "scene-export"}
CLIP_FIELDS = {
    "person_appearance_features": ("embeddings",),
    "person_tracking": ("evidence", "embeddings"),
    "player_selection": ("tracks", "evidence", "embeddings"),
}
COORDINATES = {
    "position",
    "vertices_local",
    "player_position",
    "player_kp_3d",
    "player_canonical_pose",
    "smpl_vertices_local",
    "ball_3d",
    "gvhmr_aligned_player_position",
    "gvhmr_aligned_smpl_vertices_local",
}
SOLVER_WALL = re.compile(
    r"^(?:/payload/players/diagnostics/|/payload/metadata/body_placement/|/body_placement/)"
    r"players/[^/]+/intervals/\d+/solver/(?:work|attempts/\d+/final_solve)/wall_seconds$"
)
EVENT_HEAD = {
    ("payload", "metadata", "ball_events", "provenance", "code_commit"),
    ("ball_events", "provenance", "code_commit"),
}
REF_KEYS = {"artifact_id", "execution_key", "path", "sha256", "schema", "version"}


def stamp(stat: os.stat_result) -> tuple[int, ...]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def checked_hash(path: Path, cache: dict[tuple[int, ...], str]) -> str:
    before = stamp(path.stat())
    if before not in cache:
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
            if (
                stamp(os.fstat(handle.fileno())) != before
                or stamp(path.stat()) != before
            ):
                raise ValueError(f"File changed while being verified {path}")
        cache[before] = digest
    return cache[before]


def verified_file(path: Path, checksum: str, cache: dict[tuple[int, ...], str]) -> None:
    if checked_hash(path, cache) != checksum:
        raise ValueError(f"SHA-256 does not match the store reference {path}")


def load_descriptor(
    path: Path, reference: JSON, cache: dict[tuple[int, ...], str]
) -> JSON:
    verified_file(path, reference["sha256"], cache)
    doc = json.loads(path.read_text())
    head = {key: value for key, value in doc.items() if key != "artifact_id"}
    if (
        document_digest(head) != doc["artifact_id"]
        or document_digest(doc["identity"]) != doc["execution_key"]
        or any(
            reference[field] != doc[field] for field in ("artifact_id", "execution_key")
        )
        or doc["status"] != "complete"
    ):
        raise ValueError(f"Invalid component descriptor or stored identity {path}")
    return doc


def arrays_of(doc: JSON) -> dict[FIELD, str]:
    result: dict[FIELD, str] = {}

    def visit(value: Any, keys: FIELD) -> None:
        if isinstance(value, dict):
            if set(value) == {"array"}:
                result[keys] = value["array"]
                return
            for name, child in value.items():
                visit(child, (*keys, name))
        if isinstance(value, list):
            for i, child in enumerate(value):
                visit(child, (*keys, str(i)))

    visit(doc["payload"], ())
    if set(result.values()) != set(doc["arrays"]):
        raise ValueError(f"Unaccounted array declaration in {doc['artifact_id']}")
    return result


def metric_for(node: str, keys: FIELD) -> str:
    base = node.split("/")[0]
    if CLIP_FIELDS.get(base) == keys:
        return "clip-embedding"
    if (base in DOWNSTREAM and keys[-1] in COORDINATES) or (
        base == "player_triangulation" and keys == ("skeleton", "positions")
    ):
        return "point-distance-m"
    if (base in DOWNSTREAM or base == "player_triangulation") and keys[-1] in {
        "mesh_reprojection_px",
        "reprojection_px",
        "yaw",
        "player_yaw",
        "global_orient",
        "smpl_global_orient",
        "gvhmr_aligned_player_yaw",
        "gvhmr_aligned_smpl_global_orient",
    }:
        return "diagnostic"
    return "byte-exact"


def empty_stats() -> JSON:
    return {
        "max_abs": 0.0,
        "max_point_m": 0.0,
        "different_elements": 0,
        "different_rows": 0,
        "nonfinite_differences": 0,
    }


def array_stats(blocks: Iterator[tuple[Array, Array]], mode: str, width: int) -> JSON:
    stats = empty_stats()
    for left, right in blocks:
        if left.size != right.size or left.size % width or left.dtype != right.dtype:
            raise ValueError("Unaligned array block")
        if left.tobytes() == right.tobytes():
            continue
        # Check the bytes of each element, including signed zero and nonfinite encodings.
        a = np.ascontiguousarray(left)
        b = np.ascontiguousarray(right)
        changed = np.any(
            a.view(np.uint8).reshape(a.size, a.itemsize)
            != b.view(np.uint8).reshape(b.size, b.itemsize),
            axis=1,
        )
        stats["different_elements"] += int(changed.sum())
        stats["different_rows"] += int(changed.reshape(-1, width).any(axis=1).sum())
        if a.dtype.kind not in "fiu":
            continue
        af, bf = a.astype(np.float64), b.astype(np.float64)
        finite = np.isfinite(af) & np.isfinite(bf)
        stats["nonfinite_differences"] += int(np.count_nonzero(~finite & changed))
        delta = np.zeros_like(af)
        np.subtract(bf, af, out=delta, where=finite)
        stats["max_abs"] = max(
            stats["max_abs"], float(np.max(np.abs(delta), initial=0.0))
        )
        if mode == "point-distance-m":
            stats["max_point_m"] = max(
                stats["max_point_m"],
                float(
                    np.max(np.linalg.norm(delta.reshape(-1, 3), axis=1), initial=0.0)
                ),
            )
    return stats


def compare_npy(left: Path, right: Path, shape: tuple[int, ...], mode: str) -> JSON:
    a = np.load(left, mmap_mode="r", allow_pickle=False)
    b = np.load(right, mmap_mode="r", allow_pickle=False)
    if a.shape != shape or b.shape != shape or a.dtype != b.dtype:
        raise ValueError(f"Array header does not match the pair {left} {right}")
    width = row_width(shape, mode)
    blocks = np.nditer(
        [a, b],
        flags=["external_loop", "buffered", "zerosize_ok"],
        op_flags=[["readonly", "contig"], ["readonly", "contig"]],
        order="C",
        buffersize=width * max(1, 262144 // width),
    )
    return array_stats(blocks, mode, width)


def row_width(shape: tuple[int, ...], mode: str) -> int:
    if mode == "point-distance-m":
        if not shape or shape[-1] != 3:
            raise ValueError(f"Expected 3D point triples, got {shape}")
        return 3
    return shape[-1] if mode == "clip-embedding" else 1


def assess(row: JSON) -> str | None:
    if row.get("missing") or row.get("shape_or_dtype_changed"):
        return "array missing or shape/dtype changed"
    if row.get("nonfinite_differences"):
        return "nonfinite values differ"
    if row["metric"] == "point-distance-m":
        limit = 1e-6 if row["node"] == "player_triangulation" else 1e-3
        if row["max_point_m"] > limit:
            return (
                "triangulation above 1 µm, decision pending"
                if limit == 1e-6
                else "downstream coordinates above 1 mm"
            )
    if row["metric"] == "byte-exact" and not row["byte_equal"]:
        return "exact array differs"
    return None


def compare_arrays(
    path_a: Path,
    path_b: Path,
    a: JSON,
    b: JSON,
    node: str,
    cache: dict[tuple[int, ...], str],
) -> tuple[list[JSON], dict[str, str]]:
    fields_a, fields_b = arrays_of(a), arrays_of(b)
    results, overrides = [], {}
    for keys in sorted(fields_a.keys() | fields_b.keys()):
        mode = metric_for(node, keys)
        row = {"field": "/".join(keys), "metric": mode, "node": node}
        name_a, name_b = fields_a.get(keys), fields_b.get(keys)
        ma, mb = a["arrays"].get(name_a), b["arrays"].get(name_b)
        for directory, name, desc in ((path_a, name_a, ma), (path_b, name_b, mb)):
            if desc is not None:
                verified_file(directory.with_name(name), desc["sha256"], cache)
        if ma is None or mb is None:
            row |= {"missing": "before" if ma is None else "after", "byte_equal": False}
        else:
            byte_equal = ma["sha256"] == mb["sha256"]
            shape_match = ma["dtype"] == mb["dtype"] and ma["shape"] == mb["shape"]
            row |= {
                "byte_equal": byte_equal,
                "shape_or_dtype_changed": not shape_match,
                "elements": math.prod(ma["shape"]),
            }
            if shape_match:
                row |= (
                    empty_stats()
                    if byte_equal
                    else compare_npy(
                        path_a.with_name(name_a),
                        path_b.with_name(name_b),
                        tuple(ma["shape"]),
                        mode,
                    )
                )
                if (
                    mode == "clip-embedding"
                    and not byte_equal
                    and not row["nonfinite_differences"]
                ):
                    overrides[name_b] = ma["sha256"]
        row["finding"] = assess(row)
        results.append(row)
    return results, overrides


def short_file_hash(tracked: JSON) -> str:
    serialized = json.dumps(
        tracked, ensure_ascii=False, sort_keys=True, allow_nan=False
    )
    return hashlib.sha256(serialized.encode()).hexdigest()


def normal_form(
    value: Any,
    head: str,
    ref: RefNormalizer,
    changes: list[str],
    keys: FIELD = (),
) -> Any:
    if isinstance(value, dict):
        if value.keys() >= REF_KEYS:
            replacement = ref(value)
            if replacement != value:
                changes.append("references/" + "/".join(keys))
            return replacement
        return {
            key: normal_form(child, head, ref, changes, (*keys, key))
            for key, child in value.items()
        }
    if isinstance(value, list):
        return [
            normal_form(child, head, ref, changes, (*keys, str(i)))
            for i, child in enumerate(value)
        ]
    pointer = "/" + "/".join(keys)
    if SOLVER_WALL.fullmatch(pointer):
        if not isinstance(value, (int, float)):
            raise ValueError(f"Invalid solver timing at {pointer}")
        changes.append(pointer)
        return 0.0
    if keys in EVENT_HEAD:
        if value != head:
            raise ValueError(f"Unexpected recorded code revision at {pointer}: {value}")
        changes.append(pointer)
        return "normalized-code-revision"
    return value


def normalizer(
    docs: dict[str, JSON],
    head: str,
    overrides: dict[str, dict[str, str]],
) -> Callable[[str], tuple[JSON, list[str]]]:
    ongoing: set[str] = set()

    def ref(value: JSON) -> JSON:
        old = value["artifact_id"]
        parent = docs.get(old)
        if parent is None:
            return value
        if value["execution_key"] != parent["execution_key"] or value[
            "sha256"
        ] != short_file_hash(parent):
            raise ValueError(f"Inconsistent nested reference for {old}")
        current, _ = normalize(old)
        if current == parent:
            return value
        new = current["artifact_id"]
        return value | {
            "artifact_id": new,
            "execution_key": current["execution_key"],
            "path": "/".join(
                new if part == old else part for part in value["path"].split("/")
            ),
            "sha256": short_file_hash(current),
        }

    @cache
    def normalize(artifact_id: str) -> tuple[JSON, list[str]]:
        if artifact_id in ongoing:
            raise ValueError(f"Cyclic component reference at {artifact_id}")
        ongoing.add(artifact_id)
        changes: list[str] = []
        current = normal_form(docs[artifact_id], head, ref, changes)
        for name, digest in overrides.get(artifact_id, {}).items():
            current["arrays"][name]["sha256"] = digest
            changes.append(f"/arrays/{name}/sha256")
        del current["artifact_id"]
        current["execution_key"] = document_digest(current["identity"])
        current["artifact_id"] = document_digest(current)
        ongoing.remove(artifact_id)
        return current, changes

    return normalize


def differences(a: Any, b: Any, keys: FIELD = ()) -> Iterator[str]:
    if (
        isinstance(a, dict)
        and isinstance(b, dict)
        and not a.keys() & b.keys() >= REF_KEYS
    ):
        for key in sorted(a.keys() | b.keys()):
            if key not in a or key not in b:
                yield "/".join((*keys, key))
            else:
                yield from differences(a[key], b[key], (*keys, key))
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (left, right) in enumerate(zip(a, b, strict=True)):
            yield from differences(left, right, (*keys, str(i)))
    elif a != b:
        yield "/".join(keys)


def headers(stream: BinaryIO) -> tuple[tuple[int, ...], bool, np.dtype[Any]]:
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError(f"Unexpected npy version in export {version}")
    if dtype.hasobject:
        raise ValueError("Object array in scene export")
    return shape, fortran, dtype


def zip_blocks(
    a: BinaryIO, b: BinaryIO, elements: int, width: int, dtype: np.dtype[Any]
) -> Iterator[tuple[Array, Array]]:
    block_items = width * max(1, 262144 // width)
    for remaining in range(elements, 0, -block_items):
        size = min(remaining, block_items) * dtype.itemsize
        left, right = a.read(size), b.read(size)
        if len(left) != size or len(right) != size:
            raise ValueError("Truncated array in scene export")
        yield np.frombuffer(left, dtype=dtype), np.frombuffer(right, dtype=dtype)
    if a.read(1) or b.read(1):
        raise ValueError("Trailing bytes in scene export array")


def compare_export(
    a: Path,
    b: Path,
    same_archive: bool,
) -> list[JSON]:
    result = []
    with ZipFile(a) as before, ZipFile(b) as after:
        names_a, names_b = set(before.namelist()), set(after.namelist())
        if len(names_a) != len(before.namelist()) or len(names_b) != len(
            after.namelist()
        ):
            raise ValueError("Duplicate export members")
        for member in sorted(names_a | names_b):
            field = Path(member).stem
            mode = metric_for("scene-export", (field,))
            row = {"node": "scene-export", "field": field, "metric": mode}
            if member not in names_a or member not in names_b:
                row |= {
                    "byte_equal": False,
                    "missing": "before" if member not in names_a else "after",
                }
            else:
                with before.open(member) as left, after.open(member) as right:
                    shape, fortran, dtype = headers(left)
                    compatible = headers(right) == (shape, fortran, dtype)
                    left_header_size, right_header_size = left.tell(), right.tell()
                    left.seek(0)
                    right.seek(0)
                    headers_match = left.read(left_header_size) == right.read(
                        right_header_size
                    )
                    row |= {
                        "elements": math.prod(shape),
                        "shape_or_dtype_changed": not compatible,
                        "byte_equal": same_archive,
                    }
                    if compatible:
                        width = row_width(shape, mode)
                        if fortran and width > 1:
                            raise ValueError(
                                f"Unsupported Fortran-ordered vector export {member}"
                            )
                        row |= (
                            empty_stats()
                            if same_archive
                            else array_stats(
                                zip_blocks(left, right, row["elements"], width, dtype),
                                mode,
                                width,
                            )
                        )
                        row["byte_equal"] = (
                            headers_match and not row["different_elements"]
                        )
            row["finding"] = assess(row)
            result.append(row)
    return result


def grouped_results(arrays: list[JSON]) -> list[JSON]:
    summary: dict[tuple[str, str, str], JSON] = {}
    for row in arrays:
        key = row["route"], row["node"].split("/")[0], row["field"]
        data = summary.setdefault(
            key,
            {
                "route": key[0],
                "node": key[1],
                "field": key[2],
                "metric": row["metric"],
                "pairs": 0,
                "byte_equal": 0,
                "max_abs": 0.0,
                "max_point_m": 0.0,
                "different_rows": 0,
                "different_elements": 0,
                "findings": 0,
            },
        )
        data["pairs"] += 1
        data["byte_equal"] += int(row["byte_equal"])
        for name in ("different_rows", "different_elements"):
            data[name] += row.get(name, 0)
        for name in ("max_abs", "max_point_m"):
            data[name] = max(data[name], row.get(name, 0.0))
        data["findings"] += int(row["finding"] is not None)
    return list(summary.values())


def load_clip(
    run: Path,
    arm: str,
    clip: str,
    cache: dict[tuple[int, ...], str],
) -> tuple[
    dict[str, JSON],
    dict[tuple[str, str], tuple[Path, JSON]],
    dict[str, tuple[Path, JSON]],
]:
    docs: dict[str, JSON] = {}
    components = {}
    exports = {}
    for route, pattern in STORES.items():
        directory = run / arm / pattern.format(clip=clip)
        index = json.loads((directory / "scene.json").read_text())
        for node, reference in index["artifacts"].items():
            path = directory / reference["path"]
            docs[reference["artifact_id"]] = load_descriptor(path, reference, cache)
            components[route, node] = path, reference
        if index["exports"]:
            exports[route] = directory, index["exports"]["scene"]
    return docs, components, exports


def changed_reasons(a: JSON, b: JSON) -> list[str]:
    return sorted(
        {
            "/".join(path.split("/")[:2])
            for path in differences(
                {
                    k: v
                    for k, v in a.items()
                    if k not in {"artifact_id", "execution_key"}
                },
                {
                    k: v
                    for k, v in b.items()
                    if k not in {"artifact_id", "execution_key"}
                },
            )
        }
    )


def normalization_kind(path: str) -> str:
    if path.startswith("references/"):
        return "references_to_recomputed_artifacts"
    if path.startswith("/arrays/"):
        return "clip_reid_embedding_hash"
    if path.endswith("/solver/work/wall_seconds"):
        return "solver_work_wall_seconds"
    if path.endswith("/final_solve/wall_seconds"):
        return "solver_final_solve_wall_seconds"
    return "ball_events_provenance_code_commit"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run = args.run_dir
    execution = json.loads((run / "execution.json").read_text())
    heads = execution["heads"]
    array_rows: list[JSON] = []
    id_rows: list[JSON] = []
    exports_metadata: list[JSON] = []
    cache: dict[tuple[int, ...], str] = {}
    for clip in CLIPS:
        a, ia, ea = load_clip(run, "before", clip, cache)
        b, ib, eb = load_clip(run, "after", clip, cache)
        if ia.keys() != ib.keys() or ea.keys() != eb.keys():
            raise ValueError(f"Different components or export routes in {clip}")
        overrides: dict[str, dict[str, str]] = {}
        for route, node in sorted(ia):
            pa, ra = ia[route, node]
            pb, rb = ib[route, node]
            rows, updated = compare_arrays(
                pa, pb, a[ra["artifact_id"]], b[rb["artifact_id"]], node, cache
            )
            array_rows.extend({"route": route, "clip": clip} | row for row in rows)
            if updated:
                overrides[rb["artifact_id"]] = updated
        normalize_a, normalize_b = (
            normalizer(a, heads["before"], {}),
            normalizer(b, heads["after"], overrides),
        )
        for route, node in sorted(ia):
            before_id, after_id = (
                ia[route, node][1]["artifact_id"],
                ib[route, node][1]["artifact_id"],
            )
            left, ca = normalize_a(before_id)
            right, cb = normalize_b(after_id)
            id_rows.append(
                {
                    "route": route,
                    "clip": clip,
                    "node": node,
                    "before_id": before_id,
                    "after_id": after_id,
                    "before_key": a[before_id]["execution_key"],
                    "after_key": b[after_id]["execution_key"],
                    "normalized_before_id": left["artifact_id"],
                    "normalized_after_id": right["artifact_id"],
                    "normalized_before_key": left["execution_key"],
                    "normalized_after_key": right["execution_key"],
                    "raw_differences": changed_reasons(a[before_id], b[after_id]),
                    "normalized_differences": changed_reasons(left, right),
                    "normalizations_before": ca,
                    "normalizations_after": cb,
                }
            )
        for route, (da, xa) in ea.items():
            db, xb = eb[route]
            files = (xa["files"], xb["files"])
            for directory, declarations in ((da, files[0]), (db, files[1])):
                for row in declarations.values():
                    verified_file(directory / row["path"], row["sha256"], cache)
            ma = json.loads((da / files[0]["metadata"]["path"]).read_text())
            mb = json.loads((db / files[1]["metadata"]["path"]).read_text())
            ca, cb = [], []
            norm_a = normal_form(ma, heads["before"], lambda ref: ref, ca)
            norm_b = normal_form(mb, heads["after"], lambda ref: ref, cb)
            metadata = list(differences(norm_a, norm_b))
            metadata_discrete = [
                key
                for key in metadata
                if key.split("/")[0] in {"track_ids", "player_sides"}
            ]
            exports_metadata.append(
                {
                    "route": route,
                    "clip": clip,
                    "differences": metadata,
                    "discrete_differences": metadata_discrete,
                    "normalizations_before": ca,
                    "normalizations_after": cb,
                }
            )
            fa, fb = files[0]["scene"], files[1]["scene"]
            rows = compare_export(
                da / fa["path"], db / fb["path"], fa["sha256"] == fb["sha256"]
            )
            array_rows.extend({"route": route, "clip": clip} | row for row in rows)
        print(clip, len(ia), "component pairs completed", flush=True)
    findings = [row for row in array_rows if row["finding"] is not None]
    records = {
        "experiment_heads": heads,
        "job": execution["job"],
        "verified_files": len(cache),
        "component_pairs": len(id_rows),
        "array_pairs": len(array_rows),
        "findings": findings,
        "arrays_by_field": grouped_results(array_rows),
        "export_metadata_discrete_differences": [
            row for row in exports_metadata if row["discrete_differences"]
        ],
        "exact_artifact_id_pairs": sum(
            row["before_id"] == row["after_id"] for row in id_rows
        ),
        "exact_execution_key_pairs": sum(
            row["before_key"] == row["after_key"] for row in id_rows
        ),
        "normalized_exact_artifact_id_pairs": sum(
            row["normalized_before_id"] == row["normalized_after_id"] for row in id_rows
        ),
        "normalized_exact_execution_key_pairs": sum(
            row["normalized_before_key"] == row["normalized_after_key"]
            for row in id_rows
        ),
        "raw_reasons": dict(
            Counter(reason for row in id_rows for reason in row["raw_differences"])
        ),
        "normalized_reasons": dict(
            Counter(
                reason for row in id_rows for reason in row["normalized_differences"]
            )
        ),
        "component_normalizations": {
            arm: dict(
                Counter(
                    normalization_kind(path)
                    for row in id_rows
                    for path in row[f"normalizations_{arm}"]
                )
            )
            for arm in heads
        },
        "export_metadata_normalizations": {
            arm: dict(
                Counter(
                    normalization_kind(path)
                    for row in exports_metadata
                    for path in row[f"normalizations_{arm}"]
                )
            )
            for arm in heads
        },
    }
    for name, value in (
        ("artifact-comparison", records),
        ("artifact-array-pairs", array_rows),
        ("artifact-identities", id_rows),
        ("artifact-export-metadata", exports_metadata),
    ):
        (run / f"{name}.json").write_text(
            json.dumps(value, indent=2, allow_nan=False) + "\n"
        )
    for route in STORES:
        with (run / f"identities-{route}.csv").open("w", newline="") as stream:
            keys = [
                field for field in id_rows[0] if not field.startswith("normalizations")
            ]
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            for row in id_rows:
                if row["route"] == route:
                    writer.writerow(
                        {
                            key: "|".join(row[key])
                            if isinstance(row[key], list)
                            else row[key]
                            for key in keys
                        }
                    )
    compact = {key: val for key, val in records.items() if key != "arrays_by_field"}
    print(json.dumps(compact, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
