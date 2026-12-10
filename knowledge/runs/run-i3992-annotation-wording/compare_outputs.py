"""Compare the two isolated analysis and Web builds after applying the recorded input mapping."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Any

from rebind import WORDING

from src.tennis_scene.analytics.ingest.match_reader import read_annotated_match
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.pipeline.provenance.source_identity import source_commit
from src.tennis_web.backend.match_list import projection_version
from src.utils.io import write_json_atomic
from src.utils.paths import PROJECT_ROOT

TIMESTAMPS = {"created_at", "updated_at", "generated_at", "imported_at"}
SHA_PINS = {
    "outcome-gt.json": ("gt_sha256",),
    "positioning.json": ("input_sha256",),
    "statistics.json": ("generation",),
}
SHA256 = re.compile(r"[0-9a-f]{64}")
SCENE_PINS = ("annotation_provenance", "event_detection", "scene_index", "scene_metadata", "scene_npz")
RETIRED_PINS = {
    "annotation_benchmark_sha256", "annotation_schema_sha256", "initial_annotation_sha256", "source_annotation_sha256",
}


def read(root: Path, name: str) -> Any:
    return json.loads((root / name).read_bytes())


def rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return [json.loads(line[0]) for line in csv.reader(stream)]


def table_counts(root: Path) -> dict[str, int]:
    with (root / "table-counts.tsv").open(encoding="utf-8", newline="") as stream:
        entries = list(csv.DictReader(stream, delimiter="\t"))
    counts = {row["table"]: int(row["rows"]) for row in entries}
    with (root / "tables.tsv").open(encoding="utf-8", newline="") as stream:
        declared = {f"{schema}.{table}" for schema, table in csv.reader(stream, delimiter="\t")}
    saved = {table.stem for table in (root / "tables").glob("*.csv")}
    if not counts or len(entries) != len(counts) or counts.keys() != declared or counts.keys() != saved:
        raise ValueError("The database list, row counts and exported tables disagree")
    return counts


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def add_mapping(mapping: dict[str, str], before: str, after: str) -> None:
    if before != after and mapping.setdefault(before, after) != after:
        raise ValueError("A provenance value has multiple candidate values")


def replacements(receipt: dict[str, Any], left: Path, right: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for old, new in receipt["files"].values():
        if old is not None and new is not None:
            add_mapping(result, old, new)
    for pins in receipt["scene_pins"].values():
        for field in ("event_component", "scene_metadata"):
            add_mapping(result, *pins[field])
    for paths in receipt["archive_paths"].values():
        add_mapping(result, paths["archive"], paths["after_archive"])
    for file, fields in SHA_PINS.items():
        before, after = read(left, file), read(right, file)
        for field in fields:
            add_mapping(result, before[field], after[field])
    return result


def normalize(value: Any, mapping: dict[str, str], *, rewrite_text: bool = False) -> Any:
    if isinstance(value, list):
        return [normalize(item, mapping, rewrite_text=rewrite_text) for item in value]
    if isinstance(value, dict):
        return {mapping.get(key, key): normalize(item, mapping, rewrite_text=rewrite_text)
                for key, item in value.items() if key not in TIMESTAMPS}
    if isinstance(value, str):
        text = mapping.get(value, value)
        if rewrite_text:
            for old, new in WORDING.items():
                text = text.replace(old, new)
        return text
    return value


def derived_pins(
    before: Path, after: Path, mapping: dict[str, str], receipt: dict[str, Any],
) -> dict[str, list[str]]:
    c16_paths = [root / "player-observations.json" for root in (before, after)]
    c16 = [path.read_bytes() for path in c16_paths]
    if normalize(json.loads(c16[0]), mapping) != json.loads(c16[1]):
        raise ValueError("C16 player observations changed outside the recorded match and scene pins")

    c16_hashes = [sha256(raw).hexdigest() for raw in c16]
    sequence_hashes = []
    for root, c16_hash, side in zip((before, after), c16_hashes, ("baseline", "candidate"), strict=True):
        sequence, = rows(root / "tables/public.match_sequence_runs.csv")
        ingest, = rows(root / "tables/public.ingest_runs.csv")
        pins = sequence["input_pins"]
        for key, digest in receipt[side].items():
            if pins[f"reconstruction_{key}"] != digest:
                raise ValueError(f"The {side} DB was built against a different reconstruction inventory")
        input_hash = digest_json({
            "version": sequence["result_version"], "settings": sequence["settings"], "pins": pins,
        })
        if (pins["c16"] != c16_hash or sequence["input_sha256"] != input_hash
                or ingest["derived_inputs_sha256"] != input_hash or ingest["summary_json"]["input_sha256"] != input_hash):
            raise ValueError("Sequence and ingest receipts do not match the generated inputs")
        sequence_hashes.append(input_hash)

    projection_hashes = [projection_version([digest]) for digest in c16_hashes]
    for pair in (c16_hashes, sequence_hashes, projection_hashes):
        add_mapping(mapping, *pair)
    return {"c16_sha256": c16_hashes, "sequence_input_sha256": sequence_hashes, "projection_sha256": projection_hashes,
            "match_checksums_sha256": [receipt[side]["checksums_sha256"] for side in ("baseline", "candidate")]}


def scene_provenance(match: Path, pins: dict[str, str]) -> dict[str, dict[str, Any]]:
    release = read_annotated_match(match, manifest_sha256=pins["manifest_sha256"])
    if release.sha256sums_sha256 != pins["checksums_sha256"]:
        raise ValueError("Database provenance refers to a different match inventory")
    return {clip.clip_id: {key: clip.provenance[key] for key in SCENE_PINS} for clip in release.clips}


def check_clip_lineage(
    left: list[dict[str, Any]], right: list[dict[str, Any]], roots: tuple[Path, Path],
    receipt: dict[str, Any], retirements: dict[str, Any], mapping: dict[str, str],
) -> dict[str, Any]:
    original = scene_provenance(roots[0], receipt["baseline"])
    candidate = scene_provenance(roots[1], receipt["candidate"])
    if original.keys() != candidate.keys():
        raise ValueError("The staged match has a different clip inventory")
    right_by_clip = {row["clip_id"]: row for row in right}
    if len(left) != len(original) or {row["clip_id"] for row in left} != original.keys():
        raise ValueError("The DB clip rows do not cover the match")
    for row in left:
        clip = row["clip_id"]
        a, b = original[clip], candidate[clip]
        old_meta, new_meta = row["metadata_json"], right_by_clip[clip]["metadata_json"]
        if {key: old_meta[key] for key in SCENE_PINS} != a or {key: new_meta[key] for key in SCENE_PINS} != b:
            raise ValueError(f"DB lineage does not match the adopted scene for {clip}")

        expected = normalize(a, mapping)
        event_fields = ("artifact_id", "execution_key", "path")
        expected["event_detection"].update({key: b["event_detection"][key] for key in event_fields})
        expected["scene_metadata"]["path"] = b["scene_metadata"]["path"]
        expected["scene_index"]["revision"] += 2
        expected["annotation_provenance"]["code_commit"] = receipt["source_head"]
        for key in RETIRED_PINS:
            if not SHA256.fullmatch(expected["annotation_provenance"].pop(key)):
                raise ValueError(f"Unexpected legacy hash in the annotation provenance for {clip}")
        if expected != b:
            raise ValueError(f"Unexpected adopted-scene provenance change for {clip}")

        proof = retirements["clips"][clip]
        removed_path = a["event_detection"]["path"]
        for label, side in (("before", a), ("after", b)):
            for role, key in (("event_component", "event_detection"), ("scene_metadata", "scene_metadata"),
                              ("scene_archive", "scene_npz")):
                record = {field: side[key][field] for field in ("path", "sha256")}
                if proof[label][role] != record:
                    raise ValueError(f"Recorded {role} lineage disagrees with the adopted scene for {clip}")
        if (receipt["files"][removed_path] != [a["event_detection"]["sha256"], None]
                or (roots[1] / removed_path).exists()
                or any(proof["previous_annotation_hashes"][key] != a["annotation_provenance"][key] for key in RETIRED_PINS)):
            raise ValueError(f"Recorded historical annotation lineage disagrees with the source for {clip}")
        old_meta.update(b)
    return {"clips_checked": len(left), "index_revision_increment": 2, "recorded_legacy_hash_fields": sorted(RETIRED_PINS)}


def check_publication(
    left: list[dict[str, Any]], right: list[dict[str, Any]],
    tables: dict[str, int], projection_hashes: list[str],
) -> dict[str, Any]:
    a, = left
    b, = right
    first, second = a["input_revision"], b["input_revision"]
    old_fingerprints, new_fingerprints = a["input_fingerprints"], b["input_fingerprints"]
    names = first["tables"].keys()
    if (names != second["tables"].keys() or names != old_fingerprints.keys() or names != new_fingerprints.keys()
            or any(f"public.{name}" not in tables for name in names)
            or [first["projection"], second["projection"]] != projection_hashes):
        raise ValueError("Published-match scopes or projection versions disagree with their inputs")
    versions_changed = []
    fingerprints_changed = []
    for name in sorted(names):
        old_ids, old_versions = first["tables"][name]
        new_ids, new_versions = second["tables"][name]
        old_fp, new_fp = old_fingerprints[name], new_fingerprints[name]
        if old_ids != new_ids or not all(SHA256.fullmatch(value) for value in (
            old_ids, new_ids, old_versions, new_versions, old_fp, new_fp,
        )):
            raise ValueError(f"Published row inventory changed for {name}")
        if old_versions != new_versions:
            versions_changed.append(name)
        if old_fp != new_fp:
            fingerprints_changed.append(name)
        # xmin and content fingerprints cover each independently built table. Its exported rows are checked below.
        first["tables"][name] = [old_ids, new_versions]
        old_fingerprints[name] = new_fp
    return {"row_inventories_compared": len(names), "row_version_changes": versions_changed,
            "content_fingerprint_changes": fingerprints_changed}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("baseline", "candidate", "match", "stage", "output"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    args = parser.parse_args()
    receipt = read(args.stage, "receipt.json")
    retirements = read(args.stage, "retirements.json")
    before, after = args.baseline, args.candidate
    commit = receipt["source_head"]
    if source_commit() != commit or any((root / "implementation-head").read_text().strip() != commit for root in (before, after)):
        raise ValueError("Both builds must use the pinned main checkout")
    mapping = replacements(receipt, before, after)
    csv.field_size_limit(sys.maxsize)
    derived = derived_pins(before, after, mapping, receipt)
    counts = table_counts(before)
    if counts != table_counts(after):
        raise ValueError("The database table inventory or row counts differ")

    sys.path.insert(0, str(PROJECT_ROOT / "knowledge/runs/run-i3784-match-scene-store"))
    from compare_web import compare_values, metrics

    table_report = {}
    provenance = {"derived_pins": derived}
    for table, count in sorted(counts.items()):
        left, right = (rows(root / "tables" / f"{table}.csv") for root in (before, after))
        if len(left) != count or len(right) != count:
            raise ValueError(f"The exported rows disagree with the count for {table}")
        if table == "public.clips":
            provenance["scene"] = check_clip_lineage(
                left, right, (args.match.resolve(), (args.stage / "match_001").resolve()), receipt, retirements, mapping,
            )
        if table == "public.published_match_summaries":
            provenance["publication"] = check_publication(left, right, counts, derived["projection_sha256"])
        left = [normalize(row, mapping, rewrite_text=True) for row in left]
        right = [normalize(row, {}) for row in right]
        ids_match = None
        for primary in ("id", "match_context_id"):
            if left and all(primary in row for row in left + right):
                a, b = ([row[primary] for row in result] for result in (left, right))
                if len(set(a)) == len(a) and len(set(b)) == len(b):
                    ids_match = set(a) == set(b)
                    left.sort(key=lambda row: canonical(row[primary]))
                    right.sort(key=lambda row: canonical(row[primary]))
                    break
        else:
            left.sort(key=canonical)
            right.sort(key=canonical)
        differences: Counter[str] = Counter()
        compare_values(left, right, "rows", differences)
        table_report[table] = {
            "count": len(left), "row_ids_equal": ids_match, "different_fields": dict(differences),
        }

    baseline_stats = normalize(read(before, "statistics.json"), mapping, rewrite_text=True)
    candidate_stats = normalize(read(after, "statistics.json"), {})
    cells = metrics(baseline_stats["metric_snapshots"], candidate_stats["metric_snapshots"])
    stat_fields: Counter[str] = Counter()
    api_fields: Counter[str] = Counter()
    compare_values(baseline_stats, candidate_stats, "statistics", stat_fields)
    compare_values(normalize(read(before, "verify-api.json"), mapping, rewrite_text=True),
                   normalize(read(after, "verify-api.json"), {}), "api", api_fields)
    result = {
        "source_head": commit, "tables": table_report, "metric_cells": cells,
        "statistics_field_differences": dict(stat_fields), "api_field_differences": dict(api_fields),
        "provenance": provenance,
    }
    write_json_atomic(args.output, result)
    if (cells["added"] or cells["removed"] or any(cells["changed_snapshot_fields"].values())
            or any(row["row_ids_equal"] is False for row in table_report.values())
            or stat_fields or api_fields or any(row["different_fields"] for row in table_report.values())):
        raise ValueError("The two builds have differences after the recorded replacements")
    print(f"Compared {len(table_report)} tables and {cells['common']} statistic cells", flush=True)


if __name__ == "__main__":
    main()
