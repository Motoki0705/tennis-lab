"""Verify the migration, Web comparison and analytics receipts in this bundle."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from re import fullmatch
from typing import Any

EVIDENCE = Path(__file__).resolve().parent / "evidence"


def read(name: str) -> dict[str, Any]:
    return json.loads((EVIDENCE / name).read_bytes())


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def main() -> None:
    source = read("verified-bytes.json")
    require(not source["errors"] and source["unique_files"] == 35791, "Source file evidence differs")
    review = read("review-repair.json")
    manifest = read("manifest-verify.json")
    require(
        manifest == read("manifest-generate.json")
        and (manifest["match_id"], manifest["clips"], manifest["files"]) == ("match_001", 69, 36599)
        and manifest["manifest_sha256"] == review["match_manifest_sha256"],
        "Match manifest evidence differs",
    )
    scene = read("migrated-scenes-verified.json")
    require(scene["clips_loaded"] == 69 and scene["automatic_identity_rows"] == 276, "Scene coverage differs")

    audit = read("restored-store-audit.json")
    require(
        audit["multiview_inputs_matching"] == audit["pipeline_configs_matching"] == 69
        and audit["legacy_entries"] == 0
        and sum(audit["document_counts"].values()) == 3407
        and not any(row["section"] in {"descriptor", "payload"} for row in audit["writer_key_differences"]),
        "Scene audit differs",
    )
    with (EVIDENCE / "restored-input-pins.csv").open(encoding="utf-8", newline="") as stream:
        pin_rows = list(csv.DictReader(stream))
    require(
        len(pin_rows) == len({row["clip_id"] for row in pin_rows}) == 69
        and all(fullmatch(r"[0-9a-f]{64}", value) is not None
                for row in pin_rows for key, value in row.items() if key != "clip_id"),
        "Fixed scene input references differ",
    )
    annotations = read("restored-input-sha256.json")
    require(
        annotations["unchanged_files"] == {"ai_annotation": 138, "human_annotation": 4, "evaluation": 3}
        and Counter(path.split("/", 1)[0] for path in annotations["files"]) == annotations["unchanged_files"]
        and all(fullmatch(r"[0-9a-f]{64}", value) is not None for value in annotations["files"].values())
        and annotations["previous_web_event_pins_matching"] == 69,
        "Match input checksums differ",
    )
    storage = read("restored-storage.json")
    require(
        storage["before"]["files"] == 36531 and storage["after"]["files"] == manifest["files"] + 1
        and sum(storage["actual_writes"]["bytes"].values()) <= sum(storage["planned_writes"]["bytes"].values()) <= 5_000_000_000
        and storage["prior_growth"]["counts"]["adopted_exports"] == 69,
        "Relocation write evidence differs",
    )

    require(
        review["storage_before"]["files"] == review["storage_after"]["files"] == manifest["files"] + 1
        and sum(review["actual_writes"]["files"].values()) == 140
        and sum(review["actual_writes"]["bytes"].values()) == 18_413_963
        and sum(review["actual_writes"]["bytes"].values()) <= sum(review["planned_writes"]["bytes"].values()) <= 5_000_000_000,
        "Review write evidence differs",
    )

    member_counts: Counter[str] = Counter()
    compared = set()
    for path in sorted(EVIDENCE.glob("array-sha256-*.csv")):
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                clip, member = row["clip_id"], row["array"]
                digest = row["published_sha256"]
                require(
                    (clip, member) not in compared and fullmatch(r"[0-9a-f]{64}", digest) is not None
                    and digest == row["match_sha256"],
                    f"Array provenance differs for {clip}/{member}",
                )
                compared.add((clip, member))
                member_counts[member] += 1
    require(
        len(compared) == scene["non_identity_arrays"] == 2484
        and member_counts == scene["identical_by_array"]
        and len({clip for clip, _ in compared}) == 69,
        "Scene array coverage differs",
    )

    comparison = read("web-latest-verified-vs-control.json")
    cells = comparison["metric_cells"]
    require(
        comparison["clips"] == [69, 69]
        and comparison["statistics_cells"] == [3412, 3412]
        and len(set(comparison["statistics_versions"])) == 1
        and (cells["common"], cells["added"], cells["removed"]) == (3412, 0, 0)
        and all(value == 0 for value in cells["changed_snapshot_fields"].values())
        and cells["changed_filter_provenance"]["confirmation_evidence"] == 0,
        "Same-code statistics comparison differs",
    )
    tables = comparison["tables"]
    require(
        len(tables) == 14 and all(
            table["rows_before"] == table["rows_after"]
            and not table["row_ids_removed"] and not table["row_ids_added"]
            for table in tables.values()
        ),
        "Web table inventory differs",
    )
    projection = tables["published_match_summaries"]["inputs"]
    terms = projection["projection_version"]
    inputs = comparison["inputs"]
    require(
        len(projection["tables"]) == 23
        and all(table["present_before"] and table["present_after"] and table["physical_row_ids_equal"]
                for table in projection["tables"].values())
        and terms["before_terms"][:-1] == terms["after_terms"][:-1]
        and not inputs["projection_row_id_differences"]
        and len(inputs["positioning_byte_identical_tables"]) == 9
        and len(inputs["positioning_changed_tables"]) == 14,
        "Web projection and positioning inputs differ",
    )
    web = read("web-latest-verified.json")
    require(
        web["candidate_head"] == review["implementation_head"]
        and web["candidate_exit_code"] == web["control_exit_code"] == 0
        and (web["clips"], web["metric_cells"], web["match_list_title"]) == (69, 3412, "match_001"),
        "Web API evidence differs",
    )
    require(
        read("web-after-main-control-vs-fixed.json")["metric_cells"]["changed_snapshot_fields"]["value"] == 727,
        "Frozen baseline evidence differs",
    )

    three = read("web-three-configurations.json")
    modes = three["modes"]
    pin = three["inputs"]["auto_settings"]
    require(
        three["exit_code"] == 0 and set(modes) == {"reviewed_sequence", "annotated_sequence", "auto"}
        and three["implementation_head"] == review["implementation_head"]
        and three["inputs"]["manifest"] == manifest["manifest_sha256"]
        and three["auto_settings_snapshot_sha256"] == pin
        and set(three["auto_settings_observed"]) == {"audit.json", "policy.json", "statistics.json fact_policy"}
        and set(three["auto_settings_observed"].values()) == {pin}
        and all(row["clips"] == 69 and row["cells"] > 0
                and row["qa_train"] > 0 and row["qa_val"] > 0 for row in modes.values()),
        "Analytics and QA coverage differs",
    )
    merged = read("post-merge-main.json")
    merged_web = merged["web_comparison"]
    require(
        merged["exit_code"] == 0 and merged["manifest"] == manifest
        and merged["standard_api_clips"] == scene["clips_loaded"]
        and merged["automatic_identity_rows"] == scene["automatic_identity_rows"]
        and merged["annotation_and_evaluation_files_matching"] == len(annotations["files"])
        and merged["scene_documents_scanned"] == sum(audit["document_counts"].values())
        and merged["pipeline_configs_matching"] == audit["pipeline_configs_matching"]
        and merged["legacy_scene_pins_matching"] == audit["multiview_inputs_matching"]
        and merged_web["implementation_diff_files"] == 0
        and merged_web["reused_candidate_head"] == web["candidate_head"]
        and merged_web["control_head"] == web["main_control_head"]
        and merged_web["statistics_cells_matching"] == web["metric_cells"]
        and merged_web["table_row_id_sets_matching"] == len(tables),
        "Merged main evidence differs",
    )
    print(json.dumps({
        "clips": manifest["clips"],
        "post_merge_main": merged["main_head"],
        "files": manifest["files"],
        "non_identity_arrays": len(compared),
        "automatic_identity_rows": scene["automatic_identity_rows"],
        "web_cells": web["metric_cells"],
        "web_tables": len(tables),
        "unchanged_input_files": len(annotations["files"]),
        "audited_scene_documents": sum(audit["document_counts"].values()),
        "qa_rows": {mode: row["qa_train"] + row["qa_val"] for mode, row in modes.items()},
    }, sort_keys=True))


if __name__ == "__main__":
    main()
