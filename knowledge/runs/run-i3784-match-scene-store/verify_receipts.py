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
    store = read("store-code-parity.json")
    manifest = read("manifest-verify.json")
    require(
        manifest == read("manifest-generate.json")
        and (manifest["match_id"], manifest["clips"], manifest["files"]) == ("match_001", 69, 31162)
        and manifest["manifest_sha256"] == store["match_manifest_sha256"],
        "Match manifest evidence differs",
    )
    scene = read("migrated-scenes-verified.json")
    require(scene["clips_loaded"] == 69 and scene["automatic_identity_rows"] == 276, "Scene coverage differs")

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
        web["candidate_head"] == store["current_code_commit"]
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
    require(
        three["exit_code"] == 0 and set(modes) == {"reviewed_sequence", "annotated_sequence", "auto"}
        and all(row["clips"] == 69 and row["cells"] > 0
                and row["qa_train"] > 0 and row["qa_val"] > 0 for row in modes.values()),
        "Analytics and QA coverage differs",
    )
    print(json.dumps({
        "clips": manifest["clips"],
        "files": manifest["files"],
        "non_identity_arrays": len(compared),
        "automatic_identity_rows": scene["automatic_identity_rows"],
        "web_cells": web["metric_cells"],
        "web_tables": len(tables),
        "qa_rows": {mode: row["qa_train"] + row["qa_val"] for mode, row in modes.items()},
    }, sort_keys=True))


if __name__ == "__main__":
    main()
