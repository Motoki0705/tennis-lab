"""Summarize the two CLI reports without database IDs or host paths."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

_COLUMNS = (
    "shots.player",
    "shots.pair",
    "shots.team",
    "points.winner_team",
    "points.terminal_cause",
    "serve_attempts.result",
)


def summarize(report: dict[str, Any]) -> dict[str, Any]:
    if report["clip_count"] != 69 or report["clips_by_split"] != {
        "train": 47,
        "val": 11,
        "test": 11,
    }:
        raise ValueError("Expected the frozen Meiji v5 split")
    return {
        key: report[key]
        for key in (
            "manifest_sha256",
            "input_policy",
            "clip_count",
            "clips_by_split",
            "cell_status_counts",
            "estimate_kind_counts",
            "net_crossing_status_counts",
        )
    } | {
        "availability": {
            name: {
                field: report["availability"][name][field]
                for field in ("available", "total", "clips_available")
            }
            for name in _COLUMNS
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    release = args.output / "auto-link"
    links_path = release / "player_identity_links.json"
    links = json.loads(links_path.read_bytes())
    tracking = release / "tracking-inputs.json"
    results = {
        mode: summarize(json.loads((args.output / mode / "metrics.json").read_bytes()))
        for mode in ("gt", "auto")
    }
    results["auto_link"] = {
        "anchor_clip_id": links["anchor_clip_id"],
        "method": links["method"],
        "counts_by_status": dict(Counter(row["status"] for row in links["links"])),
        "links_sha256": hashlib.sha256(links_path.read_bytes()).hexdigest(),
        "tracking_inputs_sha256": hashlib.sha256(tracking.read_bytes()).hexdigest(),
    }
    if results["auto"]["input_policy"]["oracle_clip_boundaries"] is not True:
        raise ValueError("The fixed clips require oracle boundary provenance")
    if results["auto"]["availability"]["points.winner_team"]["total"] != 0:
        raise ValueError("The Auto run contains point results")
    print(json.dumps(results, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
