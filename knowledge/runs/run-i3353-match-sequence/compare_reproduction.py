"""Verify fixed C18 report bytes or compare a rerun's computational results."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from typing import Any


def stable_report(report: dict[str, Any]) -> dict[str, Any]:
    baseline = report["baseline"]
    return {
        **{
            key: value
            for key, value in report.items()
            if key not in {"baseline", "graph", "weighted", "source_head", "execution"}
        },
        "baseline": {
            **{key: value for key, value in baseline.items() if key != "timing"},
            "groups": {
                split: {
                    key: value for key, value in group.items() if key != "local_seconds"
                }
                for split, group in baseline["groups"].items()
            },
        },
        "graph": {
            key: value
            for key, value in report["graph"].items()
            if key not in {"graph_seconds", "local_seconds"}
        },
        "weighted": [
            {key: value for key, value in setting.items() if key != "inference_seconds"}
            for setting in report["weighted"]
        ],
        **(
            {
                "execution": {
                    key: value
                    for key, value in report["execution"].items()
                    if key not in {"wall_seconds", "cpu_seconds", "peak_rss_kib"}
                }
            }
            if "execution" in report
            else {}
        ),
    }


def receipts(root: Path) -> dict[str, dict[str, str]]:
    files = [root / "development.json", *sorted((root / "final").glob("*.json"))]
    if len(files) != 7:
        raise ValueError(f"{root}: expected one development and six final reports")
    result = {}
    for path in files:
        raw = path.read_bytes()
        normalized = json.dumps(
            stable_report(json.loads(raw)),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
        result[path.relative_to(root).as_posix()] = {
            "sha256": sha256(raw).hexdigest(),
            "stable_sha256": sha256(normalized).hexdigest(),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "fixed", "rerun"))
    parser.add_argument("root", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    actual = receipts(args.root)
    if args.mode == "record":
        with args.manifest.open("x", encoding="utf-8") as stream:
            json.dump({"schema_version": 1, "files": actual}, stream, indent=2)
            stream.write("\n")
        return

    expected = json.loads(args.manifest.read_text())
    if expected["schema_version"] != 1 or set(expected["files"]) != set(actual):
        parser.error("The manifest and report paths differ")
    metric = "sha256" if args.mode == "fixed" else "stable_sha256"
    mismatches = [
        path
        for path, hashes in actual.items()
        if hashes[metric] != expected["files"][path][metric]
    ]
    if mismatches:
        parser.error(f"Mismatched {metric}: {', '.join(mismatches)}")
    print(f"Verified {len(actual)} reports ({metric})")


if __name__ == "__main__":
    main()
