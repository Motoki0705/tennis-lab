"""Recheck the fixed #3136 partial publication and its saved receipts."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reference(root: Path, receipt: dict[str, str]) -> Path:
    path = root / receipt["path"]
    require(digest(path) == receipt["sha256"], f"Hash differs for {path}")
    return path


def document(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_bytes())
    require(isinstance(value, dict), f"Expected a JSON object at {path}")
    return value


def verify(dataset: Path, campaign: Path) -> dict[str, Any]:
    metrics = document(Path(__file__).with_name("metrics.json"))
    manifest_path = dataset / "manifest.json"
    require(
        digest(manifest_path) == metrics["manifest_sha256"],
        "Published manifest changed",
    )
    manifest = document(manifest_path)
    require(
        manifest["version"] == "web-events-v1" and manifest["partial"] is True,
        "Wrong dataset",
    )
    report = document(reference(dataset, manifest["report"]))
    reference(dataset, manifest["data_card"])
    reference(dataset, manifest["labels_schema_file"])
    provenance = manifest["campaign"]
    inventory = document(reference(campaign, provenance["inventory.json"]))
    plan = document(reference(campaign, provenance["plan.json"]))
    stop = document(reference(campaign, provenance["stopped-by-parent.json"]))
    reference(campaign, provenance["launch-job.json"])
    require(manifest["stopped_at_utc"] == stop["stopped_at_utc"], "Stop time changed")

    input_rows = {row["clip_id"]: row for row in inventory["clips"]}
    states = {row["clip_id"]: row for row in report["clip_states"]}
    require(
        list(states) == plan["clip_ids"] and states.keys() == input_rows.keys(),
        "Incomplete stop ledger",
    )
    require(len(states) == manifest["target_clips"] == 1034, "Wrong target count")
    dispositions = Counter(row["state"] for row in states.values())
    require(dispositions == metrics["state_counts"], "Stop counts changed")
    confirmed = {key for key, row in states.items() if row["state"] == "confirmed"}
    require(
        manifest["exclusions"]
        == [row for key, row in states.items() if key not in confirmed],
        "Manifest exclusions changed",
    )
    require(
        len(confirmed) == stop["labels_json"] == manifest["completed_clips"],
        "Wrong confirmed count",
    )

    result_rows = {}
    for ref in report["results"]:
        row = document(reference(campaign, ref))
        clip_id = row["clip_id"]
        require(
            clip_id in confirmed and clip_id not in result_rows,
            "Unexpected review result",
        )
        result_rows[clip_id] = row
        for stage in ("evidence", "primary", "audit", "adjudication", "overlay"):
            if row[stage] is not None:
                reference(campaign, row[stage])
        for normalization in row.get("normalization", []):
            reference(campaign, normalization)
    require(result_rows.keys() == confirmed, "Missing review result")

    expected = {
        "train": ("sft/train", "sft_training"),
        "val": ("sft/val", "sft_validation"),
        "test": ("evaluation/test", "evaluation_only"),
    }
    classes: dict[str, Counter[str]] = {}
    sizes = {}
    files = set()
    adopted = set()
    videos: dict[str, str] = {}
    for row in inventory["clips"]:
        require(
            videos.setdefault(row["youtube_id"], row["split"]) == row["split"],
            "Source video crosses splits",
        )
    for split, (folder, use) in expected.items():
        split_path = reference(dataset, manifest["splits"][split])
        header = document(split_path)
        require(
            split_path == dataset / folder / "manifest.json",
            "Unexpected split location",
        )
        require(header["split"] == split and header["use"] == use, "Invalid split use")
        classes[split] = Counter()
        sizes[split] = len(header["clips"])
        for row in header["clips"]:
            clip_id = row["clip_id"]
            source = input_rows[clip_id]
            require(
                clip_id not in adopted and clip_id in confirmed,
                f"Unexpected label {clip_id}",
            )
            adopted.add(clip_id)
            require(source["split"] == row["split"] == split, f"Wrong split {clip_id}")
            path = reference(split_path.parent, row["labels"])
            files.add(path)
            require(
                row["labels"] == result_rows[clip_id]["labels"],
                f"Label receipt differs {clip_id}",
            )
            reference(campaign, result_rows[clip_id]["labels"])
            label = document(path)
            require(
                label["clip_id"] == clip_id and label["split"] == split,
                f"Wrong label identity {clip_id}",
            )
            require(
                label["source_ball_annotation_sha256"]
                == source["ball_annotation_sha256"],
                "Source hash differs",
            )
            require(
                all(event["sport"] == "tennis" for event in label["events"]),
                "Wrong event sport",
            )
            classes[split].update(event["subtype"] for event in label["events"])
    require(
        adopted == confirmed and files == set(dataset.rglob("labels.json")),
        "Unexpected label inventory",
    )
    require(sizes == metrics["confirmed_by_split"], "Confirmed split counts changed")
    require(
        classes
        == {key: Counter(value) for key, value in report["class_by_split"].items()},
        "Wrong class counts",
    )

    tokens: Counter[str] = Counter()
    for row in report["attempts"]:
        tokens.update(row["usage"] or {})
        if row["result_sha256"] is not None:
            reference(
                campaign,
                {"path": f"{row['path']}/result.json", "sha256": row["result_sha256"]},
            )
    require(
        len(report["attempts"]) == metrics["attempt_count"], "Attempt count changed"
    )
    require(tokens == metrics["tokens"], "Token totals changed")
    return {
        "manifest_sha256": digest(manifest_path),
        "verified_labels": len(adopted),
        "verified_overlays": len(result_rows),
        "confirmed_by_split": sizes,
        "adopted_events": sum(sum(counts.values()) for counts in classes.values()),
        "verified_attempts": len(report["attempts"]),
        "class_by_split": classes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--campaign", required=True, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            verify(args.dataset, args.campaign), ensure_ascii=False, sort_keys=True
        )
    )
