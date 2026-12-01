"""Inventory or annotate the retained Web tennis clips."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

from src.tasks.annotation.migration.legacy_format.contracts import read_json
from src.tasks.ball_detection.data.store import BallFrameStore
from src.utils.io import json_value, write_json_atomic

from .campaign import Campaign
from .inventory import inventory_document, read_inventory
from .labels import read_labels


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--ball-store", type=Path, required=True)
    subs = parser.add_subparsers(dest="command", required=True)
    inventory = subs.add_parser("inventory")
    inventory.add_argument("--output", type=Path, required=True)
    run = subs.add_parser("run")
    run.add_argument("--inventory", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--version", required=True)
    run.add_argument("--clip-id", action="append", required=True)
    run.add_argument("--workers", type=int, required=True)
    run.add_argument("--timeout-seconds", type=float, required=True)
    run.add_argument("--retry-reason")
    validate = subs.add_parser("validate")
    validate.add_argument("--labels", type=Path, required=True)
    return parser


def _execute(args: argparse.Namespace) -> dict[str, Any]:
    root = args.source_root.resolve(strict=True)
    store_root = args.ball_store.resolve(strict=True)
    if args.command != "validate":
        output = args.output.resolve()
        if any(output.is_relative_to(path) for path in (root, store_root)):
            raise ValueError("output must be outside the read-only source roots")
    store = BallFrameStore(store_root)
    clips = read_inventory(root, store)
    by_id = {clip.clip_id: clip for clip in clips}
    if args.command == "validate":
        labels = read_json(args.labels)
        clip_id = labels["clip_id"]
        validated = read_labels(labels, by_id[clip_id])
        return {"clip_id": validated.clip_id, "events": len(validated.events)}
    document = inventory_document(root, store, clips)
    if args.command == "inventory":
        write_json_atomic(output, document)
        return {"inventory": str(output), "clips": len(clips)}
    if args.command != "run":
        raise ValueError(f"unknown command {args.command}")
    if read_json(args.inventory) != json_value(document):
        raise ValueError("input inventory differs from the current source")
    if len(args.clip_id) != len(set(args.clip_id)):
        raise ValueError("requested clip IDs must be unique")
    if not 1 <= args.workers <= len(args.clip_id):
        raise ValueError("worker count must be between 1 and the requested clip count")
    if not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
        raise ValueError("worker timeout must be finite and positive")
    if not args.version.strip():
        raise ValueError("dataset version must be nonblank")
    if args.retry_reason is not None and not args.retry_reason.strip():
        raise ValueError("retry reason must be nonblank")
    repo = Path(__file__).resolve().parents[4]
    campaign = Campaign(
        repo,
        output,
        args.version,
        args.workers,
        args.timeout_seconds,
        args.retry_reason,
    )
    report = campaign.run(
        [by_id[clip_id] for clip_id in args.clip_id], store, args.inventory
    )
    return {
        "manifest": str(output / "manifest.json"),
        "report": str(output / "report.json"),
        "completed_clips": report["completed_clips"],
    }


def main() -> int:
    import json

    try:
        result = _execute(_parser().parse_args())
    except (ValueError, OSError, KeyError) as exc:
        print(f"web_events: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
