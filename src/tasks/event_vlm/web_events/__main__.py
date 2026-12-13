"""Inventory, annotate or publish the retained Web tennis clips."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from src.tasks.annotation.migration.legacy_format.contracts import read_json
from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    RuntimePathRoots,
)
from src.utils.io import json_value, write_json_atomic
from src.utils.paths import PROJECT_ROOT

from .campaign import Campaign
from .finalize import finalize_stopped
from .inventory import inventory_document, read_inventory
from .labels import read_labels
from .retry import RetryPolicy

PATH_BOUNDARY = NonHydraPathBoundary(
    name="event_vlm.web_events",
    fields=(
        BoundaryPathField(
            "source_root",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "ball_store",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "inventory",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "labels",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "inventory_output",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.FILE,
            required=False,
        ),
        BoundaryPathField(
            "campaign_output",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.DIRECTORY,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "evidence_cache",
            PathRole.CACHE,
            PathDirection.OUTPUT,
            PathKind.DIRECTORY,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "stopped_campaign",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "pilot_output",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "dataset_output",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.DIRECTORY,
            required=False,
        ),
    ),
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument(
        "--ball-store", type=Path, required=True, help="Web dataset root"
    )
    parser.add_argument(
        "--expected-digest", help="Required Web dataset SHA-256, if pinned"
    )
    subs = parser.add_subparsers(dest="command", required=True)
    inventory = subs.add_parser("inventory")
    inventory.add_argument("--output", type=Path, required=True)
    run = subs.add_parser("run")
    run.add_argument("--inventory", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--version", required=True)
    selection = run.add_mutually_exclusive_group(required=True)
    selection.add_argument("--clip-id", action="append")
    selection.add_argument("--all", dest="all_clips", action="store_true")
    run.add_argument("--workers", type=int, required=True)
    run.add_argument("--timeout-seconds", type=float, required=True)
    run.add_argument("--evidence-cache", type=Path)
    run.add_argument("--transient-retries", type=int, default=0)
    run.add_argument("--retry-initial-seconds", type=float, default=30.0)
    run.add_argument("--retry-max-seconds", type=float, default=240.0)
    run.add_argument("--retry-reason")
    finalize = subs.add_parser("finalize", help="publish a stopped campaign offline")
    finalize.add_argument("--campaign", type=Path, required=True)
    finalize.add_argument("--dataset", type=Path, required=True)
    finalize.add_argument("--pilot", type=Path)
    validate = subs.add_parser("validate")
    validate.add_argument("--labels", type=Path, required=True)
    return parser


def _write_inventory(path: Path, document: dict[str, Any]) -> None:
    """Publish complete bytes once. An archived inventory may pin an older schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        candidate = Path(staging) / "inventory.json"
        write_json_atomic(candidate, document)
        try:
            os.link(candidate, path)
        except FileExistsError:
            if path.read_bytes() != candidate.read_bytes():
                raise FileExistsError(
                    f"Different inventory already exists: {path}"
                ) from None


def _execute(args: argparse.Namespace) -> dict[str, Any]:
    root: Path = args.source_root.expanduser().resolve()
    web_root: Path = args.ball_store.expanduser().resolve()
    inputs = {"source_root": root, "ball_store": web_root}
    cache_root = PROJECT_ROOT
    if args.command == "inventory":
        inputs["inventory_output"] = args.output.expanduser().resolve()
        output_root = inputs["inventory_output"].parent
    elif args.command == "run":
        inputs["inventory"] = args.inventory.expanduser().resolve()
        inputs["campaign_output"] = args.output.expanduser().resolve()
        output_root = inputs["campaign_output"]
        if args.evidence_cache is not None:
            cache_root = args.evidence_cache.expanduser().resolve()
            inputs["evidence_cache"] = cache_root
    elif args.command == "finalize":
        inputs["stopped_campaign"] = args.campaign.expanduser().resolve()
        inputs["dataset_output"] = args.dataset.expanduser().resolve()
        output_root = inputs["dataset_output"].parent
        if args.pilot is not None:
            inputs["pilot_output"] = args.pilot.expanduser().resolve()
    else:
        inputs["labels"] = args.labels.expanduser().resolve()
        output_root = PROJECT_ROOT
    paths = PATH_BOUNDARY.validate(
        inputs,
        resolver=PathResolver(
            RuntimePathRoots(
                project_root=PROJECT_ROOT,
                data_root=web_root,
                checkpoint_root=PROJECT_ROOT,
                artifact_root=root,
                output_root=output_root,
                cache_root=cache_root,
                external_asset_root=PROJECT_ROOT,
            )
        ),
        independent_artifact_inputs=True,
    )
    root = paths.declared("source_root").path
    web_root = paths.declared("ball_store").path
    for name in (
        "inventory_output",
        "campaign_output",
        "evidence_cache",
        "dataset_output",
        "stopped_campaign",
    ):
        if name in paths and any(
            paths.declared(name).path.is_relative_to(path) for path in (root, web_root)
        ):
            raise ValueError("output must be outside the read-only source roots")
    dataset = BallDataset(web_root, "web", expected_digest=args.expected_digest)
    clips = read_inventory(root, dataset)
    by_id = {clip.clip_id: clip for clip in clips}
    if args.command == "validate":
        labels = read_json(paths.declared("labels").path)
        clip_id = labels["clip_id"]
        validated = read_labels(labels, by_id[clip_id])
        return {"clip_id": validated.clip_id, "events": len(validated.events)}
    document = inventory_document(root, dataset, clips)
    if args.command == "inventory":
        output = paths.declared("inventory_output").path
        _write_inventory(output, document)
        return {"inventory": str(output), "clips": len(clips)}
    if args.command == "finalize":
        finalized: dict[str, Any] = finalize_stopped(
            PROJECT_ROOT,
            paths.declared("stopped_campaign").path,
            paths.declared("dataset_output").path,
            clips,
            document,
            paths.declared("pilot_output").path if "pilot_output" in paths else None,
        )
        return finalized
    if args.command != "run":
        raise ValueError(f"unknown command {args.command}")
    inventory = paths.declared("inventory").path
    output = paths.declared("campaign_output").path
    if read_json(inventory) != json_value(document):
        raise ValueError("input inventory differs from the current source")
    selected = clips
    if args.clip_id is not None:
        if len(args.clip_id) != len(set(args.clip_id)):
            raise ValueError("requested clip IDs must be unique")
        selected = [by_id[clip_id] for clip_id in args.clip_id]
    if not 1 <= args.workers <= len(selected):
        raise ValueError("worker count must be between 1 and the requested clip count")
    if not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
        raise ValueError("worker timeout must be finite and positive")
    if not args.version.strip():
        raise ValueError("dataset version must be nonblank")
    if args.retry_reason is not None and not args.retry_reason.strip():
        raise ValueError("retry reason must be nonblank")
    campaign = Campaign(
        PROJECT_ROOT,
        output,
        args.version,
        args.workers,
        args.timeout_seconds,
        args.retry_reason,
        retry=RetryPolicy(
            args.transient_retries,
            args.retry_initial_seconds,
            args.retry_max_seconds,
        ),
        evidence_cache=paths.declared("evidence_cache").path
        if "evidence_cache" in paths
        else None,
    )
    report = campaign.run(selected, dataset, inventory)
    return {
        "manifest": str(output / "manifest.json"),
        "report": str(output / "report.json"),
        "completed_clips": report["completed_clips"],
    }


def main() -> int:
    try:
        result = _execute(_parser().parse_args())
    except (ValueError, OSError, KeyError) as exc:
        print(f"web_events: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
