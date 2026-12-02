"""Assemble reviewed tennis domain corpora and measure their training text."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from src.tasks.event_vlm.domain_corpus.curation_input import (
    Collection,
    load_collection,
    prepare_clean,
)
from src.tasks.event_vlm.domain_corpus.curation_jobs import (
    coordination_receipts,
    cost_receipts,
    make_packets,
    pilot_predecessor,
    private_work_dir,
    publish_json,
    run_batches,
)
from src.tasks.event_vlm.domain_corpus.evaluation_exclusion import (
    EvaluationIndex,
    file_hash,
    load_meiji_evaluation,
)
from src.tasks.event_vlm.domain_corpus.store import CorpusStore
from src.utils.io import load_json, write_json_atomic


def _prepare(
    project: Path,
    plan_path: Path,
    *,
    source_version: str,
    selection_sha256: str,
    collection_manifest_sha256: str,
) -> tuple[CorpusStore, dict[str, Any], Collection, EvaluationIndex]:
    plan = load_json(plan_path)
    expected = {
        "source_version": source_version,
        "selection_sha256": selection_sha256,
        "collection_manifest_sha256": collection_manifest_sha256,
    }
    if any(plan.get(key) != value for key, value in expected.items()):
        raise ValueError(
            "the CLI and plan must pin the same collection version and both SHA-256 values"
        )
    root = project / "data/tennis_domain_corpus"
    collection = load_collection(
        CorpusStore(source_version, root=root),
        selection_sha256,
        collection_manifest_sha256,
    )
    evaluation = load_meiji_evaluation(
        project / plan["meiji_manifest"],
        [project / path for path in plan["meiji_gt_dirs"]],
        [project / path for path in plan["meiji_teacher_files"]],
    )
    store = prepare_clean(
        collection,
        plan["version"],
        evaluation,
        dev_groups=set(plan["dev_groups"]),
        test_groups=set(plan["test_groups"]),
        family_review=plan["family_review"],
    )
    work = private_work_dir(store)
    publish_json(work / "plan.json", plan)
    make_packets(store, collection, plan)
    return store, plan, collection, evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "pilot", "remaining", "release"))
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--source-version", required=True)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--collection-manifest-sha256", required=True)
    parser.add_argument("--hub-cache", type=Path)
    parser.add_argument("--parallel", type=int, default=3)
    parser.add_argument(
        "--retry", action="store_true", help="retry failed workers with a new receipt"
    )
    args = parser.parse_args()
    os.umask(0o077)
    project = Path.cwd()
    store, plan, collection, evaluation = _prepare(
        project,
        args.plan,
        source_version=args.source_version,
        selection_sha256=args.selection_sha256,
        collection_manifest_sha256=args.collection_manifest_sha256,
    )
    work = private_work_dir(store)
    if args.phase == "prepare":
        print(
            f"clean manifest SHA-256 {file_hash(store.registry_dir.parent / 'clean-manifest.json')}"
        )
        return
    if args.phase in {"pilot", "release"} and args.hub_cache is None:
        parser.error("--hub-cache is required for the pilot and release")
    if args.phase == "release":
        from src.tasks.event_vlm.domain_corpus.curation_release import publish_release

        coverage = load_json(
            collection.store.registry_dir.parent / "collection-audit.json"
        )["coverage"]
        print(
            json.dumps(
                publish_release(
                    store,
                    sorted(plan["batches"]),
                    args.hub_cache,
                    evaluation,
                    collection_coverage=coverage,
                ),
                sort_keys=True,
            )
        )
        return
    pilot = plan["pilot"]
    if args.phase == "pilot" and pilot_predecessor(work):
        from src.tasks.event_vlm.domain_corpus.curation_release import measure_pilot

        measure_pilot(store, pilot, args.hub_cache)
        return
    if args.phase == "remaining" and not (work / "pilot-metrics.json").is_file():
        raise ValueError(
            "measure independent pilot review before starting remaining batches"
        )
    batches = (
        pilot
        if args.phase == "pilot"
        else [batch for batch in plan["batches"] if batch not in pilot]
    )
    try:
        run_batches(
            project,
            work,
            batches,
            parallel=args.parallel,
            retry=args.retry,
            reservations=plan["worker_reservations"],
        )
    finally:
        report = cost_receipts(work)
        write_json_atomic(work / "worker-costs.json", report)
        write_json_atomic(
            work / "cost-coordination.json",
            coordination_receipts(work),
        )
        print(
            json.dumps(
                {"invocations": report["invocation_count"], **report["token_totals"]}
            )
        )
    if args.phase == "pilot":
        from src.tasks.event_vlm.domain_corpus.curation_release import measure_pilot

        measure_pilot(store, pilot, args.hub_cache)


if __name__ == "__main__":
    main()
