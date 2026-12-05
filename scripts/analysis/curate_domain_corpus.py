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
from src.tasks.event_vlm.domain_corpus.source_inventory import (
    inventory_ledger,
    inventory_summary,
    known_review_facts,
)
from src.tasks.event_vlm.domain_corpus.store import (
    CorpusStore,
    exclusive_file,
    validate_id,
)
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
    if "source_inventory" not in plan:
        make_packets(store, collection, plan)
    return store, plan, collection, evaluation


def _inventory(
    store: CorpusStore,
    collection: Collection,
    plan: dict[str, Any],
    *,
    project: Path,
    parallel: int,
    retry: bool,
) -> None:
    work = private_work_dir(store)
    reference = plan["source_inventory"].get("known_review")
    known = {}
    reference_sha256 = None
    if reference:
        path = (
            work.parents[1]
            / validate_id(reference["version"])
            / validate_id(reference["round"])
            / validate_id(reference["file"])
        )
        reference_sha256 = reference["sha256"]
        known = known_review_facts(path, reference_sha256)
    packets = make_packets(store, collection, plan, known_facts=known)
    try:
        run_batches(
            project,
            work,
            sorted(packets),
            parallel=parallel,
            retry=retry,
            reservations=plan["worker_reservations"],
            roles=("inventory",),
        )
    finally:
        write_json_atomic(work / "worker-costs.json", cost_receipts(work))
    with exclusive_file(work / "jobs.lock"):
        outputs = {}
        for batch, packet in packets.items():
            base = work / "runs" / batch
            pointer = load_json(base / "inventory.json")
            output = base / validate_id(pointer["directory"]) / "final.md"
            if (
                file_hash(packet) != pointer["packet_sha256"]
                or file_hash(output) != pointer["sha256"]
            ):
                raise ValueError(f"inventory inputs or output changed: {batch}")
            outputs[batch] = (packet, output)
        ledger = inventory_ledger(outputs, reference_sha256)
        if ledger["known_facts_accounted_for"] != len(known):
            raise ValueError("not all fixed review facts are represented in the ledger")
        path = work / "retention-ledger.json"
        publish_json(path, ledger)
        summary = inventory_summary(ledger) | {
            "retention_ledger_sha256": file_hash(path)
        }
        publish_json(work / "inventory-complete.json", summary)
        print(json.dumps(summary, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=(
            "prepare",
            "inventory",
            "pilot",
            "remaining",
            "release",
            "baseline",
            "revise-author",
            "revise-review",
        ),
    )
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--source-version", required=True)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--collection-manifest-sha256", required=True)
    parser.add_argument("--hub-cache", type=Path)
    parser.add_argument("--baseline-pins", type=Path)
    parser.add_argument("--revision-evidence", type=Path)
    parser.add_argument("--exclude-unreviewed-batches", action="store_true")
    parser.add_argument("--parallel", type=int, default=3)
    parser.add_argument("--focused-review", type=int, metavar="RESERVED_OUTPUT_TOKENS")
    parser.add_argument(
        "--retry", action="store_true", help="retry failed workers with a new receipt"
    )
    args = parser.parse_args()
    if args.exclude_unreviewed_batches and args.phase != "release":
        parser.error("--exclude-unreviewed-batches applies to the release phase")
    if args.focused_review is not None and args.phase != "remaining":
        parser.error("--focused-review applies to the remaining phase")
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
    if args.phase == "inventory":
        if "source_inventory" not in plan:
            parser.error("inventory requires source_inventory in the plan")
        _inventory(
            store,
            collection,
            plan,
            project=project,
            parallel=args.parallel,
            retry=args.retry,
        )
        return
    if args.phase in {"revise-author", "revise-review"} and "revision" not in plan:
        parser.error("revision phases require a pinned prior release")
    if args.phase == "revise-author":
        from src.tasks.event_vlm.domain_corpus.curation_revision import prepare_revision

        if args.revision_evidence is None:
            parser.error(
                "--revision-evidence is required to fix the prior adjudication"
            )
        prepare_revision(
            store,
            plan,
            args.revision_evidence,
            project / "knowledge/runs/run-i2733-meiji-event-labels-v4/README.md",
        )
    if "source_inventory" in plan:
        path = work / "retention-ledger.json"
        if (
            file_hash(path)
            != load_json(work / "inventory-complete.json")["retention_ledger_sha256"]
        ):
            raise ValueError("source inventory ledger changed after it was fixed")
        make_packets(store, collection, plan, ledger=load_json(path))
    if args.phase in {"revise-author", "revise-review"}:
        try:
            run_batches(
                project,
                work,
                list(plan["batches"]),
                parallel=args.parallel,
                retry=args.retry,
                reservations=plan["worker_reservations"],
                roles=(args.phase.removeprefix("revise-"),),
            )
        finally:
            report = cost_receipts(work)
            write_json_atomic(work / "worker-costs.json", report)
            print(
                json.dumps(
                    {
                        "invocations": report["invocation_count"],
                        **report["token_totals"],
                    }
                )
            )
        return
    if args.phase == "baseline":
        from src.tasks.event_vlm.domain_corpus.curation_baseline import (
            measure_baseline_retention,
        )

        if args.baseline_pins is None or not plan.get("source_inventory", {}).get(
            "known_review"
        ):
            parser.error("baseline requires a known review and --baseline-pins")
        try:
            baseline = measure_baseline_retention(
                project,
                store,
                load_json(work / "retention-ledger.json"),
                plan["source_inventory"]["known_review"]["version"],
                load_json(args.baseline_pins),
                plan["worker_reservations"].get(
                    "baseline", plan["worker_reservations"]["review"]
                ),
                parallel=args.parallel,
                retry=args.retry,
            )
        finally:
            write_json_atomic(work / "worker-costs.json", cost_receipts(work))
        path = work / "baseline-retention.json"
        publish_json(path, baseline)
        print(json.dumps({"sha256": file_hash(path), "mixtures": baseline["mixtures"]}))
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
                    collection_selection=collection.selection,
                    allow_missing_reviews=args.exclude_unreviewed_batches,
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
    reservations = plan["worker_reservations"]
    if args.focused_review is not None:
        standard = reservations["review"]
        if (
            "source_inventory" not in plan
            or not 0 < args.focused_review <= standard["output_tokens"]
        ):
            parser.error(
                "focused review requires a source-first continuation and a positive output reservation within the plan"
            )
        reservations = reservations | {
            "review": standard | {"output_tokens": args.focused_review}
        }
    try:
        run_batches(
            project,
            work,
            batches,
            parallel=args.parallel,
            retry=args.retry,
            reservations=reservations,
            focused_review=args.focused_review is not None,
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
