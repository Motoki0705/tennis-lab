"""Run source-grounded drafting and separate review with the shared Codex runner."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

from pydantic import TypeAdapter

from src.utils.io import json_value, load_json, write_json_atomic

from .costs import load_codex_run_cost, summarize_codex_cost
from .curation_input import Collection, load_collection, prepare_clean
from .curation_prompt import AUTHOR, REVIEWER
from .curation_records import Draft, Review
from .evaluation_exclusion import EvaluationIndex, file_hash, load_meiji_evaluation
from .schemas import CorpusRecord
from .store import CorpusStore, exclusive_file, validate_id

_LIMITS = {
    "input_tokens": 60_000_000,
    "uncached_input_tokens": 4_000_000,
    "output_tokens": 800_000,
}
Record = TypeVar("Record", bound=CorpusRecord)


def private_work_dir(store: CorpusStore) -> Path:
    visible: Path = store.registry_dir.parent
    result = visible.parent / ".private" / visible.name / "curation"
    result.mkdir(mode=0o700, exist_ok=True)
    return result


def pilot_predecessor(work: Path) -> Path | None:
    plan_path = work / "plan.json"
    if not plan_path.is_file():
        return None
    reference = load_json(plan_path).get("pilot_predecessor")
    if reference is None:
        return None
    version: str = validate_id(reference["version"])
    root = work.parents[2]
    if (
        version == work.parent.name
        or file_hash(root / version / "clean-manifest.json")
        != reference["clean_manifest_sha256"]
    ):
        raise ValueError("predecessor pilot clean manifest does not match the plan")
    predecessor = root / ".private" / version / "curation"
    if not (predecessor / "pilot-metrics.json").is_file():
        raise ValueError("predecessor pilot is incomplete")
    return predecessor


def publish_json(path: Path, value: Any) -> None:
    """Resume a stage only when its immutable evidence matches."""
    if path.exists():
        if load_json(path) != json_value(value):
            raise ValueError(
                f"curation stage already has different evidence: {path.name}"
            )
    else:
        write_json_atomic(path, value)


def make_packets(
    store: CorpusStore, collection: Collection, plan: dict[str, Any]
) -> dict[str, Path]:
    work = private_work_dir(store)
    clean_path = store.registry_dir.parent / "clean-manifest.json"
    clean = load_json(clean_path)
    assignment = clean["assignments"]
    revision = "collection-review-delta.json" in collection.hashes
    unqualified_cells: dict[str, list[str]] = {}
    if revision:
        rows = load_json(
            collection.store.registry_dir.parent / "collection-audit.json"
        )["coverage"]
        for row in rows:
            if row["official_scope_required"] and row["status"] != "met":
                unqualified_cells.setdefault(row["sport"], []).append(row["cell"])
    owners: dict[str, str] = {}
    packets = {}
    for batch, spec in plan["batches"].items():
        sources = {}
        for source_id in spec["source_ids"]:
            if source_id in owners:
                raise ValueError(
                    f"source assigned to two curation batches: {source_id}"
                )
            owners[source_id] = batch
            if source_id not in clean["clean_sources"]:
                continue
            if assignment[source_id]["split"] != "train":
                raise ValueError(
                    f"only train sources can be sent to authors: {source_id}"
                )
            source = collection.sources[source_id]
            selected = collection.selection[source_id]
            document = store.load_clean(source_id)
            if (
                document.content_hash
                != clean["clean_sources"][source_id]["content_sha256"]
            ):
                raise ValueError(f"clean document changed after split: {source_id}")
            holds = {
                locator
                for evidence in selected["evidence"].values()
                if evidence.get("rule_qualification") == "edition_unconfirmed"
                for locator in evidence["locators"]
            }
            if holds and all(
                evidence.get("rule_qualification") == "edition_unconfirmed"
                for evidence in selected["evidence"].values()
            ):
                holds.update(section.locator for section in document.sections)
            sources[source_id] = {
                "sport": source.sport,
                "language": source.language,
                "title": source.title,
                "publisher": source.publisher,
                "edition": source.edition,
                "source_kind": selected["kind"],
                "evidence": selected["evidence"],
                "sections": {
                    section.locator: {
                        "domains": selected["sections"][section.locator],
                        "text": section.text,
                    }
                    for section in document.sections
                    if section.locator not in holds
                },
                "held_rule_locators": sorted(
                    holds & {section.locator for section in document.sections}
                ),
            }
            if revision:
                sources[source_id].update(
                    collection_note=selected.get("note"),
                    scope_limit=plan.get("source_scope_limits", {}).get(source_id),
                )
        policy = {"unqualified_rule_cells": unqualified_cells} if revision else {}
        path = work / f"packet-{validate_id(batch)}.json"
        publish_json(
            path,
            {
                "batch": batch,
                "train_sources": sources,
                "advisory_body_token_target": spec["synthetic_body_tokens"],
                "clean_manifest_sha256": file_hash(clean_path),
                **policy,
            },
        )
        packets[batch] = path
    train = {
        key for key in clean["clean_sources"] if assignment[key]["split"] == "train"
    }
    if not train <= owners.keys():
        raise ValueError(f"uncurated train source IDs: {sorted(train - owners.keys())}")
    return packets


def _read_worker_output(path: Path, model: type[Record]) -> Record:
    body = path.read_text().strip()
    if body.startswith("```json\n") and body.endswith("\n```"):
        body = body.removeprefix("```json\n").removesuffix("\n```")
    result: Record = TypeAdapter(model).validate_json(body)
    return result


def read_draft(path: Path) -> Draft:
    return _read_worker_output(path, Draft)


def read_review(path: Path) -> Review:
    return _read_worker_output(path, Review)


def _worker(
    project: Path,
    work: Path,
    batch: str,
    role: str,
    *,
    retry: bool,
) -> Path:
    base = work / "runs" / batch
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    read = read_draft if role == "author" else read_review
    runs = sorted(base.glob(f"{role}-*"))
    if runs:
        previous = runs[-1]
        if not (previous / "result.json").is_file():
            raise RuntimeError(f"unterminated corpus worker: {batch}/{previous.name}")
        result = load_codex_run_cost(previous / "result.json")
        if result.result == "completed":
            try:
                read(previous / "final.md")
                return previous
            except ValueError:
                if not retry:
                    raise
        elif not retry:
            raise RuntimeError(
                f"previous corpus worker failed: {batch}/{previous.name}"
            )
    attempt = base / f"{role}-{len(runs) + 1:02d}"
    packet = work / f"packet-{batch}.json"
    draft_pointer = base / "author.json"
    prompt = AUTHOR if role == "author" else REVIEWER
    prompt += f"\nInput packet: {packet}\n"
    if role == "review":
        author = load_json(draft_pointer)
        candidate = base / validate_id(author["directory"]) / "final.md"
        if (
            file_hash(candidate) != author["sha256"]
            or file_hash(packet) != author["packet_sha256"]
        ):
            raise ValueError(f"review inputs changed: {batch}")
        prompt += f"Independent worker draft: {candidate}\n"
    prompt_path = base / f"{attempt.name}.txt"
    prompt_path.write_text(prompt, encoding="utf-8")
    command = [
        str(project / ".agents/ops/lib/agent_exec.sh"),
        "--role",
        "implementation",
        "--mode",
        "read-only",
        "--cwd",
        str(project),
        "--read-dir",
        str(work),
        "--task-id",
        f"tennis-corpus-{batch}-{role}",
        "--run-dir",
        str(attempt),
        "--prompt-file",
        str(prompt_path),
    ]
    process = subprocess.run(command, capture_output=True, text=True, check=False)
    (base / f"{attempt.name}.stdout").write_text(process.stdout, encoding="utf-8")
    (base / f"{attempt.name}.stderr").write_text(process.stderr, encoding="utf-8")
    if process.returncode:
        raise RuntimeError(
            f"corpus worker {batch}/{attempt.name} exited {process.returncode}"
        )
    read(attempt / "final.md")
    return attempt


def cost_receipts(
    work: Path,
    ids: tuple[str, ...] = (),
    batches: Sequence[str] | None = None,
    *,
    include_coordination: bool = False,
) -> dict[str, Any]:
    predecessor = pilot_predecessor(work)
    versions = (work, predecessor) if predecessor else (work,)
    paths: list[Path] = []
    for version in versions:
        paths.extend(
            path
            for path in version.glob("runs/*/*/result.json")
            if batches is None or path.parent.parent.name in batches
        )
        coordination = version / "coordinator-receipt-paths.json"
        if include_coordination and coordination.is_file():
            for value in load_json(coordination):
                path = Path(value)
                if path.is_file() and load_json(path)["result"] != "running":
                    paths.append(path)
    costs = [load_codex_run_cost(path) for path in paths]
    report: dict[str, Any] = summarize_codex_cost(costs, ids)
    return report


def _check_budget(work: Path) -> None:
    used = cost_receipts(work, include_coordination=True)["token_totals"]
    if any(used[key] is None or used[key] >= limit for key, limit in _LIMITS.items()):
        raise RuntimeError(
            f"corpus generation budget exhausted or usage missing: {used}"
        )


def run_batches(
    project: Path, work: Path, batches: list[str], *, parallel: int, retry: bool
) -> None:
    if not 1 <= parallel <= 8:
        raise ValueError("curation parallelism must be between 1 and 8")
    with exclusive_file(work / "jobs.lock"):
        for role in ("author", "review"):
            for start in range(0, len(batches), parallel):
                _check_budget(work)
                wave = batches[start : start + parallel]
                with ThreadPoolExecutor(max_workers=parallel) as pool:
                    futures = [
                        pool.submit(_worker, project, work, batch, role, retry=retry)
                        for batch in wave
                    ]
                    for batch, task in zip(wave, futures, strict=True):
                        attempt = task.result()
                        base = attempt.parent
                        packet = work / f"packet-{batch}.json"
                        pointer = {
                            "directory": attempt.name,
                            "sha256": file_hash(attempt / "final.md"),
                            "packet_sha256": file_hash(packet),
                        }
                        if role == "review":
                            pointer["draft_sha256"] = load_json(base / "author.json")[
                                "sha256"
                            ]
                        publish_json(base / f"{role}.json", pointer)
                        print(f"{batch}: {role} saved", flush=True)


def _prepare(
    project: Path, plan_path: Path
) -> tuple[CorpusStore, dict[str, Any], Collection, EvaluationIndex]:
    plan = load_json(plan_path)
    root = project / "data/tennis_domain_corpus"
    collection = load_collection(
        CorpusStore(plan["source_version"], root=root),
        plan["selection_sha256"],
        plan.get("collection_manifest_sha256"),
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
    parser.add_argument("--hub-cache", type=Path)
    parser.add_argument("--parallel", type=int, default=3)
    parser.add_argument(
        "--retry", action="store_true", help="retry failed workers with a new receipt"
    )
    args = parser.parse_args()
    os.umask(0o077)
    project = Path.cwd()
    store, plan, collection, evaluation = _prepare(project, args.plan)
    work = private_work_dir(store)
    if args.phase == "prepare":
        print(
            f"clean manifest SHA-256 {file_hash(store.registry_dir.parent / 'clean-manifest.json')}"
        )
        return
    if args.phase in {"pilot", "release"} and args.hub_cache is None:
        parser.error("--hub-cache is required for the pilot and release")
    if args.phase == "release":
        from .curation_release import publish_release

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
        from .curation_release import measure_pilot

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
        run_batches(project, work, batches, parallel=args.parallel, retry=args.retry)
    finally:
        report = cost_receipts(work)
        write_json_atomic(work / "worker-costs.json", report)
        write_json_atomic(
            work / "cost-with-coordination.json",
            cost_receipts(work, include_coordination=True),
        )
        print(
            json.dumps(
                {"invocations": report["invocation_count"], **report["token_totals"]}
            )
        )
    if args.phase == "pilot":
        from .curation_release import measure_pilot

        measure_pilot(store, pilot, args.hub_cache)


if __name__ == "__main__":
    main()
