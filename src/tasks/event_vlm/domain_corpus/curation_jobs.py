"""Run source-grounded drafting and separate review with the shared Codex runner."""

from __future__ import annotations

import subprocess
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import Any

from src.utils.io import json_value, load_json, write_json_atomic

from .costs import load_codex_run_cost, summarize_codex_cost
from .curation_input import Collection
from .curation_prompt import (
    AUTHOR,
    BASELINE_RETENTION,
    FOCUSED_REVIEWER,
    INVENTORY,
    REVIEWER,
    REVISION_AUTHOR,
    REVISION_REVIEWER,
    SOURCE_FIRST_AUTHOR,
    SOURCE_FIRST_REVIEWER,
)
from .curation_records import (
    Draft,
    RetentionReview,
    Review,
    read_revision_review,
    read_worker_output,
)
from .evaluation_exclusion import file_hash
from .source_inventory import (
    SourceInventory,
    excerpt_options,
    freeze_originals,
    inventory_entries,
)
from .store import CorpusStore, exclusive_file, validate_id

_LIMITS = {
    "input_tokens": 60_000_000,
    "uncached_input_tokens": 4_000_000,
    "output_tokens": 800_000,
}
_INVENTORY_LIMITS = {
    "input_tokens": 30_000_000,
    "uncached_input_tokens": 3_000_000,
    "output_tokens": 800_000,
}


def private_work_dir(store: CorpusStore) -> Path:
    visible: Path = store.registry_dir.parent
    result = visible.parent / ".private" / visible.name / "curation"
    result.mkdir(mode=0o700, exist_ok=True)
    return result


def evidence_predecessor(work: Path, purpose: str) -> Path | None:
    plan_path = work / "plan.json"
    if not plan_path.is_file():
        return None
    reference = load_json(plan_path).get(purpose)
    if reference is None:
        return None
    version: str = validate_id(reference["version"])
    root = work.parents[2]
    if (
        version == work.parent.name
        or file_hash(root / version / "clean-manifest.json")
        != reference["clean_manifest_sha256"]
    ):
        raise ValueError("predecessor clean manifest does not match the plan")
    predecessor = root / ".private" / version / "curation"
    if not predecessor.is_dir():
        raise ValueError("predecessor evidence is incomplete")
    return predecessor


def pilot_predecessor(work: Path) -> Path | None:
    return evidence_predecessor(work, "pilot_predecessor")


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
    store: CorpusStore,
    collection: Collection,
    plan: dict[str, Any],
    *,
    known_facts: Mapping[str, Any] | None = None,
    ledger: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    work = private_work_dir(store)
    clean_path = store.registry_dir.parent / "clean-manifest.json"
    clean = load_json(clean_path)
    assignment = clean["assignments"]
    revision = "collection-review-delta.json" in collection.hashes or ledger is not None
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
                    if known_facts is not None or section.locator not in holds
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
            if ledger is not None:
                audited = ledger["sections"][source_id]
                if {section.locator for section in document.sections} != audited.keys():
                    raise ValueError(
                        f"inventory does not cover the clean source: {source_id}"
                    )
                for locator, entry in sources[source_id]["sections"].items():
                    evidence = audited[locator]
                    if (
                        sha256(entry["text"].encode()).hexdigest()
                        != evidence["text_sha256"]
                    ):
                        raise ValueError(
                            f"inventory refers to different text: {source_id} {locator}"
                        )
                    entry["inventory"] = evidence | {
                        "facts": {
                            key: ledger["facts"][key] for key in evidence["facts"]
                        }
                    }
            if ledger is not None or known_facts is not None:
                sources[source_id].update(
                    study_boundary=plan.get("study_boundaries", {}).get(source_id),
                    attributed_scope=plan.get("attributed_scopes", {}).get(source_id),
                )
        policy: dict[str, Any] = (
            {"unqualified_rule_cells": unqualified_cells} if revision else {}
        )
        prefix = "inventory" if known_facts is not None else "packet"
        path = work / f"{prefix}-{validate_id(batch)}.json"
        if known_facts is not None:
            if missing := {
                (fact["source_id"], fact["locator"])
                for fact in known_facts.values()
                if fact["source_id"] in sources
                and fact["locator"] not in sources[fact["source_id"]]["sections"]
            }:
                raise ValueError(
                    f"known source locators absent from train clean data: {sorted(missing)}"
                )
            policy["known_source_facts"] = {
                key: value
                for key, value in known_facts.items()
                if value["source_id"] in sources
            }
        if ledger is not None:
            policy["retention_ledger_sha256"] = file_hash(
                work / "retention-ledger.json"
            )
            if "revision" in plan:
                policy["revision_sha256"] = file_hash(work / f"revision-{batch}.json")
                policy["v4_rules_sha256"] = file_hash(work / "v4-rules.json")
                for key, source in sources.items():
                    source["study_constraints"] = plan.get("study_constraints", {}).get(
                        key, ()
                    )
                    graphics = plan.get("approved_graphics", {}).get(key)
                    if graphics:
                        raw = collection.sources[key].raw
                        if raw is None or any(
                            entry["raw_sha256"] != raw.content_hash
                            or not entry["permission_evidence"]
                            or entry["selected_locator"] not in source["sections"]
                            for entry in graphics.values()
                        ):
                            raise ValueError(
                                f"graphic audit is outside the fixed source selection: {key}"
                            )
                        source.update(
                            raw_sha256=raw.content_hash, approved_graphics=graphics
                        )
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
    if known_facts is not None and (
        absent := {entry["source_id"] for entry in known_facts.values()} - train
    ):
        raise ValueError(f"known source facts not in train: {sorted(absent)}")
    return packets


def read_draft(path: Path) -> Draft:
    return read_worker_output(path, Draft)


def read_review(path: Path, *, revised: bool = False) -> Review:
    if revised:
        return read_revision_review(path)
    return read_worker_output(path, Review)


def read_inventory(path: Path) -> SourceInventory:
    inventory: SourceInventory = read_worker_output(path, SourceInventory)
    return inventory


def packet_path(work: Path, batch: str, role: str) -> Path:
    prefix = role if role in {"inventory", "baseline"} else "packet"
    return work / f"{prefix}-{validate_id(batch)}.json"


def _validate_output(path: Path, role: str) -> None:
    if role == "inventory":
        packet = packet_path(path.parents[3], path.parents[1].name, role)
        inventory_entries(load_json(packet), read_inventory(path))
    elif role == "baseline":
        packet = packet_path(path.parents[3], path.parents[1].name, role)
        sentences = load_json(packet)["sentences"]
        review = read_worker_output(path, RetentionReview)
        if sentences.keys() != review.retained_by_sentence.keys() or any(
            not set(ids) <= sentences[key]["facts"].keys()
            for key, ids in review.retained_by_sentence.items()
        ):
            raise ValueError("baseline retention output differs from its fixed inputs")
    elif role == "author":
        read_draft(path)
    else:
        packet = packet_path(path.parents[3], path.parents[1].name, role)
        read_review(path, revised="revision_sha256" in load_json(packet))


def _attempts(base: Path, role: str) -> list[Path]:
    return sorted(path for path in base.glob(f"{role}-*") if path.is_dir())


def _completed_attempt(base: Path, role: str, retry: bool) -> Path | None:
    runs = _attempts(base, role)
    if not runs:
        return None
    previous = runs[-1]
    if not (previous / "result.json").is_file():
        raise RuntimeError(f"unterminated corpus worker: {base.name}/{previous.name}")
    result = load_codex_run_cost(previous / "result.json")
    if result.result == "completed":
        try:
            _validate_output(previous / "final.md", role)
            return previous
        except ValueError:
            if not retry:
                raise
    elif not retry:
        raise RuntimeError(
            f"previous corpus worker failed: {base.name}/{previous.name}"
        )
    return None


def _worker(
    project: Path,
    work: Path,
    batch: str,
    role: str,
    *,
    retry: bool,
    focused_review: bool = False,
) -> Path:
    base = work / "runs" / batch
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    previous = _completed_attempt(base, role, retry)
    if previous is not None:
        return previous
    attempt = base / f"{role}-{len(_attempts(base, role)) + 1:02d}"
    packet = packet_path(work, batch, role)
    draft_pointer = base / "author.json"
    prompt = {
        "author": AUTHOR,
        "review": REVIEWER,
        "inventory": INVENTORY,
        "baseline": BASELINE_RETENTION,
    }[role]
    packet_input = load_json(packet)
    if role in {"author", "review"} and "retention_ledger_sha256" in packet_input:
        prompt += SOURCE_FIRST_AUTHOR if role == "author" else SOURCE_FIRST_REVIEWER
    revised = role in {"author", "review"} and "revision_sha256" in packet_input
    if revised:
        prompt += REVISION_AUTHOR if role == "author" else REVISION_REVIEWER
    prompt += "\nInput packet: packet.json\n"
    candidate = None
    if role == "review":
        author = load_json(draft_pointer)
        candidate = base / validate_id(author["directory"]) / "final.md"
        if (
            file_hash(candidate) != author["sha256"]
            or file_hash(packet) != author["packet_sha256"]
        ):
            raise ValueError(f"review inputs changed: {batch}")
        prompt += "Independent worker draft: draft.json\n"
        if focused_review:
            prompt += FOCUSED_REVIEWER
    prompt_path = base / f"{attempt.name}.txt"
    prompt_path.write_text(prompt, encoding="utf-8")
    with TemporaryDirectory(prefix="input-", dir=base) as directory:
        staged = Path(directory)
        copyfile(packet, staged / "packet.json")
        copyfile(
            project / "src/tasks/event_vlm/domain_corpus/DESIGN.md",
            staged / "DESIGN.md",
        )
        if candidate is not None:
            copyfile(candidate, staged / "draft.json")
            if focused_review:
                write_json_atomic(
                    staged / "excerpts.json", excerpt_options(load_json(packet))
                )
        if revised:
            for name, origin, key in (
                ("revision.json", work / f"revision-{batch}.json", "revision_sha256"),
                ("v4-rules.json", work / "v4-rules.json", "v4_rules_sha256"),
            ):
                if file_hash(origin) != packet_input[key]:
                    raise ValueError(f"revision input changed: {origin.name}")
                if role == "review" and name == "revision.json":
                    reference = load_json(origin)
                    write_json_atomic(
                        staged / "recovery.json",
                        {
                            key: reference[key]
                            for key in ("prior_natural_spans", "inspect_for_recovery")
                        },
                    )
                else:
                    copyfile(origin, staged / name)
            if role == "review" and not focused_review:
                write_json_atomic(
                    staged / "excerpts.json", excerpt_options(packet_input)
                )
        if role == "inventory" or (revised and role == "review"):
            store = CorpusStore(work.parent.name, root=work.parents[2])
            freeze_originals(store, load_json(packet), staged / "originals")
        command = [
            str(project / ".agents/ops/lib/agent_exec.sh"),
            "--agent",
            "codex",
            "--profile",
            "corpus_curation",
            "--mode",
            "read-only",
            "--cwd",
            directory,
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
    _validate_output(attempt / "final.md", role)
    return attempt


def _work_with_predecessors(work: Path) -> tuple[Path, ...]:
    return (
        work,
        *dict.fromkeys(
            parent
            for phase in ("pilot_predecessor", "review_predecessor")
            if (parent := evidence_predecessor(work, phase)) is not None
        ),
    )


def cost_receipts(
    work: Path,
    ids: tuple[str, ...] = (),
    batches: Sequence[str] | None = None,
) -> dict[str, Any]:
    paths = [
        path
        for version in _work_with_predecessors(work)
        for path in version.glob("runs/*/*/result.json")
        if batches is None or path.parent.parent.name in batches
    ]
    report: dict[str, Any] = summarize_codex_cost(
        (load_codex_run_cost(path) for path in paths),
        ids,
    )
    return report


def coordination_receipts(work: Path) -> dict[str, Any]:
    paths = set()
    for version in _work_with_predecessors(work):
        receipts = version / "coordinator-receipt-paths.json"
        if receipts.is_file():
            for value in load_json(receipts):
                path = Path(value)
                if path.is_file() and load_json(path)["result"] != "running":
                    paths.add(path)
    report: dict[str, Any] = summarize_codex_cost(
        (load_codex_run_cost(path) for path in paths),
        (),
    )
    return report


def _check_budget(
    work: Path, reservation: Mapping[str, int] | None = None, *, invocations: int = 0
) -> None:
    plan_path = work / "plan.json"
    plan = load_json(plan_path) if plan_path.is_file() else {}
    revised = "source_inventory" in plan
    limits = _INVENTORY_LIMITS if revised else _LIMITS
    configured = plan.get("source_inventory", {}).get("token_limits")
    if configured is not None:
        if configured.keys() != limits.keys() or any(
            type(value) is not int or not 0 < value <= limits[key]
            for key, value in configured.items()
        ):
            raise ValueError("invalid source inventory token limits")
        limits = configured
    check_token_budget(
        work / "budget-status.json",
        limits,
        cost_receipts(work)["token_totals"],
        reservation,
        invocations=invocations,
    )


def check_token_budget(
    status_path: Path,
    limits: Mapping[str, int],
    used: Mapping[str, int | None],
    reservation: Mapping[str, int] | None,
    *,
    invocations: int = 0,
) -> None:
    """Reserve an entire wave before launch and check actual usage afterwards."""
    reserved = {key: 0 for key in limits}
    if invocations:
        if (
            reservation is None
            or set(reservation) != set(limits)
            or any(
                type(value) is not int or value <= 0 for value in reservation.values()
            )
        ):
            raise ValueError(
                "positive token reservations are required for every new invocation"
            )
        reserved = {key: value * invocations for key, value in reservation.items()}
    reached = any(
        value is None or value >= limit or value + reserved[key] > limit
        for key, limit in limits.items()
        for value in (used[key],)
    )
    write_json_atomic(
        status_path,
        {
            "status": "limit_reached" if reached else "within_limits",
            "limits": limits,
            "observed": used,
            "reservation": reserved,
        },
    )
    if reached:
        raise RuntimeError(
            "corpus token limit reached or required usage/reservation unavailable"
        )


def run_batches(
    project: Path,
    work: Path,
    batches: list[str],
    *,
    parallel: int,
    retry: bool,
    reservations: Mapping[str, Mapping[str, int]],
    roles: Sequence[str] = ("author", "review"),
    focused_review: bool = False,
) -> None:
    plan_path = work / "plan.json"
    revised = plan_path.is_file() and "source_inventory" in load_json(plan_path)
    maximum = 6 if revised else 8
    if not 1 <= parallel <= maximum:
        raise ValueError(f"curation parallelism must be between 1 and {maximum}")
    with exclusive_file(work / "jobs.lock"):
        for role in roles:
            for start in range(0, len(batches), parallel):
                wave = batches[start : start + parallel]
                pending = sum(
                    _completed_attempt(work / "runs" / batch, role, retry) is None
                    for batch in wave
                )
                _check_budget(work, reservations.get(role), invocations=pending)
                try:
                    with ThreadPoolExecutor(max_workers=parallel) as pool:
                        futures = [
                            pool.submit(
                                _worker,
                                project,
                                work,
                                batch,
                                role,
                                retry=retry,
                                focused_review=focused_review,
                            )
                            for batch in wave
                        ]
                        for batch, task in zip(wave, futures, strict=True):
                            attempt = task.result()
                            base = attempt.parent
                            packet = packet_path(work, batch, role)
                            pointer = {
                                "directory": attempt.name,
                                "sha256": file_hash(attempt / "final.md"),
                                "packet_sha256": file_hash(packet),
                            }
                            if role == "review":
                                pointer["draft_sha256"] = load_json(
                                    base / "author.json"
                                )["sha256"]
                            publish_json(base / f"{role}.json", pointer)
                            print(f"{batch}: {role} saved", flush=True)
                finally:
                    _check_budget(work)
