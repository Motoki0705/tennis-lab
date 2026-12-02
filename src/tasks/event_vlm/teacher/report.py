"""Reconcile train releases, summarize pilot costs, and render review examples."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict
from datetime import datetime
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file, verify_file
from src.tasks.event_vlm.inputs import InputSettings, derive_input, validate_teacher
from src.tasks.event_vlm.schema import Asset, Teacher
from src.tasks.event_vlm.sources import within
from src.utils.io import load_json, write_json_atomic, write_jsonl

from .codex import Attempt
from .planning import (
    MINORITY,
    PILOT_ATTEMPT_EVIDENCE_SHA256,
    PILOT_CODEX,
    PILOT_COUNTS,
    PILOT_MANIFEST_SHA256,
    PILOT_SEED,
    PILOT_SHARED,
    TrainInput,
    audit_quota,
    digest,
    load_pilot,
    mandatory_audit,
    pilot_ids,
    select_audit,
    select_pilot,
    strata,
    stratum,
    target_for,
)
from .prompts import Draft, Stage
from .provenance import adoption_refs, completed_attempt_sha256, verify_adoption

if TYPE_CHECKING:
    from .campaign import Case

_SCHEMA = "event_vlm.teacher_release.v2"
_STAGES = ("blind", "adjudicate", "conditioned", "audit", "repair", "reaudit")
_METRICS = (
    "input_tokens",
    "cached_input_tokens",
    "uncached_input_tokens",
    "output_tokens",
    "elapsed_s",
    "retry_delay_s",
)
_FILES = (
    "teachers.jsonl",
    "cases.jsonl",
    "attempts.jsonl",
    "responses.jsonl",
    "label-issues.jsonl",
    "audit-plan.json",
    "report.json",
)


def _cost(attempts: Iterable[Attempt]) -> dict[str, Any]:
    rows = [attempt.row() for attempt in attempts]
    values = {
        "input_tokens": [
            row["usage"]["input_tokens"] if row["usage"] else None for row in rows
        ],
        "cached_input_tokens": [
            row["usage"]["cached_input_tokens"] if row["usage"] else None
            for row in rows
        ],
        "output_tokens": [
            row["usage"]["output_tokens"] if row["usage"] else None for row in rows
        ],
        "uncached_input_tokens": [row["uncached_input_tokens"] for row in rows],
        "retry_delay_s": [row["retry_delay_s"] for row in rows],
        "elapsed_s": [row["elapsed_s"] for row in rows],
    }
    return {
        "attempts": len(rows),
        "successful_requests": sum(row["response_sha256"] is not None for row in rows),
        "rate_limited_attempts": sum(row["rate_limited"] for row in rows),
        "observed": {
            field: sum(value for value in items if value is not None)
            for field, items in values.items()
        },
        "missing_attempts": {
            field: sum(value is None for value in items)
            for field, items in values.items()
        },
    }


def _estimate(
    train: TrainInput,
    cases: list[Case],
    costs: dict[str, Any],
    workers: int,
    active_wall_s: float,
) -> dict[str, Any]:
    population = strata(train.candidates.values())
    by_stratum: dict[tuple[str, str, str], list[Case]] = {}
    for case in cases:
        by_stratum.setdefault(stratum(case.candidate), []).append(case)
    if population.keys() != by_stratum.keys():
        raise ValueError("Cannot extrapolate with unrepresented train strata")
    requests: dict[str, float] = dict.fromkeys(_STAGES, 0.0)
    projected_strata = []
    for key, members in sorted(by_stratum.items()):
        size = len(population[key])
        weight = size / len(members)
        requests["blind"] += size
        adjudications = sum(case.adjudication is not None for case in members)
        conditioned = sum(
            case.adjudication is not None
            and case.adjudication.verdict == "confirm"
            and case.expected.exclusion is None
            for case in members
        )
        mandatory = sum(
            case.initial is not None and mandatory_audit(case.initial)
            for case in members
        )
        optional = sum(case.initial is not None for case in members) - mandatory
        projected_audit = mandatory * weight + audit_quota(round(optional * weight))
        requests["adjudicate"] += adjudications * weight
        requests["conditioned"] += conditioned * weight
        requests["audit"] += projected_audit
        projected_strata.append(
            {
                "stratum": key,
                "train": size,
                "pilot": len(members),
                "projected_audit": projected_audit,
            }
        )
    audits = [case.audit for case in cases if case.audit is not None]
    failure_rate = (
        sum(audit.verdict == "fail" for audit in audits) / len(audits)
        if audits
        else 0.0
    )
    requests["repair"] = requests["reaudit"] = requests["audit"] * failure_rate
    estimates = {}
    missing = {}
    for field in (*_METRICS, "attempts"):
        estimates[field] = round(
            sum(
                requests[stage]
                * (
                    costs[stage]["attempts"]
                    if field == "attempts"
                    else costs[stage]["observed"][field]
                )
                / costs[stage]["successful_requests"]
                for stage in _STAGES
                if costs[stage]["successful_requests"]
            ),
            1,
        )
        missing[field] = [
            stage
            for stage in _STAGES
            if requests[stage]
            and (
                not costs[stage]["successful_requests"]
                or (field != "attempts" and costs[stage]["missing_attempts"][field])
            )
        ]
    ideal = (estimates["elapsed_s"] + estimates["retry_delay_s"]) / workers
    pilot_worker_s = sum(
        cost["observed"]["elapsed_s"] + cost["observed"]["retry_delay_s"]
        for cost in costs.values()
    )
    overhead_factor = (
        max(1.0, active_wall_s * workers / pilot_worker_s) if pilot_worker_s else None
    )
    return {
        "method": "Pilot stage rates weighted by train strata, full audit quota and pooled first-audit failure rate",
        "train_candidates": len(train.candidates),
        "parallel_sessions": workers,
        "projected_requests": {
            name: round(value, 1) for name, value in requests.items()
        },
        "projected_measured_cost": estimates,
        "metrics_missing_in_stages": {
            key: value for key, value in missing.items() if value
        },
        "ideal_parallel_hours": round(ideal / 3600, 2),
        "pilot_utilization_adjusted_hours": round(ideal * overhead_factor / 3600, 2)
        if overhead_factor is not None
        else None,
        "strata": projected_strata,
    }


def _summary(
    train: TrainInput,
    config: dict[str, Any],
    cases: list[Case],
    attempts: list[Attempt],
    runs: list[dict[str, Any]],
) -> dict[str, Any]:
    audits = [case.audit for case in cases if case.audit is not None]
    reaudit = [case.reaudit for case in cases if case.reaudit is not None]
    eligible = [case for case in cases if case.expected.exclusion is None]
    agreement = sum(
        case.blind is not None and case.expected.agrees(case.blind) for case in eligible
    )
    accepted = [case.accepted for case in cases if case.accepted is not None]
    conditioned = sum(teacher.label_conditioned for teacher in accepted)
    by_stage = {
        stage: _cost(attempt for attempt in attempts if attempt.stage == stage)
        for stage in _STAGES
    }
    active_wall_s = math.fsum(
        (
            datetime.fromisoformat(row["finished_at"])
            - datetime.fromisoformat(row["started_at"])
        ).total_seconds()
        for row in runs
        if "finished_at" in row
    )
    return {
        "scope": config["scope"],
        "selected": len(cases),
        "train_population": len(train.candidates),
        "selected_sources": dict(Counter(case.candidate.source for case in cases)),
        "dispositions": dict(Counter(case.disposition for case in cases)),
        "expected_classes": dict(
            Counter(case.expected.subtype or case.expected.status for case in cases)
        ),
        "accepted_classes": dict(
            Counter(teacher.subtype or teacher.status for teacher in accepted)
        ),
        "blind_agreement": {
            "matches": agreement,
            "eligible": len(eligible),
            "rate": agreement / len(eligible) if eligible else None,
        },
        "blind_unresolved": sum(
            case.blind is not None and case.blind.status == "unresolved"
            for case in cases
        ),
        "adjudication": dict(
            Counter(case.adjudication.verdict for case in cases if case.adjudication)
        ),
        "label_conditioned": {
            "generated": by_stage["conditioned"]["successful_requests"],
            "accepted": conditioned,
            "accepted_total": len(accepted),
            "accepted_rate": conditioned / len(accepted) if accepted else None,
        },
        "first_audit": dict(Counter(review.verdict for review in audits)),
        "first_audit_pass_rate": (
            sum(review.verdict == "pass" for review in audits) / len(audits)
            if audits
            else None
        ),
        "reaudit": dict(Counter(review.verdict for review in reaudit)),
        "reaudit_pass_rate": (
            sum(review.verdict == "pass" for review in reaudit) / len(reaudit)
            if reaudit
            else None
        ),
        "audit_issues": dict(
            Counter(
                issue
                for review in audits
                if review.verdict == "fail"
                for issue in review.issues
            )
        ),
        "active_wall_s": active_wall_s,
        "cost": _cost(attempts),
        "cost_by_stage": by_stage,
        "runs": runs,
        "estimate": (
            _estimate(train, cases, by_stage, runs[-1]["workers"], active_wall_s)
            if config["scope"] == "pilot"
            else None
        ),
    }


def _examples(work: Path, cases: list[Case]) -> None:
    def positive(case: Case) -> bool:
        return case.accepted is not None

    def failed(case: Case) -> bool:
        return case.audit is not None and case.audit.verdict == "fail"

    examples: list[Case] = []
    preferred = sorted(cases, key=lambda case: (not positive(case), case.identifier))
    for subset in (
        [case for case in preferred if case.expected.subtype in MINORITY],
        [case for case in preferred if case.expected.status == "no_event"],
        [case for case in preferred if failed(case)],
        [case for case in preferred if case.disposition == "label_issue"],
        preferred,
    ):
        for case in subset:
            if case not in examples:
                examples.append(case)
                if subset is not preferred or len(examples) >= 6:
                    break
        if len(examples) >= 6:
            break
    blocks = []
    for case in examples:
        row = case.row()
        row["accepted"] = (
            case.accepted.model_dump(mode="json") if case.accepted else None
        )
        assert case.shared
        images = "\n".join(
            f'<img loading="lazy" src="../{escape(str(path.relative_to(work)))}" alt="Shared frame sheet">'
            for path in case.shared.images
        )
        blocks.append(
            f"<article><h2>{escape(case.identifier)}</h2>"
            f"<p>{escape(case.disposition)} · {escape(case.expected.subtype or case.expected.status)}</p>"
            f'<div class="sheets">{images}</div>'
            f"<details open><summary>Teacher and decisions</summary><pre>{escape(json.dumps(row, indent=2, ensure_ascii=False))}</pre></details>"
            "</article>"
        )
    destination = work / "examples" / "index.html"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        """<!doctype html><html lang="en"><meta charset="utf-8">
<title>Event teacher pilot evidence</title>
<style>body{font:16px system-ui;margin:2rem;background:#f7f7fa;color:#202126}
article{margin:2rem 0;border-top:1px solid #b8b8c1}.sheets{display:flex;gap:.5rem;overflow:auto}
img{width:min(44rem,85vw);height:auto;align-self:start}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:white;padding:1rem}</style>
<h1>Event teacher evidence</h1>
"""
        + "\n".join(blocks),
        encoding="utf-8",
    )


def publish(
    output: Path,
    work: Path,
    train: TrainInput,
    config: dict[str, Any],
    cases: list[Case],
    audit_plan: list[dict[str, Any]],
    attempts: list[Attempt],
    code_commit: str,
) -> None:
    runs = [load_json(path) for path in sorted((work / "runs").glob("*.json"))]
    report = _summary(train, config, cases, attempts, runs)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
        stage = Path(temporary) / "release"
        stage.mkdir()
        rows = [case.row() for case in cases]
        completed = _completed_attempts(attempts)
        for row in rows:
            if row["disposition"] == "accepted":
                row["accepted_provenance"] = adoption_refs(row, completed)
        teachers = [
            case.accepted.model_dump(mode="json") for case in cases if case.accepted
        ]
        write_jsonl(stage / "teachers.jsonl", teachers)
        write_jsonl(stage / "cases.jsonl", rows)
        write_jsonl(stage / "attempts.jsonl", (attempt.row() for attempt in attempts))
        write_jsonl(
            stage / "responses.jsonl",
            (
                {
                    "attempt_id": attempt.attempt_id,
                    "response": within(
                        work / "cases", f"{attempt.attempt_id}/response.json"
                    )
                    .read_bytes()
                    .decode("utf-8"),
                }
                for attempt in completed.values()
            ),
        )
        write_jsonl(
            stage / "label-issues.jsonl",
            (row for row in rows if row["disposition"] == "label_issue"),
        )
        write_json_atomic(stage / "audit-plan.json", audit_plan)
        write_json_atomic(stage / "report.json", report)
        write_json_atomic(
            stage / "manifest.json",
            {
                "schema_version": _SCHEMA,
                "campaign": config,
                "code_commit": code_commit,
                "completed_attempts_sha256": completed_attempt_sha256(attempts),
                "counts": {
                    "cases": len(rows),
                    "teachers": len(teachers),
                    "attempts": len(attempts),
                },
                "files": [
                    Asset(path=name, sha256=sha256_file(stage / name)).model_dump(
                        mode="json"
                    )
                    for name in _FILES
                ],
            },
        )
        _verify(train, stage, config)
        _examples(work, cases)
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)


def _unique_rows(rows: Iterable[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    result = {}
    for row in rows:
        value = row[key]
        if value in result:
            raise ValueError(f"Repeated {key}: {value}")
        result[value] = row
    return result


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def _completed_attempts(
    attempts: Iterable[Attempt],
) -> dict[tuple[str, Stage], Attempt]:
    completed: dict[tuple[str, Stage], Attempt] = {}
    for attempt in attempts:
        if attempt.response_sha256 is None:
            continue
        key = (attempt.candidate_id, attempt.stage)
        if key in completed or not attempt.session_id or attempt.error is not None:
            raise ValueError(
                f"Invalid or repeated completed attempt: {attempt.attempt_id}"
            )
        completed[key] = attempt
    return completed


def _verify(
    train: TrainInput,
    output: Path,
    expected_config: dict[str, Any] | None,
) -> dict[str, int]:
    manifest = load_json(output / "manifest.json")
    if manifest["schema_version"] != _SCHEMA:
        raise ValueError("Unsupported teacher release manifest")
    config = manifest["campaign"]
    if expected_config is not None and config != expected_config:
        raise ValueError("Existing release pins differ")
    files = [Asset.model_validate(item) for item in manifest["files"]]
    if sorted(item.path for item in files) != sorted(_FILES):
        raise ValueError("Incomplete teacher release file index")
    for asset in files:
        verify_file(within(output, asset.path), asset.sha256)
    if config["scope"] != "pilot":
        raise ValueError("Only the frozen teacher pilot can be released")
    frozen = config["input_manifest_sha256"] == PILOT_MANIFEST_SHA256
    if frozen:
        if (
            config["seed"] != PILOT_SEED
            or config["codex"] != PILOT_CODEX
            or config["shared_settings"] != PILOT_SHARED.model_dump(mode="json")
        ):
            raise ValueError("Campaign settings differ from the frozen V4 pilot")
        expected = pilot_ids(train)
    else:
        expected = select_pilot(
            train.candidates.values(), len(config["selected"]), config["seed"]
        )
    cases = _unique_rows(_read_jsonl(output / "cases.jsonl"), "candidate_id")
    teachers = _unique_rows(_read_jsonl(output / "teachers.jsonl"), "candidate_id")
    attempt_rows = _unique_rows(_read_jsonl(output / "attempts.jsonl"), "attempt_id")
    attempts = [
        Attempt.model_validate_json(
            json.dumps(
                {
                    key: item
                    for key, item in row.items()
                    if key != "uncached_input_tokens"
                }
            )
        )
        for row in attempt_rows.values()
    ]
    response_rows = _unique_rows(_read_jsonl(output / "responses.jsonl"), "attempt_id")
    responses: dict[str, str] = {
        key: row["response"] for key, row in response_rows.items()
    }
    label_issues = _unique_rows(
        _read_jsonl(output / "label-issues.jsonl"), "candidate_id"
    )
    if config["selected"] != expected or cases.keys() != set(expected):
        raise ValueError("Selected train candidates and case ledger disagree")
    if teachers.keys() != {
        key for key, row in cases.items() if row["disposition"] == "accepted"
    }:
        raise ValueError("SFT rows disagree with accepted case states")
    if label_issues != {
        key: row for key, row in cases.items() if row["disposition"] == "label_issue"
    }:
        raise ValueError("Label issues disagree with case states")
    completed = _completed_attempts(attempts)
    if any(attempt.candidate_id not in cases for attempt in attempts):
        raise ValueError("Attempt made for an unlisted candidate")
    evidence_sha256 = completed_attempt_sha256(attempts)
    if evidence_sha256 != manifest["completed_attempts_sha256"] or (
        frozen and evidence_sha256 != PILOT_ATTEMPT_EVIDENCE_SHA256
    ):
        raise ValueError("Completed attempt evidence differs from its pinned archive")
    if responses.keys() != {attempt.attempt_id for attempt in completed.values()}:
        raise ValueError("Archived responses do not match completed attempts")
    for attempt in completed.values():
        if digest(responses[attempt.attempt_id]) != attempt.response_sha256:
            raise ValueError(f"Archived response digest differs: {attempt.attempt_id}")
    sessions = [
        attempt.session_id for attempt in attempts if attempt.session_id is not None
    ]
    if len(sessions) != len(set(sessions)):
        raise ValueError("Codex sessions were reused across attempts")
    provisional = {
        key: Teacher.model_validate_json(json.dumps(row["initial"]))
        for key, row in cases.items()
        if row["initial"] is not None
    }
    audit_plan = select_audit(train.candidates, provisional, config["seed"])
    if load_json(output / "audit-plan.json") != audit_plan:
        raise ValueError("Audit plan differs from the required strata and sample")
    audited = {
        key for row in audit_plan for key in (*row["mandatory"], *row["sampled"])
    }
    if audited != {key for key, row in cases.items() if row["audit"] is not None}:
        raise ValueError("Audit results differ from the independent audit sample")
    settings = InputSettings.model_validate_json(json.dumps(config["shared_settings"]))
    for key, row in cases.items():
        candidate = train.candidates[key]
        target = target_for(candidate)
        plan = derive_input(train.windows[key], settings)
        if (
            row["split"] != "train"
            or not row["reason"]
            or row["disposition"] == "pending"
        ):
            raise ValueError(f"Incomplete train case: {key}")
        if (key, "blind") not in completed:
            raise ValueError(f"No completed blind session for {key}")
        blind = Draft.model_validate_json(responses[completed[key, "blind"].attempt_id])
        if (
            row["expected"] != asdict(target)
            or row["source"] != candidate.source
            or row["input_sha256"] != plan.sha256
            or row["blind_agrees"] != target.agrees(blind)
            or row["blind"] != blind.model_dump(mode="json")
        ):
            raise ValueError(f"Case disagrees with its pinned inputs: {key}")
        if (not row["blind_agrees"]) != ((key, "adjudicate") in completed):
            raise ValueError(
                f"Missing or unexpected independent adjudication for {key}"
            )
        if key in audited and (key, "audit") not in completed:
            raise ValueError(f"No independent audit session for {key}")
        if (
            row["audit"] is not None
            and row["audit"]["verdict"] == "fail"
            and any((key, step) not in completed for step in ("repair", "reaudit"))
        ):
            raise ValueError(f"No completed repair and reaudit for {key}")
        if key not in teachers:
            continue
        review = row["reaudit"] if row["reaudit"] is not None else row["audit"]
        if review is None or review["verdict"] != "pass":
            raise ValueError(f"SFT candidate lacks an independent passing audit: {key}")
        teacher = Teacher.model_validate_json(json.dumps(teachers[key]))
        if not target.agrees(teacher) or teacher.audit_reason != review["reason"]:
            raise ValueError(f"Teacher has an incompatible decision or audit for {key}")
        verify_adoption(
            teacher,
            candidate,
            plan,
            row,
            completed,
            responses,
            config["codex"]["model"],
        )
        validate_teacher(teacher, candidate, plan, for_training=True)
    counts = {"cases": len(cases), "teachers": len(teachers), "attempts": len(attempts)}
    if manifest["counts"] != counts or (frozen and counts != PILOT_COUNTS):
        raise ValueError("Teacher release counts disagree with ledgers")
    return counts


def verify_release(
    dataset: Path,
    manifest_sha256: str,
    output: Path,
) -> dict[str, int]:
    train, _ = load_pilot(dataset, manifest_sha256)
    if (
        load_json(output / "manifest.json")["campaign"]["input_manifest_sha256"]
        != manifest_sha256
    ):
        raise ValueError("Teacher release was built from a different input manifest")
    return _verify(train, output, None)
