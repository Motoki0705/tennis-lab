"""Join human decisions to a frozen A2 run, then verify against current contacts."""

from __future__ import annotations

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from src.tasks.base.annotation.contracts import Document
from src.tennis_scene.analytics.ingest.input_files import json_object

from ..configuration.generation import Request
from ..generate_dataset.contacts import (
    Frame,
    Release,
    Releases,
    Text,
    Timestamp,
    contact_runs,
    human_provenance,
    read_overrides,
    validate_releases,
)
from ..generate_dataset.dataset import Inputs, publish
from ..generate_dataset.scene import read_scene
from ..generate_dataset.source import Match
from ..generate_dataset.tasks import TaskList
from .pipeline import SPECIAL_SERVE, Row, check_plan, proposal_evidence, release

DECISIONS = "toss_review_decisions.json"
PARTIAL = "toss_releases.partial.json"
# Existing A2 run predates release schema 2. Never regenerate it to migrate it.
FROZEN = {
    "manifest.json": "95eb0da436c98713bf7f0cb97cd2d791b4f709146b4cd61dab7c73773daa2fbb",
    "review.json": "71640f3d23b8b540950a5bd5fe47b83f36c930c4a8a4976e74a23401415de975",
    PARTIAL: "2412c8e289b076e5c0a6bd178ead32813e87a0d742e4bfd7b01d496c62e5ee24",
    DECISIONS: "212888dcbce549e4e3dbff2dc4f94a3ce2ab8239c400ecb52b103f6b9bdd7d54",
}


class Decision(Document):
    task_id: Text
    clip: Text
    serve_id: Text
    serve_frame: Frame
    decision: Literal["accept", "frame", "before_clip"]
    frame: Frame | None
    ai_proposal: Frame | Literal["out"]
    ai_conf: Annotated[int, Field(ge=0, le=2)]
    reviewed_at: Timestamp

    def adopted_frame(self) -> int:
        if self.decision == "before_clip":
            if self.frame is not None:
                raise ValueError(f"{self.task_id}: before_clip requires null frame")
            return 0
        if self.frame is None or (
            self.decision == "accept" and self.frame != self.ai_proposal
        ):
            raise ValueError(f"{self.task_id}: inconsistent decision frame")
        return self.frame


class Decisions(Document):
    schema_version: Annotated[int, Field(ge=1, le=1)]
    version: Text
    review_run: Text
    reviewer: Text
    source: Text
    decisions_meaning: dict[str, Text]
    items: list[Decision]


def _proposals(raw: Row, filename: str, run_id: str) -> dict[tuple[str, str], Release]:
    if (
        filename == PARTIAL
        and type(raw["schema_version"]) is int
        and raw["schema_version"] == 1
    ):
        # Only A2's explicit non-AI exception represents an earlier release in v1.
        for item in raw["items"]:
            if "release_before_clip" in item:
                raise ValueError("Unexpected v2 field on A2 v1 partial")
            item["release_before_clip"] = (
                item["clip"],
                item["serve_id"],
                item["serve_frame"],
            ) == SPECIAL_SERVE
        raw["schema_version"] = 2
    doc = Releases.model_validate(raw)
    rows = {(r.clip, r.serve_id): r for r in doc.items}
    if doc.version != run_id or doc.test_only or len(rows) != len(doc.items):
        raise ValueError("Wrong or duplicate A2 proposals")
    return rows


def _check_proposal(
    task: Row,
    row: Row,
    d: Decision,
    run_id: str,
    proposals: dict[tuple[str, str], Release],
) -> str:
    key = d.task_id
    special = task["batch"] is None
    if (
        any(
            task[k] != row[k] or row[k] != getattr(d, k)
            for k in ("clip", "serve_id", "serve_frame")
        )
        or row["proposal"] != d.ai_proposal
        or row["conf"] != d.ai_conf
        or row["special"] is not special
        or special != ((d.clip, d.serve_id, d.serve_frame) == SPECIAL_SERVE)
    ):
        raise ValueError(f"{key}: A2 task, proposal or confidence mismatch")
    if special:
        if row["attempts"] or d.ai_proposal != 0 or d.ai_conf != 0:
            raise ValueError(f"{key}: invalid special proposal")
    else:
        attempts = row["attempts"]
        if (
            not attempts
            or attempts[-1]["frame"] != d.ai_proposal
            or attempts[-1]["conf"] != d.ai_conf
        ):
            raise ValueError(f"{key}: inconsistent A2 final attempt")
    # A2 serializes the evidence before attaching the review image.
    original = {k: v for k, v in row.items() if k != "image"}
    if d.ai_proposal != "out":
        saved = proposals.pop((d.clip, d.serve_id), None)
        expected = release(original, run_id)
        if (
            saved is None
            or expected.model_copy(update={"timestamp": saved.timestamp}) != saved
        ):
            raise ValueError(f"{key}: A2 releases disagree with review")
        return saved.evidence
    return proposal_evidence(original, run_id)


def _join(
    tasks: list[Row],
    review: Row,
    decisions: Decisions,
    proposals: dict[tuple[str, str], Release],
    hashes: dict[str, str],
) -> Releases:
    rows = {row["task_id"]: row for row in review["items"]}
    by_id = {d.task_id: d for d in decisions.items}
    ids = {t["task_id"] for t in tasks}
    if (
        len(ids) != len(tasks)
        or len(ids) != len(review["items"])
        or len(ids) != review["summary"]["tasks"]
        or len(ids) != len(decisions.items)
        or ids != rows.keys()
        or ids != by_id.keys()
    ):
        raise ValueError("Expected one A2 review and one decision per task ID")
    items = []
    for task in tasks:
        key = task["task_id"]
        row = rows[key]
        d = by_id[key]
        evidence = _check_proposal(task, row, d, decisions.review_run, proposals)
        proposal = None if d.ai_proposal == "out" else d.ai_proposal
        frame = d.adopted_frame()
        items.append(
            Release(
                clip=d.clip,
                serve_id=d.serve_id,
                serve_frame=d.serve_frame,
                release_frame=frame,
                release_before_clip=d.decision == "before_clip",
                ai_proposal=proposal,
                confidence=d.ai_conf / 2,
                provenance=human_provenance(frame, proposal),
                reviewer=decisions.reviewer,
                timestamp=d.reviewed_at,
                evidence=json.dumps(
                    dict(
                        task_id=key,
                        run_id=decisions.review_run,
                        a2_evidence=evidence,
                        source_sha256=hashes,
                        decision=d.decision,
                    ),
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
            )
        )
    if proposals:
        raise ValueError("Unexpected A2 proposals")
    return Releases(
        schema_version=2,
        version="match001-releases-v1",
        created_by="mono_scene_fm/A3",
        test_only=False,
        items=items,
    )


def reviewed_releases(
    dataset: Path, root: Path, match: Match, inputs: Inputs
) -> Releases:
    source = TaskList.read(match, dataset, inputs)
    hashes: dict[str, str] = {}

    def read(path: Path) -> Row:
        raw = path.read_bytes()
        hashes[path.name] = sha256(raw).hexdigest()
        obj: Row = json_object(raw, str(path))
        return obj

    plan = read(root / "manifest.json")
    tasks = check_plan(plan, root.name, source)
    review = read(root / "review" / "review.json")
    decisions = Decisions.model_validate(read(dataset / DECISIONS))
    if (
        decisions.review_run != root.name
        or review["run_id"] != root.name
        or plan["counts"]["tasks"] != len(tasks)
    ):
        raise ValueError("A2 run ID or count mismatch")
    unresolved = [r["task_id"] for r in review["items"] if r["proposal"] == "out"]
    filename = PARTIAL if unresolved else "toss_releases.json"
    if (
        review["summary"]["releases"] != filename
        or review["summary"]["unresolved"] != unresolved
    ):
        raise ValueError("Inconsistent A2 unresolved tasks")
    raw = read(root / "review" / filename)
    if (dataset.name, root.name) == ("match001-v1", "a2-v1") and hashes != FROZEN:
        raise ValueError("Frozen A2 or decision SHA-256 mismatch")
    proposals = _proposals(raw, filename, root.name)
    document = _join(tasks, review, decisions, proposals, hashes)
    overrides, identity = read_overrides(dataset, match.selected)
    runs = {}
    for name in match.selected:
        scene = read_scene(match.clip(name))
        if not scene.hashes.items() <= source.document["source_sha256"].items():
            raise ValueError(f"{name}: scene changed since task generation")
        runs[name] = contact_runs(
            name, scene.events, overrides.ignored_for(name, scene.events)
        )
    source.check_runs(runs, identity)
    validate_releases(document, runs, allow_unreviewed_release=False, test_only=False)
    return document


def review(request: Request, match: Match, inputs: Inputs) -> Row:
    path = request.dataset / request.generation.release_file
    with publish(path, file=True) as pending:
        doc = reviewed_releases(request.dataset, request.sheets, match, inputs)
        pending.write_text(doc.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return dict(
        file=str(path),
        version=doc.version,
        runs=len(doc.items),
        provenance=dict(Counter(r.provenance for r in doc.items)),
    )
