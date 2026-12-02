"""Pin the train input and plan the pilot and independent audit samples."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Literal

from src.tasks.ball_refiner_3d.post_training.dataset import verify_file
from src.tasks.event_vlm.dataset import CANDIDATES_JSONL, DATASET_SCHEMA, WINDOWS_JSONL
from src.tasks.event_vlm.inputs import is_no_event_training_candidate
from src.tasks.event_vlm.schema import (
    Asset,
    Candidate,
    ContactDecision,
    ContactStatus,
    Source,
    Teacher,
    Window,
    require_training_split,
)
from src.tasks.event_vlm.sources import within
from src.utils.inference_benchmark_inputs import read_pinned_json

Scope = Literal["pilot", "full"]
MINORITY = frozenset(
    {
        "volley_center",
        "net_in",
        "service_let",
        "smash",
        "serve_underhand",
        "volley_backhand",
    }
)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TrainInput:
    candidates: dict[str, Candidate]
    windows: dict[str, Window]
    before_s: float
    after_s: float


def _train_rows(root: Path, records: dict[str, Asset], name: str) -> Iterable[str]:
    asset = records[name]
    path = within(root, asset.path)
    verify_file(path, asset.sha256)
    with path.open(encoding="utf-8") as source:
        for line in source:
            if json.loads(line)["split"] == "train":
                yield line


def load_train(root: Path, manifest_sha256: str) -> TrainInput:
    manifest = read_pinned_json(root / "manifest.json", manifest_sha256)
    if manifest["schema_version"] != DATASET_SCHEMA:
        raise ValueError("Unsupported Event VLM input manifest")
    assets = [Asset.model_validate(row) for row in manifest["records"]]
    records = {asset.path: asset for asset in assets}
    if len(records) != len(assets):
        raise ValueError("Repeated manifest record path")
    candidates: dict[str, Candidate] = {}
    for line in _train_rows(root, records, CANDIDATES_JSONL):
        candidate = Candidate.model_validate_json(line)
        if candidate.candidate_id in candidates:
            raise ValueError(f"Repeated train candidate: {candidate.candidate_id}")
        require_training_split(manifest["clips"][candidate.clip_id]["split"])
        candidates[candidate.candidate_id] = candidate
    windows: dict[str, Window] = {}
    for line in _train_rows(root, records, WINDOWS_JSONL):
        window = Window.model_validate_json(line)
        if window.candidate_id in windows or window.candidate_id not in candidates:
            raise ValueError(f"Unexpected train window: {window.candidate_id}")
        window.require_candidate(candidates[window.candidate_id])
        windows[window.candidate_id] = window
    if not candidates or candidates.keys() != windows.keys():
        raise ValueError("The nonempty train candidate and window indexes must agree")
    maximum = manifest["max_window"]
    return TrainInput(candidates, windows, maximum["before_s"], maximum["after_s"])


@dataclass(frozen=True)
class Target:
    status: ContactStatus
    kind: str | None = None
    subtype: str | None = None
    exclusion: str | None = None

    def agrees(self, decision: ContactDecision) -> bool:
        return self.status != "unresolved" and (
            self.status,
            self.kind,
            self.subtype,
        ) == (decision.status, decision.kind, decision.subtype)

    def label(self) -> dict[str, str | None]:
        return {"status": self.status, "kind": self.kind, "subtype": self.subtype}


def target_for(candidate: Candidate) -> Target:
    truth = candidate.ground_truth
    if truth is not None:
        if truth.annotation_status == "uncertain":
            return Target("unresolved", exclusion="uncertain_gt")
        if candidate.match == "timing_shift":
            return Target("unresolved", exclusion="timing_shift")
        return Target("resolved", truth.kind, truth.subtype)
    if is_no_event_training_candidate(candidate):
        return Target("no_event")
    return Target(
        "unresolved",
        exclusion=candidate.ignored_reason or "fp_without_clear_annotation_evidence",
    )


def stratum(candidate: Candidate) -> tuple[Source, str, str]:
    target = target_for(candidate)
    return (
        candidate.source,
        target.kind or target.status,
        (target.subtype or target.exclusion or ""),
    )


def strata(candidates: Iterable[Candidate]) -> dict[tuple[Source, str, str], list[str]]:
    groups: dict[tuple[Source, str, str], list[str]] = defaultdict(list)
    for candidate in candidates:
        groups[stratum(candidate)].append(candidate.candidate_id)
    return dict(groups)


def _rank(identifier: str, seed: int, purpose: str) -> tuple[str, str]:
    return digest(f"{purpose}:{seed}:{identifier}"), identifier


def select_pilot(candidates: Iterable[Candidate], count: int, seed: int) -> list[str]:
    groups = strata(candidates)
    if not 0 < count <= sum(len(ids) for ids in groups.values()):
        raise ValueError("Pilot size must fit the train population")
    ranked = {
        key: sorted(ids, key=lambda item: _rank(item, seed, "pilot"))
        for key, ids in sorted(groups.items())
    }
    if count < len(ranked):
        raise ValueError("Pilot size must cover all occupied train strata")
    result = [group[0] for group in ranked.values()]
    negatives = [
        item
        for key, group in ranked.items()
        if key[1] == "no_event"
        for item in group[1:3]
    ]
    result.extend(negatives[: count - len(result)])
    selected = set(result)
    remaining = (
        group[index]
        for index in range(1, max(map(len, ranked.values())))
        for group in ranked.values()
        if index < len(group) and group[index] not in selected
    )
    return result + list(islice(remaining, count - len(result)))


def mandatory_audit(teacher: Teacher) -> bool:
    return (
        teacher.label_conditioned
        or teacher.status == "no_event"
        or teacher.kind == "net"
        or teacher.subtype in MINORITY
        or (teacher.subtype or "").startswith("serve_")
    )


def audit_quota(size: int) -> int:
    return min(size, max(5, (size + 3) // 4))


def select_audit(
    candidates: Mapping[str, Candidate], drafts: Mapping[str, Teacher], seed: int
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for identifier, draft in drafts.items():
        label = draft.kind or draft.status
        groups[(candidates[identifier].source, label, draft.subtype or "")].append(
            identifier
        )
    plan = []
    for (source, kind, subtype), members in sorted(groups.items()):
        always = sorted(
            identifier for identifier in members if mandatory_audit(drafts[identifier])
        )
        optional = sorted(
            set(members) - set(always), key=lambda item: _rank(item, seed, "audit")
        )
        additional = optional[: audit_quota(len(optional))]
        plan.append(
            {
                "source": source,
                "kind_or_status": kind,
                "subtype": subtype or None,
                "population": len(members),
                "mandatory": always,
                "sampled": additional,
            }
        )
    return plan
