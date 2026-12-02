"""Publish validated labels from a stopped campaign without running reviewers."""

from __future__ import annotations

import re
import shutil
import tempfile
from collections import Counter
from datetime import datetime, timedelta
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
from pathlib import Path
from typing import Any

from src.tasks.annotation.migration.legacy_format.contracts import (
    read_json,
    sha256_file,
)
from src.tasks.base.annotation.media import probe_video
from src.tennis_scene.ball_event_labels import EVENT_SUBTYPES_V4
from src.utils.io import json_value, write_json_atomic

from .campaign import (
    Attempt,
    _freeze,
    _read_attempt,
    _reference,
    _report,
    _tree_hash,
    clip_result,
)
from .evidence import Evidence, render_overlay, timestamps
from .inventory import InputClip, verify_source_splits
from .labels import (
    GUIDE_VERSION,
    LABEL_SCHEMA,
    RARE_SUBTYPES,
    Adjudication,
    ClipLabels,
    Review,
    compare_reviews,
    labels_as_review,
    read_labels,
    to_labels,
)
from .prompts import Stage, guide_text, review_prompt
from .stopped_usage import saved_usage, usage_summary

_STAGES: tuple[Stage, ...] = ("primary", "audit", "adjudication")
_SPLITS = {"train": "sft/train", "val": "sft/val", "test": "evaluation/test"}
_USES = {"train": "sft_training", "val": "sft_validation", "test": "evaluation_only"}
_SCHEMA_NAME = "web_event_labels.v1.schema.json"
_STOP_NAME = "stopped-by-parent.json"


def _timestamp(value: str) -> float:
    timestamp = datetime.fromisoformat(value)
    if timestamp.utcoffset() != timedelta(0):
        raise ValueError("stop and launch timestamps must be UTC")
    return timestamp.timestamp()


def _existing_hash(path: Path, digest: str) -> Path:
    if sha256_file(path) != digest:
        raise ValueError(f"saved artifact hash differs: {path}")
    return path


def _require_saved(path: Path, expected: Any) -> None:
    if read_json(path) != json_value(expected):
        raise ValueError(f"saved artifact differs: {path}")


def _review(
    directory: Path,
    clip: InputClip,
    stage: Stage,
    receipt: Path,
    guide: str,
    stop: float,
) -> Attempt:
    source = directory / stage
    state = read_json(source / "state.json")
    attempt = state["attempt"]
    if (
        state["state"] != "completed"
        or state["updated_at"] > stop
        or state["clip_id"] != clip.clip_id
        or state["stage"] != stage
        or not re.fullmatch(r"attempt-\d{4}", attempt)
    ):
        raise ValueError(f"no validated {stage} at stop: {clip.clip_id}")
    run = source / attempt
    schema = source / "schema.json"
    _require_saved(
        schema,
        (Adjudication if stage == "adjudication" else Review).model_json_schema(),
    )
    _existing_hash(run / "output-schema.json", sha256_file(schema))
    evidence = receipt.parent
    prompt = review_prompt(
        stage,
        clip_id=clip.clip_id,
        frames=len(clip.manifest.frames),
        evidence=evidence,
        guide=guide,
    )
    context: tuple[str, ...] = (
        prompt.splitlines()[0],
        f"Clip ID: {clip.clip_id}",
        f"Read-only visual evidence directory: {evidence}",
        f"Evidence receipt SHA-256: {sha256_file(receipt)}.",
    )
    if stage == "adjudication":
        context += (
            f"Read the adjudication comparison at {directory / 'comparison.json'}.",
        )
    result = _read_attempt(run, stage, clip, schema, context=context, read_only=True)
    if (
        result.session != state["session_id"]
        or (run / "final.md").stat().st_mtime > stop
    ):
        raise ValueError(
            f"saved {stage} differs from its completion record: {clip.clip_id}"
        )
    return result


def _restore_overlay(
    clip: InputClip,
    receipt: Path,
    labels: ClipLabels,
    overlay: Path,
    saved: dict[str, Any] | None,
) -> None:
    evidence = read_json(receipt)
    if _tree_hash(receipt.parent) != evidence["sha256"]:
        raise ValueError(f"saved visual evidence changed: {clip.clip_id}")
    with tempfile.TemporaryDirectory(dir=overlay.parent, prefix=".finalize-") as temp:
        video = Path(temp) / overlay.name
        render_overlay(
            clip,
            Evidence(receipt.parent, evidence["width"], evidence["height"]),
            labels,
            video,
        )
        timeline = probe_video(video)
        if [pts * timeline.time_base for pts in timeline.pts] != timestamps(clip) or [
            pts * timeline.time_base for pts in timeline.durations
        ] != [frame.duration_pts * clip.time_base for frame in clip.manifest.frames]:
            raise ValueError(f"restored overlay timeline differs: {clip.clip_id}")
        if saved is not None:
            _existing_hash(video, saved["overlay"]["sha256"])
        video.rename(overlay)


def _confirmed(
    root: Path, clip: InputClip, evidence_cache: Path | None, guide: str, stop: float
) -> dict[str, Any]:
    directory = root / "clips" / clip.clip_id
    path = directory / "labels.json"
    labels = read_labels(read_json(path), clip)
    if path.stat().st_mtime > stop:
        raise ValueError(f"labels were written after the stop: {clip.clip_id}")
    local = receipt = directory / "evidence" / "receipt.json"
    if evidence_cache is not None:
        local = directory / "evidence-location.json"
        location = read_json(local)
        receipt = evidence_cache / clip.clip_id / "receipt.json"
        if location["path"] != str(receipt):
            raise ValueError(f"saved evidence location differs: {clip.clip_id}")
        _existing_hash(receipt, location["sha256"])
    primary = _review(directory, clip, "primary", receipt, guide, stop)
    audit = _review(directory, clip, "audit", receipt, guide, stop)
    agreement = compare_reviews(primary.review, audit.review, timestamps(clip))
    adjudication = None
    if agreement.needs_adjudication:
        _require_saved(
            directory / "comparison.json",
            {
                "primary": primary.review.model_dump(),
                "audit": audit.review.model_dump(),
                "agreement": agreement,
            },
        )
        adjudication = _review(directory, clip, "adjudication", receipt, guide, stop)
    attempts = (
        [primary, audit] if adjudication is None else [primary, audit, adjudication]
    )
    if len({attempt.session for attempt in attempts}) != len(attempts):
        raise ValueError(f"review stages share a session: {clip.clip_id}")
    selected = adjudication or primary
    if (
        to_labels(
            clip,
            selected.review,
            model=selected.model,
            adjudicated=adjudication is not None,
        )
        != labels
    ):
        raise ValueError(
            f"saved labels differ from the accepted review: {clip.clip_id}"
        )
    result_path = directory / "result.json"
    overlay = directory / "review.mp4"
    saved = read_json(result_path) if result_path.is_file() else None
    if not overlay.exists():
        _restore_overlay(clip, receipt, labels, overlay, saved)
    result = clip_result(
        root, clip, labels, local, primary, audit, agreement, adjudication
    )
    _freeze(result_path, result)
    return result


def _clip_state(
    directory: Path, clip: InputClip, rank: int, stop: float
) -> dict[str, Any]:
    stages = {}
    for stage in _STAGES:
        path = directory / stage / "state.json"
        if path.is_file():
            saved = read_json(path)
            if (saved["clip_id"], saved["stage"]) != (clip.clip_id, stage) or saved[
                "updated_at"
            ] > stop:
                raise ValueError(f"stage ledger differs from stopped clip: {path}")
            stages[stage] = {key: saved[key] for key in ("state", "attempt")}
    if (directory / "labels.json").is_file():
        state, reason = "confirmed", None
    elif not directory.exists():
        state, reason = "unstarted", "not_started_at_stop"
    elif any(row["state"] in {"failed", "held"} for row in stages.values()):
        state, reason = "failed_or_held", "stage_failed_or_held"
    else:
        state, reason = "interrupted", "no_final_labels_at_stop"
    return {
        "clip_id": clip.clip_id,
        "plan_rank": rank,
        "youtube_id": clip.youtube_id,
        "channel": clip.channel.name,
        "split": clip.store_record.split,
        "state": state,
        "reason": reason,
        "stages": stages,
    }


def _pilot_agreement(
    pilot: Path,
    root: Path,
    confirmed: list[dict[str, Any]],
    clips: dict[str, InputClip],
) -> dict[str, Any]:
    manifest = read_json(pilot / "manifest.json")
    if (
        manifest.get("partial")
        or manifest["labels_schema"] != LABEL_SCHEMA
        or manifest["guide_version"] != GUIDE_VERSION
    ):
        raise ValueError("comparison needs a completed pilot on the same label guide")
    pilot_labels = {}
    for entry in manifest["clips"]:
        clip_id = entry["clip_id"]
        path = pilot / "clips" / clip_id / "labels.json"
        if entry["labels"] != _reference(pilot, path) or clip_id in pilot_labels:
            raise ValueError(f"invalid pilot label reference: {clip_id}")
        pilot_labels[clip_id] = read_labels(read_json(path), clips[clip_id])
    rows = []
    for entry in confirmed:
        clip_id = entry["clip_id"]
        if clip_id not in pilot_labels:
            continue
        clip = clips[clip_id]
        label = read_labels(read_json(root / entry["labels"]["path"]), clip)
        previous = pilot_labels[clip_id]
        match = compare_reviews(
            labels_as_review(previous), labels_as_review(label), timestamps(clip)
        )
        rows.append(
            {
                "clip_id": clip_id,
                "split": label.split,
                "pilot_events": len(previous.events),
                "partial_events": len(label.events),
                "pairs_within_100ms": len(match.matched),
                "same_kind_subtype_status": sum(
                    not {"kind", "subtype", "status"}.intersection(pair["differences"])
                    for pair in match.matched
                ),
                "same_frame_kind_subtype_status": sum(
                    not {"frame", "kind", "subtype", "status"}.intersection(
                        pair["differences"]
                    )
                    for pair in match.matched
                ),
                "same_review_decisions": not match.needs_adjudication,
            }
        )
    return {
        "version": manifest["version"],
        "manifest_sha256": sha256_file(pilot / "manifest.json"),
        "pilot_clips": len(pilot_labels),
        "overlap": rows,
        "pilot_ids_without_confirmed_labels": sorted(
            pilot_labels.keys() - {row["clip_id"] for row in rows}
        ),
    }


def _distribution(
    states: list[dict[str, Any]], results: list[dict[str, Any]]
) -> dict[str, Any]:
    completed = [row for row in states if row["state"] == "confirmed"]
    started_ranks = [row["plan_rank"] for row in states if row["state"] != "unstarted"]
    by_split = {
        split: Counter({subtype: 0 for subtype in EVENT_SUBTYPES_V4})
        for split in _SPLITS
    }
    for row in results:
        by_split[row["split"]].update(row["subtypes"])
    balances: dict[str, Any] = {}
    for key in ("split", "channel"):
        targets = Counter(row[key] for row in states)
        selected = Counter(row[key] for row in completed)
        balances[key] = {
            group: {
                "target": n,
                "confirmed": selected[group],
                "coverage": selected[group] / n,
            }
            for group, n in sorted(targets.items())
        }
    return {
        "coverage": balances,
        "class_by_split": by_split,
        "rare_class_by_split": {
            split: {subtype: counts[subtype] for subtype in RARE_SUBTYPES}
            for split, counts in by_split.items()
        },
        "order": {
            "started_ranks_form_prefix": started_ranks
            == list(range(1, len(started_ranks) + 1)),
            "last_started_rank": max(started_ranks),
            "last_confirmed_rank": max(row["plan_rank"] for row in completed),
        },
    }


def _data_card(report: dict[str, Any], version: str) -> str:
    lines = [
        f"# {version}",
        "",
        f"This partial dataset contains {report['completed_clips']} of {report['target_clips']} planned clips.",
        f"The campaign stopped at {report['stopped_at_utc']}. Each label passed primary review, independent blind audit and any required adjudication before the stop.",
        "The labels use the V4 vocabulary for standard tennis (`sport=tennis`). They are model annotations, with residual uncertainty recorded in the labels.",
        "",
        "Use `sft/train` for SFT and `sft/val` for validation and configuration selection.",
        "Use `evaluation/test` only for evaluation. The existing source-video splits are preserved.",
        "",
        "## Coverage",
        "",
        "The dataset follows the campaign's processing order and contains only clips that could be completed by the stop.",
        f"The last started position was {report['order']['last_started_rank']} in the plan. The started clips form a contiguous prefix: {str(report['order']['started_ranks_form_prefix']).lower()}.",
        "Coverage varies by channel. Contact class frequencies describe the confirmed subset and cannot estimate the frequencies in the remaining clips.",
    ]
    for key in ("split", "channel"):
        lines.extend(
            [
                "",
                f"| {key.title()} | Confirmed | Target | Coverage |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        lines.extend(
            f"| {group} | {row['confirmed']} | {row['target']} | {row['coverage']:.1%} |"
            for group, row in report["coverage"][key].items()
        )
    return "\n".join(lines) + "\n"


def _publish(
    root: Path,
    dataset: Path,
    manifest: dict[str, Any],
    report: dict[str, Any],
    results: list[dict[str, Any]],
) -> None:
    dataset.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dataset.parent, prefix=".finalize-") as temp:
        staging = Path(temp) / dataset.name
        staging.mkdir()
        for split, relative in _SPLITS.items():
            split_root = staging / relative
            rows = []
            for row in results:
                if row["split"] != split:
                    continue
                ref = row["labels"]
                path = split_root / ref["path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(root / ref["path"], path)
                _existing_hash(path, ref["sha256"])
                rows.append(
                    {
                        key: row[key]
                        for key in (
                            "clip_id",
                            "youtube_id",
                            "channel",
                            "split",
                            "labels",
                        )
                    }
                )
            write_json_atomic(
                split_root / "manifest.json",
                {
                    "schema": "web_event_split.v1",
                    "version": manifest["version"],
                    "partial": True,
                    "split": split,
                    "use": _USES[split],
                    "labels_schema": LABEL_SCHEMA,
                    "clips": rows,
                },
            )
        write_json_atomic(staging / "report.json", report)
        (staging / "DATA_CARD.md").write_text(
            _data_card(report, manifest["version"]), encoding="utf-8"
        )
        shutil.copyfile(root / _SCHEMA_NAME, staging / _SCHEMA_NAME)
        write_json_atomic(
            staging / "manifest.json",
            {
                **manifest,
                "report": _reference(staging, staging / "report.json"),
                "data_card": _reference(staging, staging / "DATA_CARD.md"),
                "labels_schema_file": _reference(staging, staging / _SCHEMA_NAME),
                "splits": {
                    split: {
                        **_reference(staging, staging / relative / "manifest.json"),
                        "use": _USES[split],
                    }
                    for split, relative in _SPLITS.items()
                },
            },
        )
        if dataset.exists():
            if _tree_hash(dataset) != _tree_hash(staging):
                raise ValueError(f"published dataset differs: {dataset}")
        else:
            staging.rename(dataset)


def _finalize_locked(
    repo: Path,
    root: Path,
    dataset: Path,
    clips: list[InputClip],
    inventory: dict[str, object],
    pilot: Path | None,
) -> dict[str, Any]:
    if (root / "manifest.json").exists():
        raise ValueError(
            "a completed campaign cannot be published as a partial dataset"
        )
    plan = read_json(root / "plan.json")
    marker = read_json(root / _STOP_NAME)
    stop = _timestamp(marker["stopped_at_utc"])
    if marker["annotation_codex_processes_after"] != 0:
        raise ValueError("the stop record must confirm that reviewers exited")
    if plan["version"] != dataset.name or plan["schema"] != "web_event_campaign.v1":
        raise ValueError("the partial dataset directory must match the stopped version")
    if (
        pilot is not None
        and read_json(pilot / "manifest.json")["version"] == plan["version"]
    ):
        raise ValueError("the pilot and stopped campaign must be distinct versions")
    _require_saved(
        _existing_hash(root / "inventory.json", plan["inventory_sha256"]), inventory
    )
    _require_saved(root / _SCHEMA_NAME, ClipLabels.model_json_schema())
    guide = guide_text(repo)
    if (plan["guide_version"], plan["guide_sha256"]) != (
        GUIDE_VERSION,
        sha256(guide.encode()).hexdigest(),
    ):
        raise ValueError("guide differs from the stopped campaign")
    by_id = {clip.clip_id: clip for clip in clips}
    verify_source_splits(clip.store_record for clip in clips)
    ids = plan["clip_ids"]
    if len(ids) != len(by_id) or set(ids) != set(by_id):
        raise ValueError(
            "partial publication requires a plan covering the full pinned inventory"
        )
    directories = root / "clips"
    existing = {
        directory.name for directory in directories.iterdir() if directory.is_dir()
    }
    if not existing <= by_id.keys() or len(existing) != marker["clip_dirs"]:
        raise ValueError("saved clip directories differ from the stop record")
    states = [
        _clip_state(directories / clip_id, by_id[clip_id], rank, stop)
        for rank, clip_id in enumerate(ids, 1)
    ]
    confirmed = [row["clip_id"] for row in states if row["state"] == "confirmed"]
    if not 0 < len(confirmed) < len(ids) or len(confirmed) != marker["labels_json"]:
        raise ValueError("final label count differs from the partial stop record")
    saved_results = {
        path.parent.name
        for path in directories.glob("*/result.json")
        if path.stat().st_mtime <= stop
    }
    if (
        not saved_results <= set(confirmed)
        or len(saved_results) != marker["result_json"]
    ):
        raise ValueError("completed result receipts differ from the stop record")
    cache = plan.get("evidence_cache")
    results = [
        _confirmed(root, by_id[clip_id], Path(cache) if cache else None, guide, stop)
        for clip_id in confirmed
    ]
    attempts = saved_usage(root, sorted(directories.glob("*/*/attempt-????")), stop)
    launch = read_json(root / "launch-job.json")
    if marker["unit"] != f"{launch['unit']}.service":
        raise ValueError("stop and launch records refer to different jobs")
    elapsed = stop - _timestamp(launch["started_at"])
    if elapsed < 0:
        raise ValueError("the stop precedes the campaign launch")
    excluded = [row for row in states if row["state"] != "confirmed"]
    manifest = {
        "schema": "web_event_dataset_partial.v1",
        "version": plan["version"],
        "labels_schema": LABEL_SCHEMA,
        "guide_version": GUIDE_VERSION,
        "partial": True,
        "stopped_at_utc": marker["stopped_at_utc"],
        "target_clips": len(ids),
        "completed_clips": len(confirmed),
        "exclusions": excluded,
        "campaign": {
            "root": str(root),
            **{
                name: _reference(root, root / name)
                for name in (
                    _STOP_NAME,
                    "plan.json",
                    "inventory.json",
                    "launch-job.json",
                )
            },
        },
    }
    report = {
        **_report(
            results,
            {
                row["clip_id"]: row["reason"]
                for row in excluded
                if row["state"] == "failed_or_held"
            },
            attempts,
            elapsed,
        ),
        **usage_summary(attempts),
        **_distribution(states, results),
        "partial": True,
        "stopped_at_utc": marker["stopped_at_utc"],
        "target_clips": len(ids),
        "state_counts": Counter(row["state"] for row in states),
        "clip_states": states,
        "results": [
            _reference(root, directories / clip_id / "result.json")
            for clip_id in confirmed
        ],
        "completed_labels_without_result_at_stop": sorted(
            set(confirmed) - saved_results
        ),
        "pilot_comparison": _pilot_agreement(pilot, root, results, by_id)
        if pilot is not None
        else None,
    }
    _publish(root, dataset, manifest, report, results)
    return {
        "manifest": str(dataset / "manifest.json"),
        "report": str(dataset / "report.json"),
        "partial": True,
        "completed_clips": len(confirmed),
    }


def finalize_stopped(
    repo: Path,
    root: Path,
    dataset: Path,
    clips: list[InputClip],
    inventory: dict[str, object],
    pilot: Path | None = None,
) -> dict[str, Any]:
    """Validate and freeze a separate dataset using only pre-stop annotations."""
    for path in (root, pilot):
        if path is not None and (
            dataset.is_relative_to(path) or path.is_relative_to(dataset)
        ):
            raise ValueError("dataset and campaign paths must be separate")
    with (root / ".campaign.lock").open("rb") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        return _finalize_locked(repo, root, dataset, clips, inventory, pilot)
