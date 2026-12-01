"""Run resumable clip-level review through the shared Codex runner."""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
from pathlib import Path
from typing import Any

from src.tasks.annotation.migration.legacy_format.contracts import (
    read_json,
    sha256_file,
)
from src.tasks.ball_detection.data.store import BallFrameStore
from src.utils.io import json_value, write_json_atomic

from .evidence import Evidence, prepare_evidence, render_overlay, timestamps
from .inventory import InputClip
from .labels import (
    GUIDE_VERSION,
    LABEL_SCHEMA,
    RARE_SUBTYPES,
    Adjudication,
    ClipLabels,
    Review,
    compare_reviews,
    read_labels,
    to_labels,
    validate_review,
)
from .prompts import Stage, guide_text, review_prompt


def _freeze(path: Path, document: Any) -> None:
    if path.exists():
        if read_json(path) != json_value(document):
            raise ValueError(f"fixed campaign input differs: {path}")
    else:
        write_json_atomic(path, document)


def _tree_hash(root: Path) -> str:
    entries = [
        (path.relative_to(root).as_posix(), sha256_file(path))
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "receipt.json"
    ]
    return sha256(json.dumps(entries).encode()).hexdigest()


@dataclass(frozen=True)
class Attempt:
    review: Review
    session: str
    model: str
    run_path: Path
    rationale: str | None
    normalization: Path | None


@dataclass(frozen=True)
class Campaign:
    repo: Path
    output: Path
    version: str
    workers: int
    timeout: float
    retry_reason: str | None = None

    @property
    def runner(self) -> Path:
        return self.repo / ".agents/ops/lib/agent_exec.sh"

    def _evidence(
        self, clip: InputClip, store: BallFrameStore, target: Path
    ) -> Evidence:
        if target.exists():
            receipt = read_json(target / "receipt.json")
            if receipt["sha256"] != _tree_hash(target):
                raise ValueError(f"saved visual evidence changed: {clip.clip_id}")
            return Evidence(target, receipt["width"], receipt["height"])
        with tempfile.TemporaryDirectory(
            dir=target.parent, prefix=".evidence-"
        ) as staging:
            path = Path(staging)
            evidence = prepare_evidence(clip, store, path)
            write_json_atomic(
                path / "receipt.json",
                {
                    "width": evidence.width,
                    "height": evidence.height,
                    "sha256": _tree_hash(path),
                },
            )
            path.rename(target)
        return Evidence(target, evidence.width, evidence.height)

    def _attempt(
        self,
        stage: Stage,
        clip: InputClip,
        evidence: Evidence,
        guide: str,
        comparison: Path | None = None,
    ) -> Attempt:
        directory = evidence.path.parent / stage
        directory.mkdir(exist_ok=True)
        schema = Adjudication if stage == "adjudication" else Review
        schema_path = directory / "schema.json"
        _freeze(schema_path, schema.model_json_schema())
        prompt = review_prompt(
            stage,
            clip_id=clip.clip_id,
            frames=len(clip.manifest.frames),
            evidence=evidence.path,
            guide=guide,
        )
        evidence_receipt = (
            f"Evidence receipt SHA-256: {sha256_file(evidence.path / 'receipt.json')}."
        )
        prompt += f"{evidence_receipt}\n"
        context: tuple[str, ...] = (
            prompt.splitlines()[0],
            f"Clip ID: {clip.clip_id}",
            f"Read-only visual evidence directory: {evidence.path}",
            evidence_receipt,
        )
        if comparison is not None:
            comparison_input = f"Read the adjudication comparison at {comparison}."
            prompt += f"{comparison_input}\n"
            context += (comparison_input,)
        attempts = sorted(path for path in directory.glob("attempt-*") if path.is_dir())
        try:
            if attempts:
                return _read_attempt(
                    attempts[-1], stage, clip, schema_path, context=context
                )
        except (ValueError, OSError, KeyError) as exc:
            if not self.retry_reason:
                raise ValueError(
                    f"{stage} attempt failed for {clip.clip_id}: {exc}"
                ) from exc

        run = directory / f"attempt-{len(attempts) + 1:04d}"
        if attempts:
            _freeze(
                directory / f"{run.name}-retry.json",
                {
                    "prior_attempt": attempts[-1].name,
                    "reason": self.retry_reason,
                },
            )
        with tempfile.TemporaryDirectory(prefix="web-event-review-") as temporary:
            # An empty repo keeps unrelated project instructions and reviews out of
            # the worker's working directory while satisfying Codex's repo check.
            scratch = Path(temporary)
            subprocess.run(["git", "init", "--quiet", str(scratch)], check=True)
            completed = subprocess.run(
                [
                    str(self.runner),
                    "--role",
                    "implementation",
                    "--mode",
                    "read-only",
                    "--cwd",
                    str(scratch),
                    "--read-dir",
                    str(evidence.path),
                    "--prompt-file",
                    "-",
                    "--json-schema",
                    str(schema_path),
                    "--timeout",
                    str(self.timeout),
                    "--run-dir",
                    str(run),
                ],
                input=prompt,
                text=True,
                check=False,
                capture_output=True,
            )
        if completed.returncode and not (run / "result.json").is_file():
            # A launch refusal before runner registration is still a paid-attempt candidate.
            run.mkdir(exist_ok=True)
            write_json_atomic(
                run / "launch_failure.json",
                {
                    "exit_code": completed.returncode,
                    "error": completed.stderr.strip()[-2000:],
                },
            )
        return _read_attempt(
            run, stage, clip, schema_path, context=context, prompt=prompt
        )

    def _clip(
        self, clip: InputClip, store: BallFrameStore, guide: str
    ) -> dict[str, object]:
        directory = self.output / "clips" / clip.clip_id
        directory.mkdir(parents=True, exist_ok=True)
        evidence = self._evidence(clip, store, directory / "evidence")
        primary = self._attempt("primary", clip, evidence, guide)
        audit = self._attempt("audit", clip, evidence, guide)
        if primary.session == audit.session:
            raise ValueError(f"primary and audit share a session: {clip.clip_id}")
        agreement = compare_reviews(primary.review, audit.review, timestamps(clip))
        adjudication = None
        if agreement.needs_adjudication:
            comparison = directory / "comparison.json"
            _freeze(
                comparison,
                {
                    "primary": primary.review.model_dump(),
                    "audit": audit.review.model_dump(),
                    "agreement": agreement,
                },
            )
            adjudication = self._attempt(
                "adjudication", clip, evidence, guide, comparison
            )
            if adjudication.session in (primary.session, audit.session):
                raise ValueError(
                    f"adjudication shares an earlier session: {clip.clip_id}"
                )
        selected = adjudication if adjudication is not None else primary
        labels = to_labels(
            clip,
            selected.review,
            model=selected.model,
            adjudicated=adjudication is not None,
        )
        dumped = labels.model_dump(by_alias=True)
        _freeze(directory / "labels.json", dumped)
        read_labels(read_json(directory / "labels.json"), clip)
        overlay = directory / "review.mp4"
        if not overlay.exists():
            partial = directory / ".review.partial.mp4"
            render_overlay(clip, evidence, labels, partial)
            partial.replace(overlay)
        result = {
            "clip_id": clip.clip_id,
            "youtube_id": clip.youtube_id,
            "channel": clip.channel.name,
            "split": labels.split,
            "evidence": _reference(self.output, evidence.path / "receipt.json"),
            "primary": _reference(self.output, primary.run_path / "final.md"),
            "audit": _reference(self.output, audit.run_path / "final.md"),
            "agreement": agreement,
            "adjudication": (
                _reference(self.output, adjudication.run_path / "final.md")
                if adjudication is not None
                else None
            ),
            "adjudication_rationale": adjudication.rationale
            if adjudication is not None
            else None,
            "labels": _reference(self.output, directory / "labels.json"),
            "overlay": _reference(self.output, overlay),
            "subtypes": Counter(event.subtype for event in labels.events),
            "excluded": len(labels.excluded_events),
            "unlabelable": len(labels.unlabelable),
        }
        normalization = [
            _reference(self.output, attempt.normalization)
            for attempt in (primary, audit, adjudication)
            if attempt is not None and attempt.normalization is not None
        ]
        if normalization:
            result["normalization"] = normalization
        _freeze(directory / "result.json", result)
        return result

    def run(
        self,
        clips: list[InputClip],
        store: BallFrameStore,
        inventory: Path,
    ) -> dict[str, object]:
        self.output.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (self.output / ".campaign.lock").open("a") as lock:
            flock(lock, LOCK_EX | LOCK_NB)
            return self._run_locked(clips, store, inventory)

    def _execution_revision(self, proposed: dict[str, object]) -> Path | None:
        path = self.output / "plan.json"
        if not path.exists():
            _freeze(path, proposed)
            return None
        initial = read_json(path)
        if initial == proposed:
            return None
        mutable = {"code_sha256", "timeout_seconds", "workers"}
        if {key: initial[key] for key in initial.keys() - mutable} != {
            key: proposed[key] for key in proposed.keys() - mutable
        }:
            raise ValueError(
                "recovery changed fixed clip, inventory, guide, label schema or runner settings"
            )
        digest = sha256(json.dumps(proposed, sort_keys=True).encode()).hexdigest()
        revision = self.output / "plan-revisions" / f"{digest}.json"
        receipt = {"initial_plan": _reference(self.output, path), "plan": proposed}
        if revision.exists():
            saved = read_json(revision)
            if not saved["reason"] or saved != {**receipt, "reason": saved["reason"]}:
                raise ValueError(
                    "saved execution revision differs from the proposed plan"
                )
        else:
            if not self.retry_reason or (self.output / "manifest.json").exists():
                raise ValueError(
                    "changing an incomplete campaign plan requires --retry-reason"
                )
            _freeze(revision, {**receipt, "reason": self.retry_reason})
        return revision

    def _run_locked(
        self,
        clips: list[InputClip],
        store: BallFrameStore,
        inventory: Path,
    ) -> dict[str, object]:
        guide = guide_text(self.repo)
        started = time.monotonic()
        revision = self._execution_revision(
            {
                "schema": "web_event_campaign.v1",
                "version": self.version,
                "clip_ids": [clip.clip_id for clip in clips],
                "inventory_sha256": sha256_file(inventory),
                "guide_version": GUIDE_VERSION,
                "guide_sha256": sha256(guide.encode()).hexdigest(),
                "label_schema_sha256": sha256(
                    json.dumps(ClipLabels.model_json_schema(), sort_keys=True).encode()
                ).hexdigest(),
                "runner_settings_sha256": sha256_file(
                    self.runner.with_name("agents.conf")
                ),
                "code_sha256": {
                    path.name: sha256_file(path)
                    for path in Path(__file__).parent.glob("*.py")
                },
                "timeout_seconds": self.timeout,
                "workers": self.workers,
            },
        )
        _freeze(
            self.output / "web_event_labels.v1.schema.json",
            ClipLabels.model_json_schema(),
        )
        results = []
        failures = {}
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = {
                pool.submit(self._clip, clip, store, guide): clip for clip in clips
            }
            for future in as_completed(futures):
                clip = futures[future]
                try:
                    results.append(future.result())
                except (
                    ValueError,
                    OSError,
                    KeyError,
                    subprocess.SubprocessError,
                ) as exc:
                    failures[clip.clip_id] = str(exc)
                print(
                    f"{clip.clip_id}: {failures.get(clip.clip_id, 'reviewed')}",
                    flush=True,
                )
        results.sort(key=lambda result: str(result["clip_id"]))
        attempts = [
            _attempt_stats(path)
            for path in sorted(self.output.glob("clips/*/*/attempt-????"))
        ]
        report_path = self.output / "report.json"
        manifest_path = self.output / "manifest.json"
        report: dict[str, object]
        if manifest_path.exists():
            if failures:
                raise ValueError("previous publication could not be revalidated")
            report = read_json(report_path)
        else:
            report = _report(results, failures, attempts, time.monotonic() - started)
            write_json_atomic(report_path, report)
        if failures:
            raise ValueError(f"{len(failures)} clip reviews failed; see report.json")
        _freeze(
            manifest_path,
            {
                "schema": "web_event_dataset.v1",
                "version": self.version,
                "labels_schema": LABEL_SCHEMA,
                "labels_schema_file": _reference(
                    self.output, self.output / "web_event_labels.v1.schema.json"
                ),
                "plan": _reference(self.output, self.output / "plan.json"),
                "execution_revision": (
                    _reference(self.output, revision) if revision is not None else None
                ),
                "report": _reference(self.output, report_path),
                "guide_version": GUIDE_VERSION,
                "clips": results,
                "class_by_channel": report["class_by_channel"],
            },
        )
        return report


def _reference(root: Path, path: Path) -> dict[str, str]:
    return {"path": path.relative_to(root).as_posix(), "sha256": sha256_file(path)}


def _read_attempt(
    path: Path,
    stage: Stage,
    clip: InputClip,
    schema_path: Path,
    *,
    context: tuple[str, ...],
    prompt: str | None = None,
) -> Attempt:
    run = read_json(path / "result.json")
    if run["result"] != "completed":
        raise ValueError(
            f"{stage} {path.name}: {run.get('turn_end_reason') or run['result']}"
            f" {run.get('error') or ''}"
        )
    saved_prompt = (path / "prompt.md").read_bytes()
    if (
        run["prompt_sha256"] != sha256(saved_prompt).hexdigest()
        or run["contract"]["json_schema_sha256"] != sha256_file(schema_path)
        or not set(context).issubset(saved_prompt.decode().splitlines())
        or (prompt is not None and saved_prompt != prompt.encode())
    ):
        raise ValueError(f"{stage} {path.name}: review inputs differ")
    runtime = run["runtime"]
    session = runtime["session_id"]
    model = run["contract"]["settings"]["selected"]["model"]
    if (
        not isinstance(session, str)
        or not session
        or not isinstance(model, str)
        or not model
    ):
        raise ValueError(f"{stage} {path.name}: missing session or model lineage")
    raw = read_json(path / "final.md")
    rationale = None
    if stage == "adjudication":
        adjudication = Adjudication.model_validate(raw)
        review, rationale = adjudication.review, adjudication.rationale
        if not rationale.strip():
            raise ValueError("missing adjudication rationale")
    else:
        review = Review.model_validate(raw)
    # Same scope as the Meiji V4 reader: near/far denotes the hitter of a shot.
    # Keep the original response and record the fields omitted from the label.
    events = []
    omitted = []
    for event in review.events:
        if event.kind != "shot" and event.player_hint is not None:
            omitted.append(
                {"frame": event.frame, "kind": event.kind, "value": event.player_hint}
            )
            event = event.model_copy(update={"player_hint": None})
        events.append(event)
    if omitted:
        review = review.model_copy(update={"events": events})
    validate_review(review, clip.clip_id, len(clip.manifest.frames))
    normalization = None
    if omitted:
        normalization = path.with_name(f"{path.name}-normalization.json")
        _freeze(
            normalization,
            {
                "stage": stage,
                "response_sha256": sha256_file(path / "final.md"),
                "omitted_nonshot_player_hints": omitted,
            },
        )
    return Attempt(review, session, model, path, rationale, normalization)


def _attempt_stats(path: Path) -> dict[str, Any]:
    result = path / "result.json"
    run = read_json(result) if result.exists() else {}
    runtime = run.get("runtime", {})
    started, finished = run.get("started_at"), run.get("finished_at")
    return {
        "clip_id": path.parent.parent.name,
        "stage": path.parent.name,
        "attempt": path.name,
        "result": run.get("result", "launch_incomplete"),
        "exit_reason": run.get("turn_end_reason"),
        "agent_spawned": run.get("agent_spawned"),
        "session_id": runtime.get("session_id"),
        "model": run.get("contract", {}).get("settings", {}).get("selected"),
        "wall_seconds": (
            finished - started
            if isinstance(started, (int, float)) and isinstance(finished, (int, float))
            else None
        ),
        "usage": runtime.get("usage", {}).get("value"),
    }


def _report(
    results: list[dict[str, Any]],
    failures: dict[str, str],
    attempts: list[dict[str, Any]],
    elapsed: float,
) -> dict[str, Any]:
    by_channel: dict[str, Counter[str]] = {}
    totals: Counter[str] = Counter()
    metrics: Counter[str] = Counter()
    tokens: Counter[str] = Counter()
    for result in results:
        by_channel.setdefault(result["channel"], Counter()).update(result["subtypes"])
        totals.update(result["subtypes"])
        agreement = result["agreement"]
        metrics["matched"] += len(agreement.matched)
        metrics["primary_only"] += len(agreement.primary_only)
        metrics["audit_only"] += len(agreement.audit_only)
        metrics["adjudicated_clips"] += agreement.needs_adjudication
        for row in agreement.matched:
            differences = row["differences"]
            metrics["matched_with_differences"] += bool(differences)
            metrics["matched_kind_subtype_status_disagreement"] += bool(
                {"kind", "subtype", "status"}.intersection(differences)
            )
    observed_usage = [
        attempt["usage"] for attempt in attempts if attempt["usage"] is not None
    ]
    for usage in observed_usage:
        tokens.update(usage)
    union = metrics["matched"] + metrics["primary_only"] + metrics["audit_only"]
    disagree = (
        metrics["matched_with_differences"]
        + metrics["primary_only"]
        + metrics["audit_only"]
    )
    return {
        "completed_clips": len(results),
        "failures": failures,
        "run_wall_seconds": elapsed,
        "attempt_count": len(attempts),
        "attempts_with_usage": len(observed_usage),
        "worker_wall_seconds": sum(
            attempt["wall_seconds"] or 0 for attempt in attempts
        ),
        "tokens": tokens,
        "attempts": attempts,
        "audit": dict(metrics),
        "event_disagreement_rate": disagree / union if union else None,
        "rare_subtypes": {subtype: totals[subtype] for subtype in RARE_SUBTYPES},
        "class_by_channel": by_channel,
    }
