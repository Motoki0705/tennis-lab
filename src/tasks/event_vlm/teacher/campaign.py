"""Generate, compare, adjudicate, audit, repair and publish train teachers."""

from __future__ import annotations

import fcntl
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.tasks.ball_refiner_3d.post_training.dataset import verify_file
from src.tasks.event_vlm.inputs import (
    InputPlan,
    InputSettings,
    derive_input,
    render_frame_sheets,
    validate_teacher,
)
from src.tasks.event_vlm.schema import Asset, Candidate, Observation, Teacher, Window
from src.tasks.event_vlm.sources import within
from src.tennis_scene.pipeline.provenance.source_identity import source_commit
from src.utils.io import load_json, write_json_atomic

from .codex import Attempt, Codex, CodexSettings, collect_attempts
from .planning import (
    Scope,
    Target,
    digest,
    load_train,
    select_audit,
    select_pilot,
    target_for,
)
from .prompts import (
    Adjudication,
    Audit,
    Draft,
    Stage,
    adjudication_prompt,
    audit_prompt,
    generate_prompt,
)
from .report import publish, verify_release


@dataclass(frozen=True)
class Sheets:
    plan: InputPlan
    images: tuple[Path, ...]


def prepare_sheets(plan: InputPlan, dataset: Path, output: Path) -> Sheets:
    if not output.exists():
        render_frame_sheets(plan, dataset, output)
    manifest = load_json(output / "manifest.json")
    if manifest["input_sha256"] != plan.sha256:
        raise ValueError(f"Saved frame sheets differ from the pinned plan: {output}")
    images = []
    for row in manifest["sheets"]:
        asset = Asset.model_validate(row)
        path = within(output, asset.path)
        verify_file(path, asset.sha256)
        images.append(path)
    if not images:
        raise ValueError(f"No frame sheets in {output}")
    return Sheets(plan, tuple(images))


@dataclass
class Case:
    candidate: Candidate
    window: Window
    directory: Path
    expected: Target
    shared: Sheets | None = None
    context_sha256: str | None = None
    blind: Draft | None = None
    adjudication: Adjudication | None = None
    initial_draft: Draft | None = None
    initial: Teacher | None = None
    audit: Audit | None = None
    repair: Draft | None = None
    revised: Teacher | None = None
    reaudit: Audit | None = None
    accepted: Teacher | None = None
    disposition: str = "pending"
    reason: str | None = None

    @property
    def identifier(self) -> str:
        identifier: str = self.candidate.candidate_id
        return identifier

    def finish(self, disposition: str, reason: str) -> None:
        self.disposition = disposition
        self.reason = reason

    def row(self) -> dict[str, Any]:
        assert self.shared and self.blind and self.reason
        return {
            "candidate_id": self.identifier,
            "source": self.candidate.source,
            "split": self.candidate.split,
            "expected": asdict(self.expected),
            "blind": self.blind.model_dump(mode="json"),
            "blind_agrees": self.expected.agrees(self.blind),
            "adjudication": self.adjudication.model_dump(mode="json")
            if self.adjudication
            else None,
            "adjudication_input_sha256": self.context_sha256,
            "initial": self.initial.model_dump(mode="json") if self.initial else None,
            "audit": self.audit.model_dump(mode="json") if self.audit else None,
            "repair": self.repair.model_dump(mode="json") if self.repair else None,
            "reaudit": self.reaudit.model_dump(mode="json") if self.reaudit else None,
            "disposition": self.disposition,
            "reason": self.reason,
            "input_sha256": self.shared.plan.sha256,
            "case_directory": f"cases/{self.directory.name}",
        }


@dataclass(frozen=True)
class Campaign:
    dataset: Path
    settings: InputSettings
    context_before_s: float
    context_after_s: float
    codex: Codex

    def teacher(
        self,
        case: Case,
        draft: Draft,
        attempt: Attempt,
        *,
        conditioned: bool,
        revision: Teacher | None = None,
    ) -> Teacher:
        assert (
            case.shared
            and attempt.usage
            and attempt.finished_at
            and attempt.elapsed_s is not None
        )
        observations = tuple(
            Observation(
                observation_id=observation.observation_id,
                camera_id=observation.camera_id,
                relative_frame=observation.source_frame - case.window.target_frame,
                relative_time_s=float(
                    case.shared.plan.relative_time(observation.source_frame)
                ),
                text=observation.text,
            )
            for observation in draft.observations
        )
        teacher = Teacher(
            status=draft.status,
            kind=draft.kind,
            subtype=draft.subtype,
            rationale=draft.rationale,
            observations=observations,
            temporal_order=draft.temporal_order,
            evidence=draft.evidence,
            candidate_id=case.identifier,
            split=case.candidate.split,
            teacher_model=self.codex.settings.model,
            teacher_model_version="unreported",
            prompt_sha256=attempt.prompt_sha256,
            input_sha256=case.shared.plan.sha256,
            generated_at=attempt.finished_at,
            input_tokens=attempt.usage.input_tokens,
            output_tokens=attempt.usage.output_tokens,
            elapsed_s=attempt.elapsed_s,
            label_source=(
                "score_clip_fp"
                if case.expected.status == "no_event"
                else "web_annotation"
                if case.candidate.source == "web_annotation"
                else "v4"
            ),
            label_conditioned=conditioned,
            audit_status="pending",
            revision_of_sha256=digest(revision.model_dump_json()) if revision else None,
        )
        validate_teacher(teacher, case.candidate, case.shared.plan)
        return teacher

    def _generate(
        self,
        case: Case,
        stage: Stage,
        prompt: str,
        *,
        conditioned: bool,
        revision: Teacher | None = None,
    ) -> tuple[Draft, Teacher]:
        assert case.shared

        def check(draft: Draft) -> None:
            # Validate the payload against the same input contract before a
            # response is recorded as reusable.
            assert case.shared
            self._check_draft(draft, case.shared.plan)

        draft, attempt = self.codex.call(
            case.directory / stage,
            case.identifier,
            stage,
            prompt,
            case.shared.images,
            Draft,
            check,
        )
        return draft, self.teacher(
            case, draft, attempt, conditioned=conditioned, revision=revision
        )

    @staticmethod
    def _check_draft(draft: Draft, plan: InputPlan) -> None:
        by_id = {
            observation.observation_id: observation
            for observation in draft.observations
        }
        if len(by_id) != len(draft.observations) or sorted(by_id) != sorted(
            draft.temporal_order
        ):
            raise ValueError("Temporal order must list each observation once")
        frames = [by_id[key].source_frame for key in draft.temporal_order]
        if frames != sorted(frames):
            raise ValueError("Temporal order must follow source frames")
        if (
            len(set(draft.evidence)) != len(draft.evidence)
            or not set(draft.evidence) <= by_id.keys()
            or (draft.status != "unresolved" and not draft.evidence)
        ):
            raise ValueError("Decision evidence must reference distinct observations")
        if any(
            observation.camera_id not in plan.settings.camera_ids
            or observation.source_frame not in plan.source_frames
            for observation in draft.observations
        ):
            raise ValueError(
                "Observation references a frame or camera outside shared input"
            )

    def blind_generate(self, case: Case) -> None:
        shared = prepare_sheets(
            derive_input(case.window, self.settings),
            self.dataset,
            case.directory / "shared",
        )
        case.shared = shared
        case.blind, teacher = self._generate(
            case,
            "blind",
            generate_prompt(shared.plan, len(shared.images)),
            conditioned=False,
        )
        if case.expected.agrees(case.blind):
            case.initial_draft, case.initial = case.blind, teacher

    def adjudicate(self, case: Case) -> None:
        assert case.shared
        settings = InputSettings(
            before_s=self.context_before_s,
            after_s=self.context_after_s,
            sample_fps=self.settings.sample_fps,
            size=(480, 270),
            camera_ids=tuple(view.camera_id for view in case.window.camera_views),
            context="teacher_only",
        )
        expanded = prepare_sheets(
            derive_input(case.window, settings),
            self.dataset,
            case.directory / "adjudication-input",
        )
        case.context_sha256 = expanded.plan.sha256
        review, _ = self.codex.call(
            case.directory / "adjudicate",
            case.identifier,
            "adjudicate",
            adjudication_prompt(
                case.candidate, case.expected, case.shared.plan, len(case.shared.images)
            ),
            case.shared.images + expanded.images,
            Adjudication,
        )
        case.adjudication = review
        label_basis = (
            case.candidate.ground_truth is not None
            or bool(case.candidate.nearby_excluded_contacts)
            or case.expected.status == "no_event"
        )
        if review.verdict == "label_issue" and label_basis:
            case.finish("label_issue", review.reason)
        elif case.expected.exclusion:
            case.finish("excluded", f"{case.expected.exclusion}. {review.reason}")
        elif review.verdict != "confirm":
            case.finish("excluded", review.reason)

    def regenerate(self, case: Case) -> None:
        assert (
            case.shared and case.adjudication and case.adjudication.verdict == "confirm"
        )
        draft, teacher = self._generate(
            case,
            "conditioned",
            generate_prompt(
                case.shared.plan, len(case.shared.images), expected=case.expected
            ),
            conditioned=True,
        )
        if case.expected.agrees(draft):
            case.initial_draft, case.initial = draft, teacher
        else:
            case.finish(
                "excluded",
                f"Label-conditioned response lacks a supported expected decision. {draft.rationale}",
            )

    def _audit(self, case: Case, stage: Stage, draft: Draft) -> Audit:
        assert case.shared
        result, _ = self.codex.call(
            case.directory / stage,
            case.identifier,
            stage,
            audit_prompt(case.shared.plan, len(case.shared.images), draft),
            case.shared.images,
            Audit,
        )
        return result

    def _adopt(self, case: Case, teacher: Teacher, audit: Audit) -> None:
        assert case.shared and audit.verdict == "pass"
        if not case.expected.agrees(teacher):
            case.finish(
                "excluded",
                f"Revised decision differs from the eligible target. {teacher.rationale}",
            )
            return
        accepted = Teacher.model_validate(
            {
                **teacher.model_dump(),
                "audit_status": "accepted",
                "audit_reason": audit.reason,
            }
        )
        validate_teacher(accepted, case.candidate, case.shared.plan, for_training=True)
        case.accepted = accepted
        case.finish("accepted", audit.reason)

    def audit(self, case: Case) -> None:
        assert case.initial_draft and case.initial
        case.audit = self._audit(case, "audit", case.initial_draft)
        if case.audit.verdict == "pass":
            self._adopt(case, case.initial, case.audit)

    def repair(self, case: Case) -> None:
        assert case.shared and case.initial_draft and case.initial and case.audit
        case.repair, case.revised = self._generate(
            case,
            "repair",
            generate_prompt(
                case.shared.plan,
                len(case.shared.images),
                expected=case.expected if case.initial.label_conditioned else None,
                previous=case.initial_draft,
                audit=case.audit,
            ),
            conditioned=case.initial.label_conditioned,
            revision=case.initial,
        )

    def reaudit(self, case: Case) -> None:
        assert case.repair and case.revised
        case.reaudit = self._audit(case, "reaudit", case.repair)
        if case.reaudit.verdict == "fail":
            case.finish("excluded", case.reaudit.reason)
            return
        self._adopt(case, case.revised, case.reaudit)


def _phase(
    executor: ThreadPoolExecutor,
    operation: Callable[[Case], None],
    cases: list[Case],
    timing: dict[str, float],
) -> None:
    name = operation.__name__
    print(f"{name}: {len(cases)} candidate(s)", flush=True)
    started = time.monotonic()
    futures = [executor.submit(operation, case) for case in cases]
    try:
        for future in as_completed(futures):
            future.result()
    except BaseException:
        for future in futures:
            future.cancel()
        raise
    finally:
        timing[name] = round(time.monotonic() - started, 3)


def run(
    dataset: Path,
    manifest_sha256: str,
    work: Path,
    output: Path,
    scope: Scope,
    workers: int,
    seed: int,
    pilot_size: int,
    settings: InputSettings,
) -> None:
    if workers < 1 or (scope == "pilot" and workers > 10):
        raise ValueError("Pilot accepts 1–10 concurrent Codex sessions")
    dataset, work, output = dataset.resolve(), work.resolve(), output.resolve()
    for left, right in ((dataset, work), (dataset, output), (work, output)):
        if left.is_relative_to(right) or right.is_relative_to(left):
            raise ValueError("Dataset, work and release directories must be disjoint")
    train = load_train(dataset, manifest_sha256)
    candidates = train.candidates
    ids = (
        select_pilot(candidates.values(), pilot_size, seed)
        if scope == "pilot"
        else sorted(candidates)
    )
    codex = Codex(CodexSettings.from_checkout(), source_commit())
    config = {
        "schema_version": "event_vlm.teacher_campaign.v1",
        "scope": scope,
        "input_manifest_sha256": manifest_sha256,
        "shared_settings": settings.model_dump(mode="json"),
        "codex": asdict(codex.settings),
        "selected": ids,
        "seed": seed,
    }
    work.mkdir(parents=True, exist_ok=True)
    with (work / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_path = work / "campaign.json"
        if config_path.exists() and load_json(config_path) != config:
            raise ValueError("Existing campaign pins or candidate selection differ")
        if output.exists():
            verify_release(dataset, manifest_sha256, output, expected_config=config)
            return
        write_json_atomic(config_path, config)

        cases = [
            Case(
                candidates[key],
                train.windows[key],
                work / "cases" / digest(key),
                target_for(candidates[key]),
            )
            for key in ids
        ]
        campaign = Campaign(dataset, settings, train.before_s, train.after_s, codex)
        started = datetime.now(UTC)
        run_path = work / "runs" / f"{started.strftime('%Y%m%dT%H%M%S.%fZ')}.json"
        timing: dict[str, float] = {}
        run_record: dict[str, Any] = {
            "started_at": started.isoformat(),
            "workers": workers,
            "code_commit": codex.code_commit,
        }
        write_json_atomic(run_path, run_record)
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                _phase(pool, campaign.blind_generate, cases, timing)
                differing = [case for case in cases if case.initial is None]
                _phase(pool, campaign.adjudicate, differing, timing)
                regenerate = [
                    case for case in differing if case.disposition == "pending"
                ]
                _phase(pool, campaign.regenerate, regenerate, timing)
                drafts = {
                    case.identifier: case.initial
                    for case in cases
                    if case.initial is not None
                }
                audit_plan = select_audit(candidates, drafts, seed)
                write_json_atomic(work / "audit-plan.json", audit_plan)
                selected = set().union(
                    *(row["mandatory"] + row["sampled"] for row in audit_plan)
                )
                independent = [case for case in cases if case.identifier in selected]
                for case in cases:
                    if case.initial and case.identifier not in selected:
                        case.finish(
                            "not_sampled",
                            "Eligible draft outside the independent audit sample",
                        )
                _phase(pool, campaign.audit, independent, timing)
                failed = [
                    case
                    for case in independent
                    if case.audit and case.audit.verdict == "fail"
                ]
                _phase(pool, campaign.repair, failed, timing)
                _phase(pool, campaign.reaudit, failed, timing)
            attempts = collect_attempts(work)
            run_record.update(
                finished_at=datetime.now(UTC).isoformat(),
                stage_elapsed_s=timing,
                state="completed",
            )
            write_json_atomic(run_path, run_record)
            publish(
                output,
                work,
                train,
                config,
                cases,
                audit_plan,
                attempts,
                codex.code_commit,
            )
        except BaseException:
            run_record.update(
                finished_at=datetime.now(UTC).isoformat(),
                stage_elapsed_s=timing,
                state="failed",
            )
            write_json_atomic(run_path, run_record)
            raise
        print(output, flush=True)
