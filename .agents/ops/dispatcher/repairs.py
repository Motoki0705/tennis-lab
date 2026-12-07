"""Owner-registered repair capability for a detached automatic progression."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lib.agent_settings import implementation_model, session_contract
from lib.repair_turn import instruction, request
from parent import worker_preflight, worker_prs
from parent.execution import authorization
from parent.policy import digest, nonempty
from parent.session import ParentSession
from parent.worker_instruction import prepare_instruction
from worker_logs import service as worker_logs

from .runtime import load

if TYPE_CHECKING:
    from .supervisor import Supervisor


def source(
    control: Supervisor, row: dict[str, Any], child: int
) -> tuple[str, dict[str, Any]]:
    from .supervisor import resume_job

    jobs = [
        j
        for j in row["dispatch"]["jobs"].values()
        if j["child"] == child and j.get("worker_name", "primary") == "primary"
    ]
    if not jobs or any(j["phase"] != "ended" for j in jobs):
        raise ValueError("repair requires the creating worker to have ended")
    previous = resume_job(row, max(jobs, key=lambda j: j["sequence"]))
    if previous is None:
        raise ValueError("repair requires a resumable creating worker")
    directory = str(Path(previous["directory"]) / "runtime")
    record = load(Path(directory) / "result.json")
    nonempty(record.get("runtime", {}).get("session_id"), "creating worker session")
    control._check_contract(previous, record)
    # Runtime inspection is supplied by the configured runner, as for normal resumes.
    from .runtime import Runtime

    runtime = Runtime(Path(previous["runner"]))
    proof = runtime.inspect(Path(directory))
    if (
        not runtime.ended(proof)
        or proof["record"] != record
        or record.get("recovery_error")
    ):
        raise ValueError("repair source termination/evidence is unconfirmed")
    settings = record["contract"]["settings"]
    if "repair" not in record["contract"] and settings["selected"]["effort"] != "max":
        raise ValueError("normal worker effort must be max")
    return directory, record


def register_progression(
    session: ParentSession,
    progression_id: str,
    *,
    child: int,
    pr: int,
    review_run_id: str | None = None,
) -> dict[str, Any]:
    """Called by the actual owner while registering automatic progression."""
    from .supervisor import resume_job

    request(progression_id, pr)
    row = session.owner()
    dispatch = row.get("dispatch")
    if (
        not dispatch
        or dispatch["session"] != row["session"]
        or dispatch["phase"] not in {"running", "waiting"}
    ):
        raise ValueError(
            "progression registration requires an accepted dispatcher owner"
        )
    session.agreed()
    task = row["tasks"].get(str(child), {})
    if (
        not task.get("delegated")
        or task.get("agent") != "codex"
        or not task.get("worker_ended")
        or task.get("stopped")
    ):
        raise ValueError("progression requires the ended creating Codex worker")
    jobs = [
        j
        for j in dispatch["jobs"].values()
        if j["child"] == child and j.get("worker_name", "primary") == "primary"
    ]
    if not jobs:
        raise ValueError("creating worker runtime is missing")
    previous = max(jobs, key=lambda j: j["sequence"])
    if (
        previous["phase"] != "ended"
        or previous["delegation_id"] != task["delegation_id"]
    ):
        raise ValueError("creating worker runtime differs from the delegation")
    origin = resume_job(row, previous)
    if origin is None:
        raise ValueError("creating worker has no completed current turn")
    record = load(Path(origin["directory"]) / "runtime/result.json")
    value = {
        "owner": row["session"],
        "generation": row["generation"],
        "assignment_id": dispatch["assignment_id"],
        "authorization": authorization(session),
        "child": child,
        "pr": pr,
        "delegation_id": task["delegation_id"],
        "source_contract": session_contract(record["contract"]),
        "source_session": nonempty(
            record.get("runtime", {}).get("session_id"), "creating worker session"
        ),
    }
    if review_run_id is not None:
        from lib.review_settings import run_id

        value["review_run_id"] = run_id(review_run_id)
    registrations = row.setdefault("repair_progressions", {})
    if progression_id in registrations and registrations[progression_id] != value:
        raise ValueError("progression ID is already registered to another target/owner")
    registrations[progression_id] = copy.deepcopy(value)
    session.store.save()
    return copy.deepcopy(value)


def require_committed_progression(
    control: Supervisor,
    key: str,
    row: dict[str, Any],
    progression_id: str,
    saved: dict[str, Any],
) -> None:
    """A prepared registry entry gains authority when the run saves its binding."""
    from lib.ops_review.blocker_resolution import TERMINAL_STAGES
    from lib.ops_review.merge_gate_impl import progression_ids, state_path
    from lib.ops_review.progression import progression_subject, read

    if "review_run_id" not in saved:
        return  # Existing registrations predate the durable run binding.
    identifier = saved["review_run_id"]
    if identifier in row.get("progression_holds", {}):
        raise ValueError("progression_held")
    reason = "repair registration requires a committed progression binding"
    try:
        if identifier not in progression_ids(row):
            raise ValueError(reason)
        state = read(state_path(control.store, identifier))
        repo, parent = progression_subject(state)
        target = state["targets"][str(saved["pr"])]
        worker = target["worker"]
        source = worker["source"]
        if (
            state["id"] != identifier
            or f"{repo.casefold()}#{parent}" != key
            or state["request"]["review_run_id"] != identifier
            or state["request"]["authorization"] != saved["authorization"]
            or state["owner"] != saved["owner"]
            or state["generation"] != saved["generation"]
            or target["number"] != saved["pr"]
            or target["stage"] in TERMINAL_STAGES
            or worker["kind"] != "dispatcher"
            or worker["progression_id"] != progression_id
            or worker["child"] != saved["child"]
            or worker["delegation_id"] != saved["delegation_id"]
            or source["session_id"] != saved["source_session"]
            or source["contract"] != saved["source_contract"]
        ):
            raise ValueError(reason)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(reason) from exc


def require_registration(
    control: Supervisor, key: str, row: dict[str, Any], progression_id: str
) -> dict[str, Any]:
    saved = row.get("repair_progressions", {}).get(progression_id)
    dispatch = row["dispatch"]
    if not isinstance(saved, dict) or dispatch["phase"] not in {"running", "waiting"}:
        raise ValueError("repair requires an owner-registered automatic progression")
    require_committed_progression(control, key, row, progression_id, saved)
    control._authorized(key, row)
    task = row["tasks"].get(str(saved["child"]), {})
    if (
        saved["owner"] != row["session"]
        or saved["generation"] != row["generation"]
        or saved["assignment_id"] != dispatch["assignment_id"]
        or saved["authorization"] != authorization(control._session(key, row))
        or task.get("authorization") != saved["authorization"]
        or task.get("delegation_id") != saved["delegation_id"]
        or task.get("stopped")
    ):
        raise ValueError("repair progression owner/authority/delegation changed")
    return dict(saved)


def reserve(
    control: Supervisor, parent: int, progression_id: str, repair_id: str, details: str
) -> str:
    """Reserve once without claiming or impersonating the parent runtime."""
    with control.store.locked():
        key = f"{control.gh.repo.casefold()}#{parent}"
        row = control.store.parents[key]
        saved = require_registration(control, key, row, progression_id)
        repair = request(repair_id, saved["pr"])
        details = nonempty(details, "repair failure/gate details")
        dispatch = row["dispatch"]
        for job in dispatch["jobs"].values():
            if job.get("repair", {}).get("repair_id") == repair_id:
                if (
                    job["repair"] != repair
                    or job.get("progression_id") != progression_id
                    or job.get("repair_details_sha256") != digest(details)
                ):
                    raise ValueError("repair ID is already bound to another request")
                return str(job["id"])
        child = saved["child"]
        task = row["tasks"][str(child)]
        session = control._session(key, row)
        session.agreed()
        _, items = session.work_items()
        if child not in items:
            raise ValueError("repair target is no longer a child of this parent")
        worker_prs.require_current_pr(
            control.gh.repo,
            child,
            task["branch"],
            control.gh.pulls({child}),
            repair_pr=saved["pr"],
        )
        if (
            sum(
                j["role"] == "implementation" and j["phase"] != "ended"
                for j in dispatch["jobs"].values()
            )
            >= dispatch["child_limit"]
        ):
            raise ValueError("implementation runtime limit reached")
        directory, record = source(control, row, child)
        implementation_model(
            None, previous=record["contract"]["settings"]["selected"]["model"]
        )
        if (
            session_contract(record["contract"]) != saved["source_contract"]
            or record["runtime"]["session_id"] != saved["source_session"]
        ):
            raise ValueError("repair source model/session/contract changed")
        phase, specific = worker_preflight.prepare_turn(
            session,
            child,
            instruction(repair, details),
            resume=True,
            previous_record=record,
            previous_directory=Path(directory),
        )
        if phase["phase"] != "implementing":
            raise ValueError("repair requires an implementation turn")
        phase["turns"][-1]["repair"] = repair
        turn = worker_preflight.commit_turn(task, phase)
        prepared = prepare_instruction(
            parent,
            child,
            Path(task["worktree"]),
            task["branch"],
            items[child].body,
            specific,
            turn,
        )
        worker_logs.capture(session, child, items[child].body, prepared)
        task.pop("worker_ended", None)
        task["restart_evidence"] = f"Automatic repair {repair_id} for PR {saved['pr']}"
        job = control._job(
            key,
            row,
            child=child,
            delegation_id=task["delegation_id"],
            prompt=prepared.text,
            model=record["contract"]["settings"]["selected"]["model"],
            resume_from=directory,
        )
        job.update(
            repair=repair,
            progression_id=progression_id,
            repair_details_sha256=digest(details),
        )
        control.store.save()
        return str(job["id"])
