"""Validate and save an explicit replacement of a paused progression's inputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from lib.ops_review import blocker_resolution, knowledge_evidence, knowledge_records
from lib.ops_review.knowledge_progression import related_targets
from lib.ops_review.merge_gate_impl import (
    bind_owner,
    controller_lock,
    dependency_numbers,
    formal_dependencies,
    requirement_digests,
)
from lib.ops_review.parent_review_impl import (
    ended_runtime,
    require_launch_ended,
    require_matching_runtime,
    retry_failure,
    review_runner,
    saved_request,
)
from lib.ops_review.parent_review_policy import saved_result
from lib.ops_review.progression import (
    KNOWLEDGE_MERGE,
    read,
    read_controller_state,
    review_attempt,
    review_launch_directory,
    review_targets,
    save,
)
from lib.ops_review.progression_backend import LiveBackend
from lib.ops_review.progression_workers import bind_creator
from lib.ops_review.review_locks import targets
from lib.ops_review.review_workspace import require_clean_workspace
from parent.execution import authorization, requirement_body, sha256
from parent.github import GitHub
from parent.policy import closing_references, digest, nonempty, number, object_value
from parent.review_handoff import require_followup_ended, runner_ended
from parent.session import ParentSession
from parent.snapshot import snapshot
from parent.state import Store
from parent.work_targets import require_separate_self_prs

OBSERVE_MERGE_STAGES = {"merge_pending", "post_merge_wait"}
PIN_FIELDS = ("number", "head_sha", "base_ref", "base_sha", "issues")


def expected_prs(spec: dict[str, Any]) -> dict[int, dict[str, Any]]:
    required = {"schema_version", "execution_basis_sha256", "prs", "reason"}
    if (
        not required <= spec.keys()
        or spec.keys() - required - {"review_instruction", "knowledge_evidence"}
        or type(spec["schema_version"]) is not int
        or spec["schema_version"] != 1
        or not isinstance(spec["prs"], list)
    ):
        raise ValueError("expected a version 1 progression rebind spec")
    sha256(spec["execution_basis_sha256"])
    nonempty(spec["reason"], "rebind reason")
    if "review_instruction" in spec:
        nonempty(spec["review_instruction"], "review instruction")
    result: dict[int, dict[str, Any]] = {}
    for raw in spec["prs"]:
        entry = object_value(raw)
        if (
            not set(PIN_FIELDS) <= entry.keys()
            or entry.keys() - set(PIN_FIELDS) - {"worker_child"}
            or not isinstance(entry["issues"], list)
        ):
            raise ValueError(
                "each rebind PR requires number, HEAD, base ref/SHA and issues"
            )
        n = number(entry["number"])
        knowledge_records.commit_sha(entry["head_sha"], f"PR #{n} HEAD")
        knowledge_records.commit_sha(entry["base_sha"], f"PR #{n} base SHA")
        nonempty(entry["base_ref"], f"PR #{n} base ref")
        issues = sorted(number(issue) for issue in entry["issues"])
        if n in result or len(issues) != len(set(issues)):
            raise ValueError("rebind PRs and closing Issues must be unique")
        if "worker_child" in entry:
            number(entry["worker_child"])
        result[n] = {**entry, "issues": issues}
    return result


def review_materials(
    path: Path, state: dict[str, Any]
) -> tuple[dict[int, dict[str, Any]], dict[str, str]]:
    """Prove the old launch ended and read the comparison it actually reviewed."""
    root = Path(state["checkout"])
    require_clean_workspace(root, state["id"])
    review = state["review"]
    directory = path.parent / f"review-{review['round']}"
    execution = directory / "execution.json"
    if not execution.exists():
        if (directory / "result.json").exists():
            raise ValueError("review result has no matching launch record")
        return {}, {}
    launch = review_launch_directory(directory, review_attempt(execution))
    request = {**state["request"], "prs": review_targets(state)}
    materials = saved_request(launch, request)
    guarded = read(execution).get("guarded_launch") is True
    runner = review_runner(state)
    if (launch / "agent-runtime/result.json").is_file():
        require_launch_ended(launch, guarded)
        record = ended_runtime(runner, launch / "agent-runtime")
        require_matching_runtime(launch, materials, record)
    else:
        retry_failure(runner, launch, materials, guarded=guarded)
    context = read(launch / "context.json")
    result_path = directory / "result.json"
    if "result" in review and (
        not result_path.is_file()
        or saved_result(read(result_path)) != review["result"]
    ):
        raise ValueError("saved review result differs from the launch result")
    requirements = {
        str(row["issue"]["number"]): digest(
            requirement_body(row["issue"].get("body") or "")
        )
        for row in context["issues"]
    }
    return {entry["number"]: entry for entry in materials["prs"]}, requirements


def checked_target(
    session: ParentSession,
    root: Path,
    old: dict[str, Any],
    expected: dict[str, Any] | None,
    *,
    merged: bool,
) -> dict[str, Any]:
    n = old["number"]
    pr = object_value(session.gh.get(f"repos/{session.gh.repo}/pulls/{n}"))
    observed = {
        "number": n,
        "head_sha": pr["head"]["sha"],
        "base_ref": pr["base"]["ref"],
        "base_sha": pr["base"]["sha"],
    }
    LiveBackend.rebind_pr(session.gh.repo, pr, old, expected or observed)
    if merged:
        declared = closing_references(pr.get("body") or "", session.gh.repo)
        if (
            pr.get("merged") is not True
            or pr.get("state") != "closed"
            or pr["head"]["sha"] != old.get("merge_head")
            or pr["base"]["ref"] != old["base_ref"]
            or (expected is not None and expected["issues"] != old["issues"])
            or declared
            != {(session.gh.repo.casefold(), issue) for issue in old["issues"]}
            or not pr.get("merge_commit_sha")
            or old.get("merge_commit", pr["merge_commit_sha"]) != pr["merge_commit_sha"]
        ):
            raise ValueError(f"PR #{n}: saved merge intent/result cannot be reconciled")
        if expected is not None and "worker_child" in expected:
            raise ValueError(
                f"PR #{n}: a submitted merge cannot change creating worker"
            )
        return pr
    if pr.get("state") != "open" or pr.get("merged") or pr.get("draft") is not False:
        raise ValueError(
            f"PR #{n}: rebind requires an open ready PR or a recorded merge"
        )
    with session.gh.io_scope():
        entry, _ = snapshot(pr)
        actual = knowledge_records.closing_targets(
            session.gh.detached(),
            root,
            pr,
            head=entry["head_sha"],
            base=entry["base_sha"],
        )
    if expected is not None and actual != set(expected["issues"]):
        raise ValueError(f"PR #{n}: current closing Issues differ from rebind spec")
    return {**entry, "issues": sorted(actual), "pr": pr}


def template(path: Path, session: ParentSession) -> dict[str, Any]:
    with controller_lock(path, read_only=True):
        state = read_controller_state(path)
        if state["id"] != path.parent.name or state["status"] != "parent_wait":
            raise ValueError("merge-rebind requires a stopped progression in parent_wait")
        current = bind_owner(session, state, rebind=True)
        spec: dict[str, Any] = {
            "schema_version": 1,
            "execution_basis_sha256": current["execution_basis_sha256"],
            "reason": "",
            "prs": [],
        }
        fill = {"reason": "現行の合意のもとで、このPRと閉鎖対象を再結合する理由。"}
        if state["review"]["stage"] != "not_required":
            spec["review_instruction"] = state["request"]["instruction"]
            fill["review_instruction"] = "現行の受入条件でレビューする指示に更新する。"
        knowledge = []
        for old in state["targets"].values():
            if old["stage"] in blocker_resolution.TERMINAL_STAGES:
                continue
            stage = old.get("resume_stage", old["stage"])
            if stage == "repair_pending":
                raise ValueError(
                    f"PR #{old['number']}: reconcile the existing repair before rebinding"
                )
            merged = stage in OBSERVE_MERGE_STAGES
            observed = checked_target(
                session, Path(state["checkout"]), old, None, merged=merged
            )
            pin = (
                {
                    "number": old["number"],
                    "head_sha": observed["head"]["sha"],
                    "base_ref": observed["base"]["ref"],
                    "base_sha": observed["base"]["sha"],
                    "issues": old["issues"],
                }
                if merged
                else {key: observed[key] for key in PIN_FIELDS}
            )
            spec["prs"].append(pin)
            if state["request"].get("kind") == KNOWLEDGE_MERGE and not merged:
                knowledge.append(
                    {
                        "pr_number": pin["number"],
                        "head_sha": pin["head_sha"],
                        "acceptance": "",
                        "summary": "",
                        "execution": "",
                    }
                )
        if knowledge:
            spec["knowledge_evidence"] = {"schema_version": 1, "prs": knowledge}
            fill["knowledge_evidence"] = (
                "対象HEADの受入を verified とし、検証結果を summary に記入する。"
                "execution は verified または not_required。"
            )
        return {"review_run_id": state["id"], "input": spec, "fill": fill}


def prepare_entries(
    session: ParentSession,
    state: dict[str, Any],
    pins: dict[int, dict[str, Any]],
    spec: dict[str, Any],
) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    root = Path(state["checkout"])
    parent, work = session.work_items()
    kind = state["request"].get("kind")
    knowledge = kind == KNOWLEDGE_MERGE
    if ("knowledge_evidence" in spec and not knowledge) or (
        "review_instruction" in spec and state["review"]["stage"] == "not_required"
    ):
        raise ValueError("rebind evidence must match the progression kind")
    active = {
        t["number"]: t
        for t in state["targets"].values()
        if t["stage"] not in blocker_resolution.TERMINAL_STAGES
    }
    if set(active) != set(pins) or not active:
        raise ValueError("rebind spec must identify each unfinished PR exactly once")
    pre_merge = set()
    for n, old in active.items():
        stage = old.get("resume_stage", old["stage"])
        if stage == "repair_pending":
            raise ValueError(f"PR #{n}: reconcile the existing repair before rebinding")
        if stage not in OBSERVE_MERGE_STAGES:
            pre_merge.add(n)
    proofs = {}
    if knowledge and pre_merge:
        proofs = knowledge_evidence.read_evidence(
            json.dumps(spec.get("knowledge_evidence")), sorted(pre_merge)
        )
    entries = {}
    observations = {}
    for n, old in active.items():
        observed = checked_target(
            session, root, old, pins[n], merged=n not in pre_merge
        )
        if n not in pre_merge:
            observations[n] = observed
            if not set(old.get("related_issues", old["issues"])) <= work.keys():
                raise ValueError(
                    f"PR #{n}: recorded merge is outside the current work targets"
                )
            continue
        pr = observations[n] = observed.pop("pr")
        require_separate_self_prs(parent, [pr], session.gh.repo)
        closing = set(observed["issues"])
        if closing - work.keys() or (not closing and not knowledge):
            raise ValueError(f"PR #{n}: closing Issues must be current work targets")
        for child in sorted(closing):
            require_followup_ended(session.row, child)
        if knowledge:
            if observed["base_ref"] != "main":
                raise ValueError(f"PR #{n}: knowledge merge requires base main")
            scope, comparison = knowledge_records.assess(root, session.gh.repo, pr)
            if comparison is None:
                raise ValueError(f"PR #{n}: {scope.reason}")
            related, implementation = related_targets(
                session.gh, pr, closing, set(work)
            )
            verified = knowledge_evidence.bind(root, pr, comparison, proofs[n])
            dependencies = [
                {"issue": d}
                for d in dependency_numbers(session, [work[i] for i in closing])
            ]
            observed.update(
                related_issues=sorted(related),
                implementation_pr=implementation,
                verified_evidence=verified,
                evidence_head=comparison.head,
            )
        else:
            related = closing
            dependencies = formal_dependencies(
                session, [work[i] for i in sorted(closing)]
            )
        worker = old.get("worker")
        child = pins[n].get("worker_child")
        if child is not None:
            if knowledge or kind == "post_merge_confirmation":
                raise ValueError(
                    f"PR #{n}: only a formal review can bind a creating worker"
                )
            if worker and worker["child"] in closing and worker["child"] != child:
                raise ValueError(f"PR #{n}: another creating worker is already bound")
            updated = bind_creator(session, observed, child, run_id=state["id"])
            if (
                worker
                and worker["child"] == child
                and (worker["source"]["session_id"], worker["source"]["contract"])
                != (updated["source"]["session_id"], updated["source"]["contract"])
            ):
                raise ValueError(
                    f"PR #{n}: creating worker session/model/contract changed"
                )
            worker = updated
        elif worker and worker["child"] not in closing:
            worker = None
        entries[n] = {
            **observed,
            "worker": worker,
            "dependencies": dependencies,
            "requirements_sha256": requirement_digests(
                parent, [work[i] for i in sorted(related)]
            ),
        }
    return entries, observations


def needs_review(
    path: Path,
    state: dict[str, Any],
    entries: dict[int, dict[str, Any]],
    current: dict[str, Any],
    instruction: str,
) -> bool:
    materials, requirements = review_materials(path, state)
    review = state["review"].get("result", {})
    request = state["request"]
    if (
        not review
        or instruction != request["instruction"]
        or {**request["authorization"], "generation": current["generation"]} != current
    ):
        return True
    for n, fresh in entries.items():
        prior = state["targets"][str(n)]
        observed = materials.get(n, {})
        trusted_heads = {
            review.get("reviewed_heads", {}).get(str(n)),
            prior.get("blocker_resolution", {}).get("head"),
        }
        if (
            fresh["head_sha"] not in trusted_heads
            or observed.get("merge_base_sha") != fresh["merge_base_sha"]
            or prior["issues"] != fresh["issues"]
            or prior["dependencies"] != fresh["dependencies"]
            or any(
                requirements.get(n) != sha
                for n, sha in fresh["requirements_sha256"].items()
            )
        ):
            return True
    return False


def apply(path: Path, store: Store, identity: str, spec: dict[str, Any]) -> None:
    pins = expected_prs(spec)
    with controller_lock(path):
        state = read_controller_state(path)
        if state["id"] != path.parent.name:
            raise ValueError("progression identity differs from its saved path")
        if state["status"] != "parent_wait":
            raise ValueError(
                "merge-rebind requires a stopped progression in parent_wait"
            )
        repo, parent = state["request"]["repo"], state["request"]["parent_issue"]
        with (
            targets(store.directory, state, reserve=False),
            store.operation(f"{repo.casefold()}#{parent}"),
            store.locked(),
        ):
            gh = GitHub(repo, store=store)
            gh.targeted_history = True
            session = ParentSession(gh, store, parent, identity)
            session.public(spec)
            request = state["request"]
            old_auth = request["authorization"].copy()
            prior_review_state = {**state, "request": {**request}}
            current = bind_owner(session, state, rebind=True)
            if current["execution_basis_sha256"] != spec["execution_basis_sha256"]:
                raise ValueError("current execution basis differs from rebind spec")
            entries, observations = prepare_entries(session, state, pins, spec)
            formal = state["review"]["stage"] != "not_required"
            instruction = spec.get("review_instruction", request.get("instruction"))
            rerun = (
                formal
                and bool(entries)
                and needs_review(
                    path, prior_review_state, entries, current, instruction
                )
            )
            if rerun and "review_instruction" not in spec:
                raise ValueError(
                    "rebind changes review inputs; provide review_instruction"
                )
            for n, pr in observations.items():
                target = {**state["targets"][str(n)], **entries.get(n, {})}
                if n in entries:
                    target["rebound_head"] = target["head_sha"]
                with gh.io_scope():
                    backend = LiveBackend(state, Store(store.directory))
                    reason = backend.human(state, target)
                if reason:
                    raise ValueError(f"PR #{n}: {reason}")
                with gh.fresh_reads():
                    if gh.get(f"repos/{repo}/pulls/{n}") != pr:
                        raise ValueError(f"PR #{n}: PR changed during rebind")
            with gh.fresh_reads():
                if authorization(session) != current:
                    raise ValueError("execution authority changed during rebind")
            bind_workers(session, state, entries, pins)
            update_state(state, spec, old_auth, entries, rerun)
            save(path, state)


def verify_continuation(
    backend: LiveBackend, state: dict[str, Any], prs: list[int] | None
) -> None:
    """Keep rebound inputs pinned through continuation."""
    for target in state["targets"].values():
        n = target["number"]
        stage = target.get("resume_stage", target["stage"])
        if (
            not target.get("rebound_head")
            or (prs is not None and n not in prs)
            or stage not in {"gate_wait", "dependency_wait", "blocker_wait"}
        ):
            continue
        pr = backend.pr(n)
        head = target.get("blocker_resolution", {}).get("head", target["rebound_head"])
        target.update(backend.rebound_snapshot(target, pr, head=head))
        if reason := backend.human(state, target):
            raise ValueError(f"PR #{n}: {reason}")


def bind_workers(
    session: ParentSession,
    state: dict[str, Any],
    entries: dict[int, dict[str, Any]],
    pins: dict[int, dict[str, Any]],
) -> None:
    from dispatcher.repairs import register_progression

    for n, pin in pins.items():
        if "worker_child" not in pin:
            continue
        worker = entries[n]["worker"]
        runner_ended(session, worker["child"])
        if worker["kind"] == "dispatcher":
            if not state["options"].get("dispatcher_state_dir"):
                raise ValueError(
                    "dispatcher progression requires --dispatcher-state-dir"
                )
            register_progression(
                session,
                worker["progression_id"],
                child=worker["child"],
                pr=n,
                review_run_id=state["id"],
            )


def update_state(
    state: dict[str, Any],
    spec: dict[str, Any],
    old_auth: dict[str, Any],
    entries: dict[int, dict[str, Any]],
    rerun: bool,
) -> None:
    request = state["request"]
    prior = [{key: p[key] for key in PIN_FIELDS if key in p} for p in request["prs"]]
    for entry in request["prs"]:
        n = entry["number"]
        if n not in entries:
            continue
        target = state["targets"][str(n)]
        if entry["head_sha"] != entries[n]["head_sha"]:
            entry.pop("verification", None)
            target.pop("verification", None)
        entry.update(entries[n])
        target.update(
            entries[n],
            stage="parent_wait",
            resume_stage=(
                "blocker_wait"
                if not rerun
                and target.get("blocker_resolution")
                and blocker_resolution.pending(state["review"], target)
                else "gate_wait"
            ),
            next_poll=0,
            observed_head=None,
            rebound_head=entry["head_sha"],
            reason="progression rebound; use merge-continue",
        )
        for key in (
            "knowledge_verification",
            "error",
            "transient_error",
            "rate_limit",
            "mergeability_retries",
        ):
            target.pop(key, None)
    if "knowledge_evidence" in spec:
        request["evidence"] = json.dumps(spec["knowledge_evidence"], ensure_ascii=False)
    if rerun:
        previous = state["review"]
        if previous["stage"] != "requested":
            if table := blocker_resolution.table(state):
                previous["blocker_responses"] = table
            state.setdefault("review_history", []).append(previous)
            state["review_basis_round"] = previous["round"] + 1
        else:
            state["review_basis_round"] = previous["round"]
        state["review"] = {
            "stage": "requested",
            "round": state["review_basis_round"],
            "rebind_heads": {str(n): entry["head_sha"] for n, entry in entries.items()},
        }
        for target in state["targets"].values():
            target.pop("blocker_resolution", None)
        request["instruction"] = spec["review_instruction"]
    state.setdefault("rebindings", []).append(
        {
            "reason": spec["reason"],
            "previous_authorization": old_auth,
            "authorization": request["authorization"],
            "previous_prs": prior,
            "prs": spec["prs"],
            "review_restarted": rerun,
            "review_round": state["review"]["round"],
        }
    )
