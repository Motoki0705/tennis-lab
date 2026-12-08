"""Run and recover the progression's read-only broad review."""

from __future__ import annotations

import fcntl
import hashlib
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from json import JSONDecodeError
from pathlib import Path
from subprocess import TimeoutExpired
from typing import Any, Literal

from dispatcher.runtime import Runtime, alive, capacity_refusal, gate
from lib.agent_events import runtime_errors_failed
from lib.d_capacity import CapacityError
from lib.ops_review.parent_review_policy import (
    LEGACY_BLOCKER_SCHEMA_DIGEST,
    marker,
    parse_archived_output,
    parse_output,
    saved_result,
)
from lib.ops_review.progression import (
    GITHUB_RETRY_DELAYS,
    RetryReviewPublication,
    is_transient_read,
    read,
    review_attempt,
    review_launch_directory,
    review_targets,
    save,
)
from lib.ops_review.review_policy import neutralize_markers
from lib.ops_review.review_workspace import (
    build_prompt,
    require_clean_workspace,
    workspace,
    workspace_path,
)
from lib.review_settings import policy_agent, runtime_view
from parent.execution import requirement_body
from parent.github import GitHub, GitHubWriteError
from parent.policy import closing_issues, digest, object_value
from parent.session import ParentSession
from parent.snapshot import snapshot
from parent.state import Store
from runtime.context import HOME_ENV, child_command, current, ops_root, runner_command

OPS = ops_root()
HERE = OPS / "review"
MAX_REVIEW_ATTEMPTS = 3
RETRYABLE_END_REASONS = {"runtime_error", "startup_failed", "usage_limit"}
# Both former broad-review schemas occur in persisted runner evidence. Only a
# completed and matching launch pinned to one of those schemas can recover its
# archived final through the adapter.
ARCHIVED_SCHEMA_DIGESTS = {
    "5301f5b05194ef1c1831b49309976138f5cbc97a4b5f76c28097cf5378e33e09",
    "5a03415a1f26aa88e20b0f7bb31f39fe88939dddad956f0df1fb96e08e4a4a45",
}
RUNTIME_INITIALIZATION_FILES = {
    "session.lock",
    "review-selection.json",
    "review-selection.tmp",
    "prompt.md",
    "output-schema.json",
    "mcp-config.json",
    "result.tmp",
}


def save_execution(
    path: Path,
    status: Literal["running", "completed", "capacity_deferred"],
    attempt: int,
    *,
    guarded: bool,
) -> None:
    save(
        path,
        {
            "status": status,
            "agent_invocations": int(status != "capacity_deferred"),
            "attempt": attempt,
            "guarded_launch": guarded,
        },
    )


def saved_request(
    review_dir: Path,
    request: dict[str, Any],
    *,
    withdrawn: frozenset[int] = frozenset(),
) -> dict[str, Any]:
    saved = read(review_dir / "request.json")
    saved_prs = [p["number"] for p in saved["prs"]]
    expected = [
        p["number"]
        for p in request["prs"]
        if p["number"] in saved_prs or p["number"] not in withdrawn
    ]
    if (
        any(
            saved.get(key) != request[key]
            for key in ("review_run_id", "repo", "parent_issue", "instruction")
        )
        or saved_prs != expected
        or {
            **saved["authorization"],
            "generation": request["authorization"]["generation"],
        }
        != request["authorization"]
    ):
        raise ValueError("saved review intent does not match progression")
    return saved


def recover_request(review_dir: Path, state: dict[str, Any]) -> dict[str, Any]:
    prs = review_targets(state, include_withdrawn=True)
    withdrawn = frozenset(
        p["number"]
        for p in prs
        if state["targets"][str(p["number"])]["stage"] == "withdrawn"
    )
    return saved_request(
        review_dir, {**state["request"], "prs": prs}, withdrawn=withdrawn
    )


def require_matching_runtime(
    review_dir: Path, materials: dict[str, Any], record: dict[str, Any]
) -> None:
    runtime = review_dir / "agent-runtime"
    contract = object_value(record.get("contract"))
    settings = object_value(contract.get("settings"))
    if (
        record.get("final_path") != str(runtime / "final.md")
        or record.get("run_dir") != str(runtime)
        or record.get("prompt_sha256")
        != hashlib.sha256((review_dir / "prompt.md").read_bytes()).hexdigest()
        or contract.get("mode") != "read-only"
        or contract.get("review_selection") != materials["review_selection"]
        or settings.get("agent")
        != policy_agent(materials["review_selection"]["policy"])
        or settings.get("profile") != "review"
    ):
        raise ValueError("saved review runtime does not match its request")


def review_runner(state: dict[str, Any]) -> Runtime:
    # Use the controller's copy even if an existing request named the
    # repository's standard runner explicitly. Custom runners are opt-in.
    pinned = OPS / "lib/agent_exec.sh"
    configured = state.get("options", {}).get("agent_exec")
    if configured is not None:
        runner = Path(configured)
        deployed = Path(state["checkout"]) / ".agents/ops/lib/agent_exec.sh"
        if runner.resolve() != deployed.resolve():
            return Runtime(runner)
    return Runtime(pinned)


def ended_runtime(runner: Runtime, runtime: Path) -> dict[str, Any]:
    evidence = runner.inspect(runtime)
    if not runner.ended(evidence):
        raise ValueError(
            "recovery_required: reviewer termination or cleanup is unconfirmed"
        )
    return object_value(evidence["record"])


def require_prior_failures(
    state: dict[str, Any], directory: Path, review_dir: Path
) -> None:
    first = state.get("review_basis_round", 1)
    archived = {f"review-{n}" for n in range(1, first)}
    previous = {
        p.name
        for p in directory.glob("review-*")
        if p != review_dir
        and p.name not in archived
        and ((p / "execution.json").exists() or (p / "result.json").exists())
    }
    history = [e for e in state.get("review_history", []) if e["round"] >= first]
    failed = {f"review-{entry['round']}" for entry in history if "failure" in entry}
    expected = {f"review-{n}" for n in range(first, state["review"]["round"])}
    if (
        previous != failed
        or failed != expected
        or any("result" in entry for entry in history)
        or any((directory / name / "result.json").exists() for name in previous)
    ):
        raise ValueError("a previous review round already ran; recover its result")


def target_pr(
    gh: GitHub, target: dict[str, Any], retry_heads: dict[str, str] | None
) -> dict[str, Any]:
    number = target["number"]
    pr = object_value(gh.get(f"repos/{gh.repo}/pulls/{number}"))
    if retry_heads is not None and (
        pr.get("number") != number
        or pr.get("state") != "open"
        or pr.get("merged")
        or pr["head"]["sha"] != retry_heads[str(number)]
        or pr["head"]["ref"] != target["branch"]
        or pr["base"]["ref"] != target["base_ref"]
        or any(
            pr[side]["repo"]["full_name"].casefold() != gh.repo.casefold()
            for side in ("head", "base")
        )
        or closing_issues(pr.get("body") or "", gh.repo) != set(target["issues"])
    ):
        raise ValueError(
            f"PR #{number}: retry requires the previous review target and HEAD"
        )
    return pr


def comparison_snapshot(
    pr: dict[str, Any], target: dict[str, Any], *, rebound: bool
) -> tuple[dict[str, Any], bytes]:
    entry, diff = snapshot(pr)
    if rebound and entry["merge_base_sha"] != target["merge_base_sha"]:
        raise ValueError(
            f"PR #{entry['number']}: reviewed comparison changed; use merge-rebind"
        )
    if "verification" in target:
        entry["verification"] = (
            target["verification"]
            if entry["head_sha"] == target["head_sha"]
            else "登録時からHEADが変わったため、受領済みの検証結果は未確認。"
        )
    return entry, diff


def lock_released(path: Path) -> bool:
    with path.open("rb") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    return True


def require_launch_ended(launch: Path, guarded: bool) -> None:
    if guarded:
        # The controller and its Popen child share this flock across fork/exec.
        guard = launch / "launch.lock"
        if not guard.is_file() or guard.is_symlink():
            raise ValueError("recovery_required: reviewer launch lock is missing")
        if not lock_released(guard):
            raise ValueError("recovery_required: reviewer launcher is still active")


def initialization_only(review_dir: Path, materials: dict[str, Any]) -> bool:
    """Inspect the common runner's files after its inherited launch lock is free."""
    runtime = review_dir / "agent-runtime"
    output = review_dir / "agent_output.md"
    if output.exists() or output.is_symlink() or runtime.is_symlink():
        return False
    if not runtime.exists():
        return True
    # The runner saves its initial result before writing session.json and
    # invocation.json, and opens the CLI logs before spawning the agent.
    if not runtime.is_dir() or any(
        path.name not in RUNTIME_INITIALIZATION_FILES
        or path.is_symlink()
        or not path.is_file()
        for path in runtime.iterdir()
    ):
        return False
    session_lock = runtime / "session.lock"
    if session_lock.exists() and not lock_released(session_lock):
        return False
    temporary = runtime / "result.tmp"
    if not temporary.exists():
        return True
    try:
        record = read(temporary)
        require_matching_runtime(review_dir, materials, record)
        runner = object_value(record["runner"])
        return (
            type(record.get("schema_version")) is int
            and record["schema_version"] == 1
            and record.get("result") == "running"
            and record.get("agent_spawned") is False
            and record["process"] is None
            and record.get("cleanup_complete") is False
            and type(runner.get("pid")) is int
            and runner["pid"] > 0
            and set(runner) == {"pid", "start_ticks", "boot_id"}
            and all(
                isinstance(runner[k], str) and runner[k]
                for k in ("start_ticks", "boot_id")
            )
            and not alive(runner)
        )
    except (KeyError, OSError, ValueError, TypeError):
        return False


def retry_failure(
    runner: Runtime, launch: Path, materials: dict[str, Any], *, guarded: bool
) -> dict[str, Any]:
    runtime = launch / "agent-runtime"
    require_launch_ended(launch, guarded)
    if (runtime / "result.json").is_file():
        record = ended_runtime(runner, runtime)
        require_matching_runtime(launch, materials, record)
        if record["result"] == "completed":
            raise ValueError("review runtime completed; recover it with merge-continue")
        if record.get("turn_end_reason") not in RETRYABLE_END_REASONS:
            raise ValueError(
                "previous review did not end with a retryable runtime failure"
            )
        return {
            key: record.get(key)
            for key in ("turn_end_reason", "error", "agent_spawned")
        }
    if not guarded or not initialization_only(launch, materials):
        raise ValueError(
            "recovery_required: reviewer termination or runtime state is unconfirmed"
        )
    if runtime.is_dir():
        return {
            "turn_end_reason": "interrupted_during_runtime_initialization",
            "error": "reviewer launcher ended before saving its first runtime result",
            "agent_spawned": False,
        }
    return {
        "turn_end_reason": "interrupted_before_runtime",
        "error": "reviewer launcher ended before creating its runtime",
        "agent_spawned": False,
    }


def reserve_retry(
    state: dict[str, Any], directory: Path, gh: GitHub, failed_round: int
) -> None:
    review = state["review"]
    first = state.get("review_basis_round", 1)
    if failed_round != review["round"]:
        raise ValueError("--retry-review must identify the current failed round")
    if (
        review["stage"] not in {"running", "parent_wait"}
        or "result" in review
        or any(
            (directory / f"review-{n}/result.json").exists()
            for n in range(first, failed_round + 1)
        )
    ):
        raise ValueError(
            "review retry requires an attempted round without a saved result"
        )
    if failed_round - first + 1 >= MAX_REVIEW_ATTEMPTS:
        raise ValueError(f"review attempt limit reached ({MAX_REVIEW_ATTEMPTS})")
    review_dir = directory / f"review-{failed_round}"
    execution_path = review_dir / "execution.json"
    if not execution_path.is_file():
        raise ValueError("review retry requires a saved launch intent for this round")
    require_prior_failures(state, directory, review_dir)
    request = {**state["request"], "prs": review_targets(state)}
    launch = review_launch_directory(review_dir, review_attempt(execution_path))
    materials = recover_request(launch, state)
    failure = retry_failure(
        review_runner(state),
        launch,
        materials,
        guarded=read(execution_path).get("guarded_launch") is True,
    )
    require_clean_workspace(Path(state["checkout"]), request["review_run_id"])
    heads = {str(p["number"]): p["head_sha"] for p in materials["prs"]}
    for target in request["prs"]:
        target_pr(gh, target, heads)
    state.setdefault("review_history", []).append({**review, "failure": failure})
    state["review"] = {
        "stage": "requested",
        "round": failed_round + 1,
        "retry_heads": heads,
        "selection": materials["review_selection"],
        **(
            {"rebind_heads": review["rebind_heads"]} if "rebind_heads" in review else {}
        ),
        **({"config_file": review["config_file"]} if "config_file" in review else {}),
    }


def completed_result(
    review_dir: Path, launch: Path, materials: dict[str, Any], record: dict[str, Any]
) -> dict[str, Any]:
    if (
        record.get("result") != "completed"
        or record.get("exit_code") != 0
        or record.get("cleanup_complete") is not True
        or runtime_errors_failed(record)
    ):
        raise ValueError("review runtime did not complete and clean up")
    require_matching_runtime(launch, materials, record)
    runtime = launch / "agent-runtime"
    final = (runtime / "final.md").read_text()
    numbers = [entry["number"] for entry in materials["prs"]]
    schema_digest = record["contract"].get("json_schema_sha256")
    archived_verdict = schema_digest in ARCHIVED_SCHEMA_DIGESTS
    if archived_verdict or schema_digest == LEGACY_BLOCKER_SCHEMA_DIGEST:
        archived_schema = (runtime / "output-schema.json").read_bytes()
        if hashlib.sha256(archived_schema).hexdigest() != schema_digest:
            raise ValueError("archived review schema differs from the completed launch")
    if archived_verdict:
        result = parse_archived_output(final, numbers)
    else:
        result = parse_output(final, numbers, schema_digest=schema_digest)
    result.update(
        reviewed_heads={
            str(entry["number"]): entry["head_sha"] for entry in materials["prs"]
        },
        runtime=runtime_view(record),
    )
    save(review_dir / "result.json", result)
    return result


def run_review(
    state: dict[str, Any],
    directory: Path,
    gh: GitHub,
    *,
    retry_launch: Callable[[Callable[[], None]], AbstractContextManager[None]],
) -> dict[str, Any]:
    from lib.opsproc import CommandError, run_process_group

    request = {**state["request"], "prs": review_targets(state)}
    review_dir = directory / f"review-{state['review']['round']}"
    review_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    result_path = review_dir / "result.json"
    if result_path.exists():
        stored = read(result_path)
        result = saved_result(stored)
        if "verdict" in stored:
            # Archived rounds used a different comment body.
            return result
        return publish_result(state, directory, gh, result_path, result)
    execution_path = review_dir / "execution.json"
    runner = review_runner(state)
    attempt = 0
    if execution_path.exists():
        attempt = review_attempt(execution_path)
        launch = review_launch_directory(review_dir, attempt)
        runtime = launch / "agent-runtime"
        if (
            not (launch / "request.json").is_file()
            or not (runtime / "result.json").is_file()
        ):
            raise ValueError(
                "recovery_required: missing review launch or runtime evidence"
            )
        guarded = read(execution_path).get("guarded_launch") is True
        require_launch_ended(launch, guarded)
        saved = recover_request(launch, state)
        record = ended_runtime(runner, runtime)
        if not capacity_refusal(record):
            result = completed_result(review_dir, launch, saved, record)
            save_execution(execution_path, "completed", attempt, guarded=guarded)
            return publish_result(state, directory, gh, result_path, result)
        require_matching_runtime(launch, saved, record)
        require_clean_workspace(Path(state["checkout"]), request["review_run_id"])
        save_execution(execution_path, "capacity_deferred", attempt, guarded=guarded)
        attempt += 1
    from lib.review_settings import choose, load_policy

    policy = load_policy(None)
    require_prior_failures(state, directory, review_dir)
    launch = review_launch_directory(review_dir, attempt)
    launch.mkdir(parents=True, exist_ok=True, mode=0o700)
    rebound = "rebind_heads" in state["review"]
    retry_heads = state["review"].get(
        "retry_heads", state["review"].get("rebind_heads")
    )
    materials = dict(request)
    materials["review_selection"] = state["review"].get(
        "selection", request["review_selection"]
    )
    upgrading = materials["review_selection"]["policy"] != policy
    if upgrading:
        if "retry_heads" in state["review"]:
            raise ValueError(
                "review selection policy changed since the previous attempt"
            )
        # Old requests awaiting their first launch adopt the current review pin.
        materials["review_selection"] = choose(policy)
    materials["prs"] = []
    diffs = {}
    prs: list[dict[str, Any]] = []
    issues: set[int] = {request["parent_issue"]}
    dependency_prs: set[int] = set()
    for target in request["prs"]:
        pr = target_pr(gh, target, retry_heads)
        entry, diff = comparison_snapshot(pr, target, rebound=rebound)
        materials["prs"].append(entry)
        diffs[pr["number"]] = diff
        prs.append(
            {
                "pr": pr,
                "comments": gh.rows(f"repos/{gh.repo}/issues/{pr['number']}/comments"),
            }
        )
        issues.update(target["issues"])
        issues.update(d["issue"] for d in target["dependencies"])
        dependency_prs.update(n for d in target["dependencies"] for n in d["prs"])
    for n in sorted(dependency_prs - {p["number"] for p in materials["prs"]}):
        prs.append(
            {
                "pr": object_value(gh.get(f"repos/{gh.repo}/pulls/{n}")),
                "comments": gh.comments(n),
            }
        )
    # Follow numbered ancestry and saved evidence bindings, never a repository index.
    pending = list(issues)
    while pending:
        parent = gh.get(
            f"repos/{gh.repo}/issues/{pending.pop()}/parent", missing_parent=True
        )
        if parent is not None:
            n = gh.identity(parent)
            if n not in issues:
                issues.add(n)
                pending.append(n)
    login = gh.authenticated_login()
    bindings: dict[str, int | None] = {}
    evidence_numbers: set[int] = set()
    for n in sorted(issues):
        binding = gh.evidence_issues().find_bound(
            n, login, required=n == request["parent_issue"]
        )
        bindings[str(n)] = binding.number if binding else None
        if binding:
            evidence_numbers.add(binding.number)
    issues.update(evidence_numbers)
    context = {
        "instruction": request["instruction"],
        "issues": [
            {
                "issue": object_value(gh.get(f"repos/{gh.repo}/issues/{n}")),
                "comments": gh.rows(f"repos/{gh.repo}/issues/{n}/comments"),
            }
            for n in sorted(issues)
        ],
        "prs": prs,
        "evidence_bindings": bindings,
    }
    root = Path(state["checkout"])
    template = (HERE / "prompt_template.md").read_text(encoding="utf-8")
    prompt = launch / "prompt.md"
    prompt.write_text(
        build_prompt(materials, context, diffs, template), encoding="utf-8"
    )
    save(launch / "request.json", materials)
    save(launch / "context.json", context)
    save(launch / "review-selection.json", materials["review_selection"])
    config = dict(state.get("options", {}))
    if state["review"].get("config_file"):
        config["review_config_file"] = state["review"]["config_file"]
    if (
        upgrading
        or materials["review_selection"]["policy"]
        != request["review_selection"]["policy"]
    ):
        config.pop("review_config_file", None)
    retrieval = {
        "repo": str(root),
        "repository": request["repo"],
        "run_id": request["review_run_id"],
        "commits": sorted(
            {
                p[k]
                for p in materials["prs"]
                for k in ("head_sha", "base_sha", "merge_base_sha")
            }
        ),
        "github_scope": {
            "issues": sorted(issues),
            "prs": sorted(p["pr"]["number"] for p in prs),
            "ci_heads": sorted({p["pr"]["head"]["sha"] for p in prs}),
        },
        "journal_dir": str(launch / "retrieval"),
        "cpu_tests": config.get("cpu_tests", {}),
        "isolation_proof": config.get("isolation_proof"),
    }
    save(launch / "retrieval-config.json", retrieval)
    from decision_logs.review_capture import reviewed, start_review

    runtime = launch / "agent-runtime"
    operation, runtime_env = start_review(directory.parents[1], state, runtime)
    mcp = launch / "mcp-config.json"
    mcp_command = child_command(
        "review-mcp", "--config", str(launch / "retrieval-config.json")
    ).argv
    save(
        mcp,
        {
            "review": {
                "command": mcp_command[0],
                "args": mcp_command[1:],
                "env": {
                    HOME_ENV: str(current().runtime_home),
                    **(
                        {"DECISION_LOG_RETRIEVAL": str(operation.path)}
                        if operation
                        else {}
                    ),
                },
                "tool_timeout_sec": 960,
            }
        },
    )
    scratch = workspace_path(root, request["review_run_id"])

    def verify_heads() -> None:
        for target in request["prs"]:
            pr = target_pr(gh, target, retry_heads)
            if rebound:
                comparison_snapshot(pr, target, rebound=True)
        if rebound:
            expected = {
                n: sha
                for target in request["prs"]
                for n, sha in target["requirements_sha256"].items()
            }
            bodies = {
                str(r["issue"]["number"]): r["issue"].get("body") or ""
                for r in context["issues"]
            }
            if any(
                digest(requirement_body(bodies[n])) != sha
                or digest(requirement_body(gh.issue(int(n)).get("body") or "")) != sha
                for n, sha in expected.items()
            ):
                raise ValueError(
                    "work requirements changed after rebind; use merge-rebind"
                )

    @contextmanager
    def launch_retry() -> Iterator[None]:
        with retry_launch(verify_heads):
            save_execution(execution_path, "running", attempt, guarded=True)
            yield

    with ExitStack() as lifetime:
        lock_fd = lifetime.enter_context(gate(launch / "launch.lock"))
        if lock_fd is None:
            raise ValueError("reviewer launcher is already active")
        # The runner inherits the lock even if the controller dies. A retry
        # commits its intent at launch, after the worktrees and final checks.
        if retry_heads is None:
            save_execution(execution_path, "running", attempt, guarded=True)
        cwd = lifetime.enter_context(workspace(scratch, materials, context, diffs))
        command = runner_command(
            runner.runner,
            "--agent",
            policy_agent(materials["review_selection"]["policy"]),
            "--profile",
            "review",
            "--review-selection-file",
            str(launch / "review-selection.json"),
            *(
                ["--config-file", config["review_config_file"]]
                if config.get("review_config_file")
                else []
            ),
            "--cwd",
            str(cwd),
            "--prompt-file",
            str(prompt),
            "--out",
            str(launch / "agent_output.md"),
            "--mcp-config",
            str(mcp),
            "--json-schema",
            str(HERE / "result_schema.json"),
            "--mode",
            "read-only",
            "--log-dir",
            str(launch),
            "--run-dir",
            str(runtime),
        )
        try:
            run_process_group(
                command.argv,
                cwd=root,
                timeout=config.get("agent_timeout", 1800),
                **command.subprocess_options(env=runtime_env, pass_fds=(lock_fd,)),
                launch_context=launch_retry if retry_heads is not None else nullcontext,
            )
        except CommandError:
            if (runtime / "result.json").is_file():
                record = read(runtime / "result.json")
                if reason := capacity_refusal(record):
                    proof = runner.inspect(runtime)
                    if runner.ended(proof) and proof["record"] == record:
                        require_matching_runtime(launch, materials, record)
                        save_execution(
                            execution_path, "capacity_deferred", attempt, guarded=True
                        )
                        raise CapacityError(reason) from None
            raise
    result = completed_result(
        review_dir, launch, materials, read(runtime / "result.json")
    )
    reviewed(operation, result)
    save_execution(execution_path, "completed", attempt, guarded=True)
    return publish_result(state, directory, gh, result_path, result)


def retryable_publication(error: Exception) -> bool:
    if isinstance(error, GitHubWriteError):
        return error.status in {None, 403, 408, 429, 500, 502, 503, 504}
    return is_transient_read(error) or isinstance(
        error, (OSError, JSONDecodeError, TimeoutExpired)
    )


def publish_result(
    state: dict[str, Any],
    directory: Path,
    gh: GitHub,
    result_path: Path,
    result: dict[str, Any],
) -> dict[str, Any]:
    # The canonical result is durable before any comment is sent. A restarted
    # controller can reconcile its display without launching an agent.
    request = state["request"]
    prs = [p["number"] for p in review_targets(state)]
    reviewed = result.get("reviewed_heads", {}).keys()
    bound = {str(p["number"]) for p in review_targets(state, include_withdrawn=True)}
    if not {str(pr) for pr in prs} <= reviewed <= bound:
        raise ValueError("saved review does not match its publication targets")
    prior_errors = result.pop("publication_errors", None)
    root = Path(state["checkout"])
    public = {
        "schema_version": 2,
        "kind": "broad_review",
        "parent_issue": request["parent_issue"],
        "review_run_id": request["review_run_id"],
        **result,
    }
    body = marker(public) + "\n\n" + neutralize_markers(result["summary"])
    for field, heading in (("blockers", "Blocker"), ("minors", "Minor")):
        if not result[field]:
            continue
        body += f"\n\n### {heading}\n"
        for finding in result[field]:
            detail = finding["detail"]
            if "trigger" in finding:
                detail = (
                    f"**発生条件** {finding['trigger']} "
                    f"**失敗の現れ方** {finding['failure']} **根拠** {detail}"
                )
            body += "\n- " + neutralize_markers(finding["title"] + "。 " + detail)
            if related := finding.get("related_prs"):
                targets = ", ".join(f"#{n}" for n in finding["prs"])
                references = ", ".join(f"#{n}" for n in related)
                body += f"\n  対象 PR {targets}。参照 PR {references}。"
    if result["unchecked"]:
        body += "\n\n### 未確認\n"
        for item in result["unchecked"]:
            body += "\n- " + neutralize_markers(item)
    try:
        if len(body) > 60000 or str(root) in body or str(directory) in body:
            raise ValueError(
                "review display exceeds its limit or contains private paths"
            )
        registry = Store(directory.parents[1])
        with registry.consistent_snapshot():
            ParentSession(gh, registry, request["parent_issue"], state["owner"]).public(
                body
            )
    except (ValueError, OSError) as exc:
        result["publication_errors"] = [{"error": str(exc)}]
        save(result_path, result)
        return result
    errors = []
    retries = state["review"].get("publication_retries", 0)
    for pr in prs:
        try:
            with gh.fresh_reads():
                login = gh.authenticated_login()
                published = any(
                    comment.get("body") == body
                    and (comment.get("user") or {}).get("login") == login
                    for comment in gh.comments(pr)
                )
            if not published:
                gh.write(
                    "POST", f"repos/{gh.repo}/issues/{pr}/comments", {"body": body}
                )
        except (ValueError, OSError, TimeoutExpired) as exc:
            if retries < len(GITHUB_RETRY_DELAYS) and retryable_publication(exc):
                raise RetryReviewPublication(str(exc)) from exc
            errors.append({"pr": pr, "error": str(exc)})
    if errors:
        result["publication_errors"] = errors
    if errors or prior_errors is not None:
        save(result_path, result)
    if errors and result["minors"] and not result["blockers"]:
        failed_prs = ", ".join(f"#{error['pr']}" for error in errors)
        raise ValueError(f"review comments could not be published on {failed_prs}")
    return result
