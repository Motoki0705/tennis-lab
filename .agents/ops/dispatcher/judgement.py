"""One explicitly requested judgment. Scheduling, reservation and launch live elsewhere."""

from __future__ import annotations

if __spec__ is None:  # Run by file path, not by tl (-m): refuse before any import.
    import sys

    sys.stderr.write(
        '{"error": "runtime_launch_refused", "code": "runtime_launcher_required", '
        '"detail": "started by file path; start with tl <entry>"}\n'
    )
    raise SystemExit(78)

import argparse
import json
import math
import os
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

if __name__ == "__main__":  # Refuse a launch outside tl before any ops import.
    from runtime.entry import require

    require()

from lib.state_files import StateFileError, create_state_directory  # noqa: E402
from parent.execution import (  # noqa: E402
    POLICY_VERSION,
    execution_input,
    record_autonomous,
    sha256,
)
from parent.github import GitHub  # noqa: E402
from parent.policy import digest, nonempty, number, object_value  # noqa: E402
from parent.record_writer import write_record  # noqa: E402
from parent.session import ParentSession  # noqa: E402
from parent.state import RegistryStateError, Store, state_directory  # noqa: E402
from runtime.context import repo_root  # noqa: E402

from .agent import StopRequest, judge, standard_runner  # noqa: E402
from .agent_input import write_agent_input  # noqa: E402
from .collect import (  # noqa: E402
    InputsChanged,
    SnapshotGitHub,
    assert_fresh,
    assert_material_fresh,
    collect,
    history_owner,
    is_container,
    material,
    source_references,
)
from .diagnostics import report_failure  # noqa: E402
from .records import DETAIL_KEYS, comment_body, owned_comment, read_json  # noqa: E402
from .schema import (  # noqa: E402
    REQUIREMENTS,
    execution_context,
    source_url,
    strings,
    validate,
)
from .state import client_for, repository_scope, require_client  # noqa: E402

RESULT_VERSION = 2
CANDIDATE_KEYS = {
    "schema_version",
    "repo",
    "parent",
    "route",
    "priority",
    "basis_sha256",
    "generation",
    "input_sha256",
    "target_sha256",
    "code_commit",
    "requirements",
    "dependencies",
    "rationale",
    "sources",
}


def inputs_for(
    snapshot: dict[str, Any], store: Store, n: int, sources: Sequence[str] = ()
) -> dict[str, Any]:
    with repository_scope(store):
        session = ParentSession(SnapshotGitHub(snapshot), store, n, None)
        inputs: dict[str, Any] = execution_input(
            session, context=execution_context(snapshot, n, sources)
        )
    return inputs


def publish_decision(
    session: ParentSession, decision: dict[str, Any], snapshot: dict[str, Any]
) -> str:
    detail = {k: decision[k] for k in DETAIL_KEYS}
    detail["sources"] = [source_url(snapshot, s) for s in decision["sources"]]
    existing = [
        c
        for c in session.gh.parent_comments(session.parent, session.login)
        if owned_comment(c, session.login, session.gh.repo, session.parent)
    ]
    payloads = [
        object_value(
            read_json(
                c["body"].splitlines()[0][len("<!-- issue-start-judgement:v1 ") : -4]
            )
        )
        for c in existing
    ]
    if payloads and payloads[-1]["detail"] == detail:
        return "unchanged"
    revision = 1 + max((p.get("revision", 0) for p in payloads), default=0)
    body = comment_body(session.gh.repo, session.parent, detail, revision=revision)
    write_record(session, body)
    return "updated" if existing else "created"


def assert_candidate_fresh(
    gh: GitHub,
    store: Store,
    root: Path,
    snapshot: dict[str, Any],
    candidate: dict[str, Any],
) -> None:
    """Assignment controller calls under the SAME lock as validate_candidate/reservation."""
    if set(candidate) != CANDIDATE_KEYS:
        raise ValueError("unknown or malformed candidate schema")
    n = number(candidate["parent"])
    number(candidate["priority"])
    number(candidate["generation"])
    sha256(candidate["basis_sha256"])
    sources = strings(candidate["sources"], "sources")
    if (
        type(candidate.get("schema_version")) is not int
        or candidate["schema_version"] != 1
        or type(snapshot.get("schema_version")) is not int
        or snapshot["schema_version"] != 1
        or n not in snapshot["subjects"]
        or candidate.get("repo") != snapshot["repo"]
        or candidate.get("input_sha256") != snapshot["input_sha256"]
        or snapshot["input_sha256"] != digest(material(snapshot))
        or candidate.get("target_sha256") != digest(material(snapshot, n, sources))
        or candidate.get("code_commit") != snapshot["code"]["commit"]
    ):
        raise ValueError("candidate does not match the fixed judgement input")
    raw = snapshot["issues"][str(n)]
    route_kind = (
        "parent"
        if raw["children"] or "issue:parent" in {x["name"] for x in raw["labels"]}
        else "standalone"
    )
    if (
        raw["parent"] is not None
        or is_container(raw)
        or candidate["route"] != route_kind
        or not isinstance(candidate["dependencies"], list)
        or any(type(d) is not int for d in candidate["dependencies"])
        or candidate["dependencies"] != raw["dependencies"]
    ):
        raise ValueError("candidate route/dependencies differ from the collected issue")
    requirements = object_value(candidate["requirements"])
    if set(requirements) != REQUIREMENTS:
        raise ValueError("malformed candidate requirements")
    for key in REQUIREMENTS:
        nonempty(requirements[key], key)
    inputs = inputs_for(snapshot, store, n, sources)
    if (
        inputs_for(snapshot, store, n) != snapshot["execution_inputs"][str(n)]
        or digest(
            autonomous_basis(
                requirements,
                nonempty(candidate["rationale"], "rationale"),
                sources,
                inputs,
            )
        )
        != candidate["basis_sha256"]
    ):
        raise ValueError(
            "candidate requirements/sources do not match its execution basis"
        )
    assert_fresh(gh, store, root, snapshot, n, sources)


def autonomous_basis(
    requirements: dict[str, Any],
    rationale: str,
    sources: list[str],
    inputs: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": "autonomous_decision",
        **requirements,
        "rationale": rationale,
        "sources": sources,
        "input_sha256": digest(inputs),
        "policy_version": POLICY_VERSION,
    }


def defer_decision(result: dict[str, Any], n: int, stage: str) -> None:
    reason = "入力変更のため延期。次の予定回または明示実行で再判断する。"
    result["decisions"] = [d for d in result["decisions"] if d["issue"] != n]
    result["deferred"].append({"issue": n, "stage": stage, "reason": reason})
    result["diagnostics"].append(f"#{n}: deferred ({stage}); {reason}")


def retain_fresh_decisions(
    gh: GitHub,
    store: Store,
    root: Path,
    snapshot: dict[str, Any],
    result: dict[str, Any],
    stage: str,
) -> None:
    """Caller holds Store.locked(); only the initial subjects are reconsidered."""
    decisions = result["decisions"]
    if not decisions:
        return
    seeds = {d["issue"] for d in decisions}
    for decision in decisions:
        seeds.update(
            history_owner(snapshot, n)
            for n in source_references(snapshot["repo"], decision["sources"])[0]
        )
    current = collect(gh, store, root, seeds)
    for decision in decisions:
        n = decision["issue"]
        try:
            assert_material_fresh(snapshot, current, n, decision["sources"])
        except InputsChanged:
            defer_decision(result, n, stage)


def record_decision(
    gh: GitHub,
    store: Store,
    root: Path,
    run_dir: Path,
    snapshot: dict[str, Any],
    result: dict[str, Any],
    decision: dict[str, Any],
) -> dict[str, Any] | None:
    """Caller holds Store.locked(); surround each publication with target checks."""
    n = decision["issue"]
    sources = decision["sources"]
    session = ParentSession(client_for(gh, store), store, n, None)
    assert_fresh(gh, store, root, snapshot, n, sources)
    action = publish_decision(session, decision, snapshot)
    result["publications"].append({"issue": n, "action": action})
    Store.write_json(run_dir / "result.json", result)
    current = assert_fresh(gh, store, root, snapshot, n, sources)
    if decision["disposition"] != "startable":
        return None
    # Display-only comments may have changed since the agent read them.
    inputs = execution_input(
        ParentSession(SnapshotGitHub(current), store, n, None),
        context=execution_context(snapshot, n, sources),
    )
    if inputs != inputs_for(snapshot, store, n, sources):
        raise ValueError("execution input differs from the agent's fixed input")
    basis = autonomous_basis(
        decision["requirements"],
        decision["rationale"],
        [source_url(snapshot, s) for s in decision["sources"]],
        inputs,
    )
    assert_fresh(gh, store, root, snapshot, n, sources)
    try:
        recorded = record_autonomous(
            session, {"basis": basis, "inputs": inputs, "ignored_comments": []}
        )
    except ValueError:
        # Parent also checks its issue during publication. Defer only if the
        # collected target actually changed; other errors still fail the run.
        assert_fresh(gh, store, root, snapshot, n, sources)
        raise
    assert_fresh(gh, store, root, snapshot, n, sources)
    return {
        "schema_version": 1,
        "repo": snapshot["repo"],
        **recorded,
        "route": "parent"
        if snapshot["issues"][str(n)]["children"]
        or "issue:parent" in {x["name"] for x in snapshot["issues"][str(n)]["labels"]}
        else "standalone",
        "priority": decision["priority"],
        "input_sha256": snapshot["input_sha256"],
        "target_sha256": digest(material(snapshot, n, sources)),
        "code_commit": snapshot["code"]["commit"],
        "requirements": decision["requirements"],
        "dependencies": decision["dependencies"],
        "rationale": basis["rationale"],
        "sources": basis["sources"],
    }


def run(
    gh: GitHub,
    store: Store,
    root: Path,
    run_dir: Path,
    *,
    apply: bool = False,
    timeout: float = 1800,
    runner: Path | None = None,
    stop: StopRequest | None = None,
) -> dict[str, Any]:
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a finite positive number")
    require_client(gh, store)
    root, run_dir = root.resolve(), run_dir.absolute()
    create_state_directory(run_dir, target=run_dir.parent, parents=True)
    result: dict[str, Any] = {
        "schema_version": RESULT_VERSION,
        "result": "failed",
        "input_sha256": None,
        "decisions": [],
        "deferred": [],
        "candidates": [],
        "publications": [],
        "diagnostics": [],
    }
    try:
        if stop is not None:
            stop.check()
        with store.locked():
            snapshot = collect(gh, store, root)
            snapshot["input_sha256"] = digest(material(snapshot))
            result["input_sha256"] = snapshot["input_sha256"]
            snapshot["execution_inputs"] = {
                str(n): inputs_for(snapshot, store, n)
                for n in snapshot["subjects"]
                if not is_container(snapshot["issues"][str(n)])
            }
        if stop is not None:
            stop.check()
        Store.write_json(run_dir / "input.json", snapshot)
        write_agent_input(snapshot, run_dir / "agent-input")
        # Always one fresh turn, even if material equals a previous scheduled run.
        raw = (
            judge(root, run_dir, timeout, runner)
            if stop is None
            else judge(root, run_dir, timeout, runner, stop=stop)
        )
        if stop is not None:
            stop.check()
        Store.write_json(run_dir / "agent-output.json", raw)
        decisions, diagnostics = validate(raw, snapshot)
        result["decisions"] = decisions
        result["diagnostics"].extend(diagnostics)
        with store.locked():
            # Check public payloads before the first irreversible publication.
            for decision in decisions:
                ParentSession(
                    client_for(gh, store), store, decision["issue"], None
                ).public(decision)
            retain_fresh_decisions(gh, store, root, snapshot, result, "preflight")
        if not apply:
            result["result"] = "preview"
        else:
            candidates = []
            for decision in result["decisions"]:
                if stop is not None:
                    stop.check()
                n = decision["issue"]
                if is_container(snapshot["issues"][str(n)]):
                    continue
                with store.locked():
                    try:
                        candidate = record_decision(
                            gh, store, root, run_dir, snapshot, result, decision
                        )
                    except InputsChanged:
                        defer_decision(result, n, "publication")
                        continue
                    if candidate is not None:
                        candidates.append(candidate)
            with store.locked():
                retain_fresh_decisions(gh, store, root, snapshot, result, "final_check")
            result["result"] = "recorded"
            accepted = {d["issue"] for d in result["decisions"]}
            result["candidates"] = sorted(
                (c for c in candidates if c["parent"] in accepted),
                key=lambda c: c["priority"],
            )
        if result["deferred"] and not result["decisions"]:
            result["result"] = "deferred"
        if stop is not None:
            stop.check()
    except (
        ValueError,
        OSError,
        subprocess.SubprocessError,
        KeyError,
        TypeError,
    ) as exc:
        if isinstance(exc, (StateFileError, RegistryStateError)):
            report_failure(exc)
        result["result"] = "failed"
        result["candidates"] = []
        result["diagnostics"].append(f"{type(exc).__name__}: {exc}")
    result["deferred"].sort(key=lambda d: d["issue"])
    Store.write_json(run_dir / "result.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", help="owner/repo; default: gh repo view")
    parser.add_argument("--cwd", type=Path, default=repo_root())
    parser.add_argument(
        "--run-dir", type=Path, required=True, help="new private artifact directory"
    )
    parser.add_argument(
        "--parent-state-dir", type=Path, help="existing shared registry directory"
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="publish judgments/bases; never assign or launch parents",
    )
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--agent-exec", type=Path)
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        store = Store(args.parent_state_dir or state_directory())
        result = run(
            GitHub(args.repo, store=store),
            store,
            args.cwd,
            args.run_dir,
            apply=args.apply,
            timeout=args.timeout,
            runner=(args.agent_exec or standard_runner()).resolve(),
        )
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        if isinstance(exc, (StateFileError, RegistryStateError)):
            report_failure(exc)
        result = {
            "schema_version": RESULT_VERSION,
            "result": "failed",
            "decisions": [],
            "deferred": [],
            "candidates": [],
            "diagnostics": [f"{type(exc).__name__}: {exc}"],
        }
    # Detailed prose, CLI/session identifiers and absolute paths stay in private artifacts.
    print(
        json.dumps(
            {
                "schema_version": RESULT_VERSION,
                "result": result["result"],
                "decision_count": len(result["decisions"]),
                "deferred_count": len(result["deferred"]),
                "candidate_count": len(result["candidates"]),
                "diagnostic_count": len(result["diagnostics"]),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 2 if result["result"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
