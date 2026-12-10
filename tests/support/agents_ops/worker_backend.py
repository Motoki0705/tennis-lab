"""Exercise runner and recovery boundaries with an injected runner binary."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path


def exercise(argv: list[str]) -> int | None:
    modes = {"fixture-run", "fixture-plan"}
    if not modes.intersection(argv):
        return None
    capture = importlib.import_module("decision_logs.parent_commands")
    capture_types = importlib.import_module("decision_logs.capture")
    current = capture_types.CURRENT
    session_identity = importlib.import_module("lib.identity").session_identity
    repair_request = importlib.import_module("lib.repair_turn").request
    manual_workers = importlib.import_module("parent.manual_workers")
    worker_preflight = importlib.import_module("parent.worker_preflight")
    github = importlib.import_module("parent.github").GitHub
    parent_session = importlib.import_module("parent.session").ParentSession
    state = importlib.import_module("parent.state")
    read_original = importlib.import_module("worker_logs.sources").read_original

    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--parent", type=int, required=True)
    parser.add_argument("--state-dir", type=Path)
    parser.add_argument("mode", choices=sorted(modes))
    parser.add_argument("--child", type=int, required=True)
    parser.add_argument("--worker")
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--additional-instruction-file", type=Path)
    parser.add_argument("--from", dest="base_ref")
    parser.add_argument("--planning", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--replace-session", action="store_true")
    parser.add_argument("--restart-evidence-file", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--model-reason-file", type=Path)
    parser.add_argument("--repair-id")
    parser.add_argument("--repair-pr", type=int)
    parser.add_argument("--action")
    parser.add_argument("--answer-file", type=Path)
    parser.add_argument("--decision-id")
    parser.add_argument("--plan-id")
    parser.add_argument("--retry-of")
    parser.add_argument("--changes-file", type=Path)
    args = parser.parse_args(argv)
    store = state.Store(args.state_dir or state.state_directory())
    gh = github(args.repo, store=store)
    key = f"{gh.repo.casefold()}#{args.parent}"
    owner = session_identity(os.environ)
    token = None
    args.command = "delegate"
    args.reserve_only = False

    def begin() -> None:
        nonlocal token
        if token is None:
            token = current.set(capture.begin(args, store, gh.repo, args.parent))

    try:
        match args.mode:
            case "fixture-run":
                manual_workers.require_runner_environment()
                code, result = manual_workers.run_worker(
                    gh,
                    store,
                    args.parent,
                    owner,
                    child=args.child,
                    worker=args.worker,
                    prompt=args.prompt_file,
                    base_ref=args.base_ref,
                    planning=args.planning,
                    resume=args.resume,
                    replace_session=args.replace_session,
                    model=args.model,
                    repair=repair_request(args.repair_id, args.repair_pr)
                    if args.repair_id or args.repair_pr
                    else None,
                    additional=read_original(args.additional_instruction_file)
                    if args.additional_instruction_file
                    else None,
                    model_reason=read_original(args.model_reason_file)
                    if args.model_reason_file
                    else None,
                    restart_evidence=read_original(args.restart_evidence_file)
                    if args.restart_evidence_file
                    else None,
                    begin_capture=begin,
                )
                begin()
                result = capture.complete(args, result, exit_code=code)
            case "fixture-plan":
                args.reserve_only = (
                    True  # Record a planning answer without starting a fixture process.
                )
                begin()
                with store.operation(key), store.locked():
                    session = parent_session(
                        gh, store, args.parent, owner, worker=args.worker or "primary"
                    )
                    result = worker_preflight.decide(
                        session,
                        args.child,
                        args.action,
                        read_original(args.answer_file),
                    )
                code = 0
                result = capture.complete(args, result, exit_code=code)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return int(code)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        if not isinstance(
            exc,
            (
                capture_types.CaptureInputError,
                manual_workers.RunnerEnvironmentUnavailable,
            ),
        ):
            begin()
        capture.failed(exc)
        print(str(exc), file=sys.stderr)
        return 2
    finally:
        if token is not None:
            current.reset(token)
