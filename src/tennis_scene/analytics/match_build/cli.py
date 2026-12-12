"""Build match statistics from a published reconstruction."""

from __future__ import annotations

import argparse
import json
import os
import secrets
from pathlib import Path
from typing import TYPE_CHECKING

from src.tennis_scene.analytics.input_policy import SEQUENCE_MODES
from src.tennis_scene.analytics.metrics import REVIEWED_SEQUENCE
from src.tennis_scene.point_outcome_review.server import (
    DEFAULT_REVIEW_PORT,
    add_review_port_argument,
)

if TYPE_CHECKING:
    from .build import PolicyChoice


def add_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = commands.add_parser("match-build", help=__doc__)
    sub = parser.add_subparsers(dest="build_command", required=True)
    run = sub.add_parser(
        "run", help="build or resume analytics with a dedicated database"
    )
    run.add_argument("build_match_directory", metavar="MATCH_DIRECTORY", type=Path)
    run.add_argument("--output", dest="output_dir", type=Path, required=True)
    run.add_argument("--mode", choices=SEQUENCE_MODES, default=REVIEWED_SEQUENCE)
    run.add_argument("--database", choices=("cleanup", "keep"), required=True)
    add_review_port_argument(run)
    policy = run.add_mutually_exclusive_group()
    policy.add_argument("--strict", action="store_true")
    policy.add_argument("--best-estimate", action="store_true")
    policy.add_argument("--fact-policy", dest="build_fact_policy", type=Path)
    policy.add_argument("--derive-fact-policy", action="store_true")
    web = sub.add_parser(
        "web", help="run the Web build on the specified dedicated database"
    )
    web.add_argument("build_match_directory", metavar="MATCH_DIRECTORY", type=Path)
    web.add_argument("--prepare", action="store_true")
    database = sub.add_parser(
        "start-database", help="provision a new database for analytics comparisons"
    )
    for name in ("container", "volume", "owner"):
        database.add_argument(f"--{name}", required=True)


def _required(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"Set {name} for the dedicated match build")
    return value


def _policy(args: argparse.Namespace) -> PolicyChoice | None:
    from .build import PolicyChoice

    if args.strict:
        return PolicyChoice("strict")
    if args.best_estimate:
        return PolicyChoice("best_estimate")
    if args.derive_fact_policy:
        return PolicyChoice("derive")
    return (
        PolicyChoice("file", args.build_fact_policy)
        if args.build_fact_policy is not None
        else None
    )


def path_arguments(args: argparse.Namespace) -> dict[str, Path]:
    if args.build_command == "web":
        args.output_dir = Path(_required("OUT"))
        args.build_fact_policy = (
            None if args.prepare else Path(_required("FACT_POLICY"))
        )
    paths = {
        "build_match_directory": args.build_match_directory.expanduser().resolve(
            strict=True
        ),
        "output_dir": args.output_dir.expanduser().resolve(),
    }
    if args.build_fact_policy is not None:
        paths["build_fact_policy"] = args.build_fact_policy.expanduser().resolve()
    return paths


def run_command(args: argparse.Namespace) -> int:
    from .build import build_match_analytics, build_web_match
    from .database import DatabaseSpec, connect_database, start_database

    try:
        if args.build_command == "run":
            result = build_match_analytics(
                args.build_match_directory,
                args.output_dir,
                mode=args.mode,
                choice=_policy(args),
                database_lifetime=args.database,
                review_port=DEFAULT_REVIEW_PORT if args.review_port is None else args.review_port,
            )
        elif args.build_command == "web":
            spec = DatabaseSpec(
                _required("TENNIS_WEB_DB_CONTAINER"),
                _required("TENNIS_WEB_DB_VOLUME"),
                _required("TENNIS_WEB_DB_OWNER"),
                os.environ.get("TENNIS_WEB_DB_INSTANCE"),
            )
            database = connect_database(
                spec,
                port=int(_required("TENNIS_WEB_DB_PORT")),
                target=os.environ.get("TENNIS_WEB_DB_CONTAINER_ID"),
            )
            result = build_web_match(
                args.build_match_directory,
                args.output_dir,
                database,
                policy=args.build_fact_policy,
            )
        else:
            spec = DatabaseSpec(
                args.container, args.volume, args.owner, secrets.token_hex(16)
            )
            result = start_database(spec).receipt()
    except KeyboardInterrupt:
        return 130
    print(json.dumps(result, sort_keys=True))
    return 3 if result.get("status") == "waiting_for_input" else 0
