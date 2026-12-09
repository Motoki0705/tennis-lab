"""Build match statistics from a published reconstruction."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import signal
import sys
from pathlib import Path
from types import FrameType

from src.tennis_scene.analytics.input_policy import SEQUENCE_MODES
from src.tennis_scene.analytics.metrics import REVIEWED_SEQUENCE

from .build import PolicyChoice, build_match_analytics, build_web_match
from .database import DatabaseSpec, connect_database, start_database


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser(
        "run", help="build or resume analytics with a dedicated database"
    )
    run.add_argument("match", type=Path)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--mode", choices=SEQUENCE_MODES, default=REVIEWED_SEQUENCE)
    run.add_argument("--database", choices=("cleanup", "keep"), required=True)
    policy = run.add_mutually_exclusive_group()
    policy.add_argument("--strict", action="store_true")
    policy.add_argument("--fact-policy", type=Path)
    policy.add_argument("--derive-fact-policy", action="store_true")
    web = sub.add_parser(
        "web", help="run the Web build on the specified dedicated database"
    )
    web.add_argument("match", type=Path)
    web.add_argument("--prepare", action="store_true")
    database = sub.add_parser(
        "start-database", help="provision a new database for analytics comparisons"
    )
    for name in ("container", "volume", "owner"):
        database.add_argument(f"--{name}", required=True)
    return parser


def _required(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"Set {name} for the dedicated match build")
    return value


def _policy(args: argparse.Namespace) -> PolicyChoice | None:
    if args.strict:
        return PolicyChoice("strict")
    if args.derive_fact_policy:
        return PolicyChoice("derive")
    return (
        PolicyChoice("file", args.fact_policy) if args.fact_policy is not None else None
    )


def _interrupt(signum: int, frame: FrameType | None) -> None:
    raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "run":
            old_handler = signal.signal(signal.SIGTERM, _interrupt)
            try:
                result = build_match_analytics(
                    args.match,
                    args.output,
                    mode=args.mode,
                    choice=_policy(args),
                    database_lifetime=args.database,
                )
            finally:
                signal.signal(signal.SIGTERM, old_handler)
        elif args.command == "web":
            policy = None if args.prepare else Path(_required("FACT_POLICY"))
            out = Path(_required("OUT"))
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
            result = build_web_match(args.match, out, database, policy=policy)
        else:
            spec = DatabaseSpec(
                args.container, args.volume, args.owner, secrets.token_hex(16)
            )
            result = start_database(spec).receipt()
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, KeyError) as error:
        print(f"match_build: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 3 if result.get("status") == "waiting_for_input" else 0


if __name__ == "__main__":
    raise SystemExit(main())
