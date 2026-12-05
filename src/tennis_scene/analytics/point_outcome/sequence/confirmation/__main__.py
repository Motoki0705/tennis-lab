"""Evaluate whole-match confirmation or compare two saved reports."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path

from src.tennis_scene.analytics.ingest.input_files import json_object, sha256_value
from src.tennis_scene.analytics.ingest.v4_reader import SPLITS
from src.tennis_scene.analytics.point_outcome.sequence.confirmation_metrics import (
    ADOPTION_RULE,
    compare_reports,
)
from src.tennis_scene.analytics.point_outcome.sequence.contracts import TERMINAL_MODES
from src.tennis_scene.analytics.point_outcome.sequence.evaluate_confirmation import (
    run_evaluation,
)
from src.tennis_scene.pipeline.provenance.source_identity import source_commit
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    RuntimePathRoots,
)
from src.utils.paths import PROJECT_ROOT

PATH_BOUNDARY = NonHydraPathBoundary(
    name="tennis_scene.analytics.point_outcome.sequence.confirmation",
    fields=(
        BoundaryPathField(
            "dataset",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            required=False,
        ),
        BoundaryPathField(
            "players",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "terminal_reference",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "preregistration",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "baseline_report",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "candidate_report",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
    ),
)


def _resolver(data_root: Path) -> PathResolver:
    return PathResolver(
        RuntimePathRoots(
            project_root=PROJECT_ROOT,
            data_root=data_root,
            checkpoint_root=PROJECT_ROOT,
            artifact_root=PROJECT_ROOT,
            output_root=PROJECT_ROOT,
            cache_root=PROJECT_ROOT,
            external_asset_root=PROJECT_ROOT,
        )
    )


def _registration(path: Path, candidate: str, head: str) -> str:
    raw = path.read_bytes()
    registration = json_object(raw, "preregistration")
    expected = {
        "schema_version": 1,
        "candidate": candidate,
        "commit": head,
        "adoption_rule": ADOPTION_RULE,
    }
    if registration != expected or type(registration["schema_version"]) is not int:
        raise ValueError(
            "Preregistration must match the candidate, full HEAD and adoption rule"
        )
    return sha256(raw).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser(
        "evaluate", help="infer the full match and score the requested splits"
    )
    evaluate.add_argument(
        "--terminal-mode", choices=TERMINAL_MODES, action="append", required=True
    )
    evaluate.add_argument("--split", choices=SPLITS, action="append", required=True)
    evaluate.add_argument("--candidate", required=True)
    evaluate.add_argument("--players", required=True, type=Path)
    evaluate.add_argument("--terminal-reference", required=True, type=Path)
    evaluate.add_argument("--terminal-reference-sha256", required=True)
    evaluate.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    evaluate.add_argument("--preregistration", type=Path)
    evaluate.add_argument(
        "--team-statistics", action="store_true",
        help="evaluate path intervals for train team statistics (requires --split train)",
    )
    evaluate.add_argument(
        "--rejection-slack", type=int, choices=(0, 1, 2),
        help="also evaluate team-statistic intervals up to this many extra rejections per path",
    )
    compare = commands.add_parser(
        "compare", help="compare already scored baseline and candidate reports"
    )
    compare.add_argument("--baseline", dest="baseline_report", required=True, type=Path)
    compare.add_argument(
        "--candidate", dest="candidate_report", required=True, type=Path
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "compare":
            paths = PATH_BOUNDARY.validate(
                {
                    "baseline_report": args.baseline_report.expanduser().resolve(),
                    "candidate_report": args.candidate_report.expanduser().resolve(),
                },
                resolver=_resolver(PROJECT_ROOT),
                independent_artifact_inputs=True,
            )
            report = compare_reports(
                json_object(
                    paths.declared("baseline_report").path.read_bytes(),
                    "baseline report",
                ),
                json_object(
                    paths.declared("candidate_report").path.read_bytes(),
                    "candidate report",
                ),
            )
        else:
            if len(set(args.split)) != len(args.split) or len(
                set(args.terminal_mode)
            ) != len(args.terminal_mode):
                raise ValueError("List each split and terminal mode once")
            pin = sha256_value(
                args.terminal_reference_sha256, "terminal reference SHA-256"
            )
            if args.team_statistics and args.split != ["train"]:
                raise ValueError("Team statistics require exactly --split train")
            if args.rejection_slack is not None and not args.team_statistics:
                raise ValueError("Rejection slack requires --team-statistics")
            if not args.candidate.strip():
                raise ValueError("Candidate identifier must be nonempty")
            data_root = args.data_root.expanduser().resolve()
            resolver = _resolver(data_root)
            head = source_commit()
            registration = None
            if "test" in args.split:
                if args.preregistration is None:
                    raise ValueError(
                        "test scoring requires an explicit --preregistration file"
                    )
                paths = PATH_BOUNDARY.validate(
                    {"preregistration": args.preregistration.expanduser().resolve()},
                    resolver=resolver,
                    independent_artifact_inputs=True,
                )
                registration = _registration(
                    paths.declared("preregistration").path, args.candidate, head
                )
            paths = PATH_BOUNDARY.validate(
                {
                    "dataset": data_root
                    / "tennis_multiview"
                    / "processed"
                    / "meiji_4cam",
                    "players": args.players.expanduser().resolve(),
                    "terminal_reference": args.terminal_reference.expanduser().resolve(),
                },
                resolver=resolver,
                independent_artifact_inputs=True,
            )
            report = run_evaluation(
                root=paths.declared("dataset").path,
                resolver=resolver,
                players=paths.declared("players").path,
                terminal_reference=(paths.declared("terminal_reference").path, pin),
                terminal_modes=args.terminal_mode,
                requested_splits=args.split,
                candidate=args.candidate,
                head=head,
                registration=registration,
                team_statistics=args.team_statistics,
                rejection_slack=0 if args.rejection_slack is None else args.rejection_slack,
            )
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: error: {error}\n")
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
