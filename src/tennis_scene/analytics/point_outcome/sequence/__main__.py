"""Evaluate the annotated sequence baseline on a reconstructed match."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from functools import partial
from pathlib import Path

from src.tennis_scene.analytics.point_outcome.auto_point import BOUNDARY_KINDS
from src.tennis_scene.analytics.point_outcome.rules import RULE_VERSION
from src.tennis_scene.analytics.point_outcome.score_candidates import (
    MAX_SCORE_CANDIDATES,
)
from src.tennis_scene.analytics.point_outcome.sequence.baseline import (
    BASELINE_VERSION,
    infer_baseline,
)
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import (
    evaluate_sequence,
)
from src.tennis_scene.analytics.point_outcome.sequence.match import (
    read_match_observations,
    read_match_references,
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
    name="tennis_scene.analytics.point_outcome.sequence",
    fields=(
        BoundaryPathField(
            "match_directory",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
        ),
    ),
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boundaries", required=True, choices=BOUNDARY_KINDS)
    parser.add_argument(
        "--opening",
        required=True,
        choices=("unknown", "c2"),
        help="Start at 0–0 with unknown serving team and end, or apply the C2 opening prior",
    )
    parser.add_argument("--match-directory", type=Path, required=True)
    args = parser.parse_args(argv)
    match_directory = args.match_directory.expanduser().resolve()
    data_root = match_directory.parent
    resolver = PathResolver(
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
    paths = PATH_BOUNDARY.validate(
        {"match_directory": match_directory},
        resolver=resolver,
    )
    match_directory = paths.declared("match_directory").path
    observed = read_match_observations(
        match_directory, boundaries=args.boundaries, opening=args.opening
    )
    report = {
        "schema": "annotated_sequence_evaluation",
        "schema_version": 2,
        "source_head": source_commit(),
        "estimator": BASELINE_VERSION,
        "point_rules": RULE_VERSION,
        "condition": observed.match.condition,
        "boundaries": args.boundaries,
        "opening": args.opening,
        "setup": asdict(observed.match.setup),
        "court_profile": observed.match.profile.to_record(),
        "observation_policy": "service",
        "state_limit": MAX_SCORE_CANDIDATES,
        "inputs": observed.pins,
        **evaluate_sequence(
            infer_baseline,
            observed.match,
            partial(read_match_references, match_directory, observed, resolver=resolver),
        ),
    }
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
