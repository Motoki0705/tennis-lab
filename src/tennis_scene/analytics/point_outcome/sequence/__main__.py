"""Evaluate the annotated sequence baseline on the frozen Meiji V6 match."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from functools import partial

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
from src.tennis_scene.analytics.point_outcome.sequence.meiji import (
    read_meiji_observations,
    read_meiji_references,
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
            "dataset",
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
    args = parser.parse_args(argv)
    data_root = (PROJECT_ROOT / "data").resolve()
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
        {"dataset": data_root / "tennis_multiview" / "processed" / "meiji_4cam"},
        resolver=resolver,
    )
    meiji_root = paths.declared("dataset").path
    observed = read_meiji_observations(
        meiji_root, boundaries=args.boundaries, opening=args.opening
    )
    report = {
        "schema": "annotated_sequence_evaluation.v2",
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
            partial(read_meiji_references, meiji_root, observed, resolver=resolver),
        ),
    }
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
