"""Generate or audit player observations on the frozen Meiji V6 release."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from src.tennis_scene.analytics.hitter_v4 import FileRef
from src.tennis_scene.analytics.player_observations.candidates import build_observations
from src.tennis_scene.analytics.player_observations.inputs import (
    IDENTITY_CONDITIONS,
    FrozenInputs,
)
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
from src.utils.tennis_scoring import CourtEnd

PATH_BOUNDARY = NonHydraPathBoundary(
    name="tennis_scene.analytics.player_observations",
    fields=(
        BoundaryPathField(
            "benchmark",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "match_directory",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            required=False,
        ),
        BoundaryPathField(
            "terminal_gt",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "match_settings",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "visual_labels",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "gt_id",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "match_default",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
    ),
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)

    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="write one candidate document")
    generate.add_argument("--identity", required=True, choices=IDENTITY_CONDITIONS)
    generate.add_argument("--auto-binding-sha256")
    generate.add_argument("--opening-a-end", required=True, type=int, choices=(-1, 1))

    audit = commands.add_parser("audit", help="score two saved candidate documents")
    audit.add_argument("--gt-id", required=True, type=Path)
    audit.add_argument("--match-default", required=True, type=Path)
    audit.add_argument("--auto-binding-sha256", required=True)
    audit.add_argument("--terminal-gt", required=True, type=Path)
    audit.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    audit.add_argument("--match-directory", required=True, type=Path)
    audit.add_argument("--annotation-sha256", required=True)
    for name in ("match-settings", "visual-labels"):
        audit.add_argument(f"--{name}", required=True, type=Path)
        audit.add_argument(f"--{name}-sha256", required=True)

    args = parser.parse_args(argv)
    try:
        values = {"benchmark": args.benchmark.expanduser().resolve()}
        if args.command == "audit":
            values.update(
                {
                    name: getattr(args, name).expanduser().resolve()
                    for name in (
                        "gt_id",
                        "match_default",
                        "match_directory",
                        "terminal_gt",
                        "match_settings",
                        "visual_labels",
                    )
                }
            )
            data_root = args.data_root.expanduser().resolve()
        else:
            data_root = (PROJECT_ROOT / "data").resolve()
        resolver = PathResolver(
            RuntimePathRoots(
                project_root=PROJECT_ROOT,
                data_root=data_root,
                artifact_root=PROJECT_ROOT,
                checkpoint_root=PROJECT_ROOT,
                output_root=PROJECT_ROOT,
                cache_root=PROJECT_ROOT,
                external_asset_root=PROJECT_ROOT,
            )
        )
        paths = PATH_BOUNDARY.validate(
            values, resolver=resolver, independent_artifact_inputs=True
        )
        frozen = FrozenInputs.read(
            paths.declared("benchmark").path, args.manifest_sha256
        )

        if args.command == "generate":
            identity = frozen.identity(
                args.identity, auto_binding_sha256=args.auto_binding_sha256
            )
            document = build_observations(
                frozen, identity, opening_a_end=cast(CourtEnd, args.opening_a_end)
            )
            indent = None
        else:
            from src.tennis_scene.analytics.player_observations.audit import (
                audit_release,
            )

            document = audit_release(
                frozen,
                auto_binding_sha256=args.auto_binding_sha256,
                gt_document=paths.declared("gt_id").path,
                auto_document=paths.declared("match_default").path,
                match_directory=paths.declared("match_directory").path,
                annotation_sha256=args.annotation_sha256,
                terminal_gt=paths.declared("terminal_gt").path,
                match_settings=FileRef(
                    paths.declared("match_settings").path, args.match_settings_sha256
                ),
                visual_labels=FileRef(
                    paths.declared("visual_labels").path, args.visual_labels_sha256
                ),
                resolver=resolver,
            )
            indent = 2
        print(
            json.dumps(
                document,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                indent=indent,
            )
        )
    except (KeyError, OSError, TypeError, ValueError) as error:
        print(f"player-observations: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
