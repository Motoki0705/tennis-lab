"""Generate or audit player observations from a reconstructed match."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from src.tennis_scene.analytics.export import write_json
from src.tennis_scene.analytics.player_observations.candidates import build_observations
from src.tennis_scene.analytics.player_observations.inputs import (
    IDENTITY_CONDITIONS,
    FrozenInputs,
)
from src.utils.configuration import PathResolver, RuntimePathRoots
from src.utils.paths import PROJECT_ROOT
from src.utils.tennis_scoring import CourtEnd


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match-directory", required=True, type=Path)
    parser.add_argument("--manifest-sha256")

    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="write one candidate document")
    generate.add_argument("--identity", required=True, choices=IDENTITY_CONDITIONS)
    generate.add_argument("--opening-a-end", required=True, type=int, choices=(-1, 1))
    commands.add_parser("audit", help="score both identity conditions using evaluation references")

    args = parser.parse_args(argv)
    try:
        root = args.match_directory.expanduser().resolve(strict=True)
        if not root.is_dir():
            raise ValueError("match_directory must be an existing directory")
        frozen = FrozenInputs.read(root, args.manifest_sha256)
        if args.command == "generate":
            result = build_observations(
                frozen, frozen.identity(args.identity), opening_a_end=cast(CourtEnd, args.opening_a_end)
            )
        else:
            from src.tennis_scene.analytics.player_observations.audit import audit_match

            resolver = PathResolver(
                RuntimePathRoots(
                    project_root=PROJECT_ROOT, data_root=root.parent, checkpoint_root=PROJECT_ROOT,
                    artifact_root=PROJECT_ROOT, output_root=PROJECT_ROOT, cache_root=PROJECT_ROOT,
                    external_asset_root=PROJECT_ROOT,
                )
            )
            result = audit_match(frozen, resolver=resolver)
        write_json(sys.stdout, result)
    except (KeyError, OSError, TypeError, ValueError) as error:
        print(f"player-observations: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
