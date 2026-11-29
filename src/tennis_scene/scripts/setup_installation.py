"""Complete checkout setup after Spin's bootstrap has synced the venv."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.tennis_scene.installation_cli import PROFILES, run_setup
from src.utils.checkout_setup import SetupLog
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathContractError,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    RuntimePathRoots,
)
from src.utils.paths import PROJECT_ROOT

PATH_BOUNDARY = NonHydraPathBoundary(
    name="tennis_scene.setup_installation",
    fields=(
        BoundaryPathField(
            "logs", PathRole.OUTPUT, PathDirection.OUTPUT, PathKind.DIRECTORY
        ),
        BoundaryPathField(
            "assets_from",
            PathRole.CHECKPOINT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "cuda_home",
            PathRole.EXTERNAL_ASSET,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            allow_role_root=True,
            required=False,
        ),
    ),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("logs", type=Path)
    parser.add_argument("--no-hooks", action="store_true")
    parser.add_argument("--assets-from", type=Path)
    parser.add_argument("--cuda-home", type=Path)
    parser.add_argument("--cuda-arch")
    args = parser.parse_args(argv)
    repo = PROJECT_ROOT
    try:
        # Bootstrap creates an absolute log directory. Operator-supplied inputs
        # can be relative to the checkout and each declares its own read root.
        arguments: dict[str, Path] = {"logs": args.logs}
        checkpoint_root = (repo / "ckpt").resolve()
        external_root = (repo / "third_party").resolve()
        if args.assets_from is not None:
            checkpoint_root = (repo / args.assets_from).resolve()
            arguments["assets_from"] = checkpoint_root
        if args.cuda_home is not None:
            external_root = (repo / args.cuda_home).resolve()
            arguments["cuda_home"] = external_root
        roots = RuntimePathRoots(
            project_root=repo,
            data_root=(repo / "data").resolve(),
            checkpoint_root=checkpoint_root,
            artifact_root=(repo / "outputs").resolve(),
            output_root=(repo / "outputs/spin-setup").resolve(),
            cache_root=(repo / ".cache").resolve(),
            external_asset_root=external_root,
        )
        paths = PATH_BOUNDARY.validate(arguments, resolver=PathResolver(roots))
        log_path = paths.declared("logs").path
        if not log_path.is_dir():
            raise PathContractError(
                f"Setup log directory has not been created: {log_path}"
            )
    except (OSError, RuntimeError, PathContractError) as error:
        print(f"setup: {error}", file=sys.stderr)
        return 1
    return run_setup(
        SetupLog(repo, log_path),
        profile=args.profile,
        no_hooks=args.no_hooks,
        assets_from=paths.declared("assets_from").path
        if "assets_from" in paths
        else None,
        cuda_home=paths.declared("cuda_home").path if "cuda_home" in paths else None,
        cuda_arch=args.cuda_arch,
    )


if __name__ == "__main__":
    raise SystemExit(main())
