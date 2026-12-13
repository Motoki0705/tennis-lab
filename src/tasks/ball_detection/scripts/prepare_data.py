"""Pin dataset digests, temporal packs and evaluation owners."""

from __future__ import annotations

import argparse
from pathlib import Path

from omegaconf import OmegaConf

from src.tasks.ball_detection.data.selection import Selection, TrainingInputs
from src.tasks.ball_detection.data.windows.all_frames import AllFrameWindowConfig
from src.tasks.ball_detection.data.windows.plan import prepare_windows
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    RuntimePathRoots,
)

PATH_BOUNDARY = NonHydraPathBoundary(
    name="ball_detection.prepare_windows",
    fields=(
        BoundaryPathField(
            "data_root",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "config",
            PathRole.PROJECT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
        ),
        BoundaryPathField(
            "output", PathRole.OUTPUT, PathDirection.OUTPUT, PathKind.DIRECTORY
        ),
    ),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--window-lengths", nargs="+", type=int, default=[32, 64, 128])
    parser.add_argument("--pack-stride", type=int, default=16)
    parser.add_argument("--timestamp-gap-factor", type=float, default=2.5)
    args = parser.parse_args()
    declared = {f.name: getattr(args, f.name) for f in PATH_BOUNDARY.fields}
    if not all(p.is_absolute() for p in declared.values()):
        parser.error("Use absolute data, config and output paths")
    roots = RuntimePathRoots(
        project_root=args.config.parent,
        data_root=args.data_root,
        output_root=args.output.parent,
        artifact_root=args.output.parent,
        checkpoint_root=args.output.parent,
        cache_root=args.output.parent,
        external_asset_root=args.output.parent,
    )
    resolver = PathResolver(roots)
    paths = PATH_BOUNDARY.validate(declared, resolver=resolver)
    selection = Selection.model_validate(
        OmegaConf.to_container(
            OmegaConf.load(paths.declared("config").path), resolve=True
        )
    )
    inputs = TrainingInputs(
        selection, lambda root: resolver.resolve(PathRole.DATA, root)
    )
    configs = [
        AllFrameWindowConfig(
            t,
            pack_stride=args.pack_stride,
            timestamp_gap_factor=args.timestamp_gap_factor,
        )
        for t in args.window_lengths
    ]
    prepare_windows(inputs, paths.declared("output").path, configs=configs)
    print(inputs.identity)


if __name__ == "__main__":
    main()
