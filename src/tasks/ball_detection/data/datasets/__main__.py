"""Verify every file and camera-clip in a source dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.tasks.ball_detection.data.datasets.contracts import DATASETS
from src.tasks.ball_detection.data.datasets.reader import BallDataset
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

PATH_BOUNDARY = NonHydraPathBoundary(
    name="ball_detection.verify_dataset",
    fields=(
        BoundaryPathField(
            "root",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
    ),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Existing dataset directory (absolute path)"
    )
    parser.add_argument(
        "--dataset", choices=DATASETS, required=True
    )
    parser.add_argument("--expected-digest")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not args.root.is_absolute():
        parser.error("root must be an absolute path")
    root = args.root.resolve()
    try:
        paths = PATH_BOUNDARY.validate(
            {"root": args.root},
            resolver=PathResolver(
                RuntimePathRoots(
                    project_root=root,
                    data_root=root,
                    checkpoint_root=root,
                    artifact_root=root,
                    output_root=root,
                    cache_root=root,
                    external_asset_root=root,
                )
            ),
        )
    except PathContractError as error:
        parser.error(str(error))
    dataset = BallDataset(
        paths.declared("root").path, args.dataset, expected_digest=args.expected_digest
    )
    dataset.verify(workers=args.workers)
    print(
        json.dumps(
            {
                "dataset": dataset.dataset,
                "digest": dataset.digest,
                "files": dataset.file_count,
                "camera_clips": len(dataset.clips),
            }
        )
    )


if __name__ == "__main__":
    main()
