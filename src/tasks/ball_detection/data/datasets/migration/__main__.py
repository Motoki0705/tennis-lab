"""CLI for one-time migration and full-frame readback."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from src.tasks.ball_detection.data.datasets.migration.legacy import (
    TrackNetOriginals,
    WebOriginals,
    legacy_identity,
    migrate_legacy,
)
from src.tasks.ball_detection.data.datasets.migration.match import (
    MatchInputs,
)
from src.tasks.ball_detection.data.datasets.migration.verify import (
    compare_legacy,
    compare_match,
)
from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.data.datasets.writer import dataset_writer
from src.tasks.ball_detection.data.store import BallFrameStore
from src.tasks.ball_detection.generate_dataset.frame_store.sources.recording import (
    write_match,
)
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

_SOURCE_DIRECTORIES = (
    "web_local",
    "web_distribution",
    "tracknet_archive",
    "tracknet_drive",
    "meiji_archive",
    "match",
)
PATH_BOUNDARY = NonHydraPathBoundary(
    name="ball_detection.migrate_dataset",
    fields=(
        BoundaryPathField(
            "container",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "legacy",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "web_local",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "web_distribution",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "tracknet_archive",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "tracknet_drive",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "meiji_archive",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "match",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "receipt",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "report", PathRole.OUTPUT, PathDirection.OUTPUT, PathKind.FILE
        ),
    ),
)


def _report(path: Path, payload: dict[str, object]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def _migrate(args: argparse.Namespace) -> None:
    old = BallFrameStore(args.legacy.resolve())
    identity = legacy_identity(old)
    web = tracknet = match = None
    with ExitStack() as stack:
        if args.dataset == "web":
            web = WebOriginals(args.web_local, args.web_distribution)
        elif args.dataset == "tracknet":
            tracknet = TrackNetOriginals(
                args.tracknet_archive, args.tracknet_drive, stack
            )
        else:
            match = MatchInputs(args.match)
        writer = stack.enter_context(
            dataset_writer(args.container / args.dataset, args.dataset)
        )
        records, legacy = migrate_legacy(
            old, writer, web=web, tracknet=tracknet, meiji_root=args.meiji_archive
        )
        media: list[dict[str, object]] = []
        if match is not None:
            more, media = write_match(match, writer, workers=args.workers)
            records.extend(more)
        if legacy_identity(old) != identity:
            raise ValueError("Old store index or metadata changed during migration")
        digest = writer.publish(records)
    counts = Counter(origin for row in legacy for origin in row["verified_origins"])
    _report(
        args.report,
        {
            "dataset": args.dataset,
            "dataset_digest": digest,
            "legacy_sha256": identity,
            "legacy_clips": legacy,
            "meiji_4cam_cameras": media,
            "original_sha256_matches": dict(counts),
            "legacy_frames_without_originals": sum(
                row["frames"] for row in legacy if not row["verified_origins"]
            ),
        },
    )
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "digest": digest,
                "original_sha256_matches": counts,
            }
        ),
        flush=True,
    )


def _compare(args: argparse.Namespace) -> None:
    root = (args.container / args.dataset).resolve()
    if args.report.resolve().is_relative_to(root):
        raise ValueError("--report must be outside the input dataset")
    dataset = BallDataset(root, args.dataset)
    receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    old = BallFrameStore(args.legacy.resolve())
    report = {
        "dataset": args.dataset,
        "dataset_digest": dataset.digest,
        "files": dataset.file_count,
        "legacy": compare_legacy(old, dataset, receipt, workers=args.workers),
    }
    if args.dataset == "meiji":
        report["meiji_4cam"] = compare_match(args.match, dataset, receipt)
    _report(args.report, report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="operation", required=True)
    migrate = subcommands.add_parser(
        "migrate", help="Write one complete source dataset"
    )
    migrate.add_argument("--web-local", type=Path)
    migrate.add_argument("--web-distribution", type=Path)
    migrate.add_argument("--tracknet-archive", type=Path)
    migrate.add_argument("--tracknet-drive", type=Path)
    migrate.add_argument("--meiji-archive", type=Path)
    migrate.set_defaults(run=_migrate)
    compare = subcommands.add_parser(
        "compare", help="Compare every legacy frame and the Meiji 4cam inputs"
    )
    compare.add_argument("--receipt", required=True, type=Path)
    compare.set_defaults(run=_compare)
    for command in (migrate, compare):
        command.add_argument(
            "--dataset", choices=("web", "tracknet", "meiji"), required=True
        )
        command.add_argument("--legacy", type=Path, required=True)
        command.add_argument("--container", type=Path, required=True)
        command.add_argument("--match", type=Path)
        command.add_argument("--report", type=Path, required=True)
        command.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    required = {
        "web": ("web_local", "web_distribution"),
        "tracknet": ("tracknet_archive", "tracknet_drive"),
        "meiji": ("meiji_archive", "match"),
    }
    fields = (
        required[args.dataset]
        if args.operation == "migrate"
        else (("match",) if args.dataset == "meiji" else ())
    )
    for field in fields:
        if getattr(args, field) is None:
            parser.error(f"--{field.replace('_', '-')} is required for {args.dataset}")
    if args.workers < 1:
        parser.error("--workers must be positive")
    declarations = {
        name: getattr(args, name)
        for name in ("container", "legacy", "receipt", "report", *_SOURCE_DIRECTORIES)
        if getattr(args, name, None) is not None
    }
    if not all(path.is_absolute() for path in declarations.values()):
        parser.error("dataset and receipt paths must be absolute")
    if (
        args.report.exists()
        or args.report.is_symlink()
        or not args.report.parent.is_dir()
    ):
        parser.error("--report must name a new file in an existing directory")
    container = args.container.resolve()
    try:
        paths = PATH_BOUNDARY.validate(
            declarations,
            resolver=PathResolver(
                RuntimePathRoots(
                    project_root=container,
                    data_root=container,
                    checkpoint_root=container,
                    artifact_root=container,
                    output_root=args.report.parent.resolve(),
                    cache_root=container,
                    external_asset_root=container,
                )
            ),
            independent_artifact_inputs=True,
        )
    except PathContractError as error:
        parser.error(str(error))
    for name in paths:
        setattr(args, name, paths.declared(name).path)
    args.run(args)


if __name__ == "__main__":
    main()
