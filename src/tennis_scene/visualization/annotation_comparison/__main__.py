"""Compare named match annotations on synchronized clip videos."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import cv2

from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.match_layout import MatchLayout
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    RuntimePathRoots,
)
from src.utils.io import write_json_atomic
from src.utils.paths import PROJECT_ROOT

from . import clip_report, load_annotations
from .render import encode_camera

PATH_BOUNDARY = NonHydraPathBoundary(
    name="tennis_scene.annotation_comparison",
    fields=(
        BoundaryPathField(
            "media_match",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "source_matches",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
            many=True,
        ),
        BoundaryPathField(
            "output", PathRole.OUTPUT, PathDirection.OUTPUT, PathKind.DIRECTORY
        ),
    ),
)


def _source_arg(value: str) -> tuple[str, Path]:
    name, separator, directory = value.partition("=")
    if (
        not separator
        or not directory
        or not name.strip()
        or not name.isascii()
        or not name.isprintable()
    ):
        raise argparse.ArgumentTypeError(
            "expected NAME=MATCH_DIRECTORY with a printable ASCII name"
        )
    return name.strip(), Path(directory).expanduser().resolve()


def _build_comparison(
    media: MatchLayout,
    sources: Sequence[tuple[str, MatchLayout]],
    output: Path,
    *,
    clips: Sequence[str] = (),
    cameras: Sequence[str] = (),
    report_only: bool = False,
) -> Path:
    names = tuple(name for name, _ in sources)
    if not names or len(set(names)) != len(names):
        raise ValueError("Supply at least one annotation source with a unique name")
    if (
        output.exists()
        or output.is_symlink()
        or any(
            output.resolve().is_relative_to(layout.root.resolve())
            for layout in (media, *(layout for _, layout in sources))
        )
    ):
        raise ValueError(
            "Choose a new output directory outside the input match directories"
        )
    registered = media.clip_names()
    selected = tuple(clips) or registered
    if (
        not selected
        or len(set(selected)) != len(selected)
        or not set(selected) <= set(registered)
    ):
        raise ValueError("Select distinct registered media clips")

    reports: dict[str, Any] = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        dir=output.parent, prefix=".annotation-comparison-"
    ) as temporary:
        stage = Path(temporary) / output.name
        stage.mkdir()
        for name in selected:
            clip = ClipManifest.load(media.clip_dir(name))
            views = tuple(cameras) or clip.camera_ids
            if len(set(views)) != len(views) or not set(views) <= set(clip.camera_ids):
                raise ValueError(f"{name}: select distinct registered cameras")
            annotations = load_annotations(clip, sources)
            report = clip_report(clip, annotations, views)
            reports[name] = report
            if report_only:
                continue
            (stage / name).mkdir()
            for camera in views:
                relative = Path(name) / f"{camera}.mp4"
                video = encode_camera(clip, camera, annotations, stage / relative)
                report["cameras"][camera]["video"] = {
                    "path": relative.as_posix(),
                    **video,
                }
                print(
                    f"{name}/{camera}: {video['num_frames']} frames, {video['size_bytes']} bytes",
                    flush=True,
                )
        write_json_atomic(
            stage / "comparison.json",
            {"schema_version": 1, "sources": names, "clips": reports},
        )
        stage.rename(output)
    return output / "comparison.json"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--media-match",
        required=True,
        type=Path,
        help="Match supplying the source videos",
    )
    parser.add_argument(
        "--source",
        required=True,
        action="append",
        type=_source_arg,
        metavar="NAME=MATCH_DIRECTORY",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="New directory under the checkout's outputs/ for the report and MP4 files",
    )
    parser.add_argument(
        "--clip",
        action="append",
        default=[],
        help="Clip key, repeatable (default: all)",
    )
    parser.add_argument(
        "--camera",
        action="append",
        default=[],
        help="Camera ID, repeatable (default: all)",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Generate the JSON comparison without encoding videos",
    )
    args = parser.parse_args(argv)
    output = args.output.expanduser().absolute()
    source_matches = tuple(dict.fromkeys(path for _, path in args.source))
    roots = RuntimePathRoots(
        project_root=PROJECT_ROOT,
        data_root=PROJECT_ROOT,
        artifact_root=PROJECT_ROOT,
        output_root=(PROJECT_ROOT / "outputs").resolve(),
        checkpoint_root=PROJECT_ROOT,
        cache_root=PROJECT_ROOT,
        external_asset_root=PROJECT_ROOT,
    )
    try:
        paths = PATH_BOUNDARY.validate(
            {
                "media_match": args.media_match.expanduser().resolve(),
                "source_matches": source_matches,
                "output": output,
            },
            resolver=PathResolver(roots),
            independent_artifact_inputs=True,
        )
        layouts = {
            original: MatchLayout(resolved.path)
            for original, resolved in zip(
                source_matches, paths.declared_many("source_matches"), strict=True
            )
        }
        cv2.setNumThreads(2)
        report = _build_comparison(
            MatchLayout(paths.declared("media_match").path),
            [(name, layouts[path]) for name, path in args.source],
            paths.declared("output").path,
            clips=args.clip,
            cameras=args.camera,
            report_only=args.report_only,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(args.output / report.name)


if __name__ == "__main__":
    main()
