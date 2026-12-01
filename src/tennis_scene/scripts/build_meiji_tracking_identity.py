"""Regenerate CPU tracking and identity documents for the frozen Meiji clips."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from src.tennis_scene.player_identity.export import LINKS_FILE, REGISTRY_FILE
from src.tennis_scene.player_identity.meiji_benchmark import GROUND_TRUTH_PATH
from src.tennis_scene.player_identity.meiji_tracking_identity import (
    build_tracking_annotations,
    build_tracking_auto_links,
)
from src.tennis_scene.player_identity.meiji_tracking_inputs import (
    AUTO_LINK_INPUTS_FILE,
    COMPARISON_FILE,
    load_meiji_tracking_clips,
    read_tracking_manifest,
    regenerate_tracking,
    separate_identity_output,
    tracking_manifest,
)
from src.tennis_scene.player_identity.sidecars import load_player_identity_sidecars
from src.tennis_scene.player_identity.tracking_evaluation import (
    compare_tracking_sidecars,
)
from src.tennis_scene.player_identity.visual_review import VisualReviewInput
from src.utils.checksum import dual_sha256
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

TRACKING_MANIFEST_FILE = "tracking_manifest.json"
PATH_BOUNDARY = NonHydraPathBoundary(
    name="tennis_scene.meiji_tracking_identity",
    fields=(
        BoundaryPathField(
            "output",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.DIRECTORY,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "v4",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "v5",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "observations",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "candidates",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "tracking",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "old_tracking",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "source_gt",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "visual_review",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "review_bundle",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "release_manifest",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "annotation",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "auto",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "historical_run",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
    ),
)


def _compare(
    annotation: Path,
    auto: Path,
    historical_run: Path,
    output: Path,
    *,
    annotation_sha256: str,
    visual_review_sha256: str,
) -> None:
    registry, links = auto / REGISTRY_FILE, auto / LINKS_FILE
    registry_sha, links_sha = dual_sha256(registry), dual_sha256(links)
    sidecars = load_player_identity_sidecars(
        registry, links, registry_sha256=registry_sha, links_sha256=links_sha
    )
    report = compare_tracking_sidecars(
        annotation,
        sidecars,
        auto / AUTO_LINK_INPUTS_FILE,
        historical_run,
        annotation_sha256=annotation_sha256,
        visual_review_sha256=visual_review_sha256,
    )
    output_path = output / COMPARISON_FILE
    write_json_atomic(
        output_path,
        {
            **report,
            "annotation_file_sha256": annotation_sha256,
            "auto_links_sha256": links_sha,
        },
    )
    print(
        json.dumps(
            {
                "comparison_sha256": dual_sha256(output_path),
                "all_clips": report["all_clips"],
            },
            sort_keys=True,
        )
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="phase", required=True)
    track = subparsers.add_parser("track", help="Regenerate the 69 T2 tracking stores")
    annotate = subparsers.add_parser(
        "annotate", help="Transfer the pinned independent GT to T2"
    )
    link = subparsers.add_parser(
        "link", help="Run production match_default with cached CLIP-ReID"
    )
    compare = subparsers.add_parser(
        "compare", help="Evaluate T2 auto-links and compare with #2746"
    )
    for phase in (link, compare):
        phase.add_argument("--annotation", required=True, type=Path)
        phase.add_argument("--annotation-sha256", required=True)
    for phase in (annotate, link, compare):
        phase.add_argument("--visual-review-sha256", required=True)
    compare.add_argument("--auto", required=True, type=Path)
    compare.add_argument(
        "--historical-run", type=Path, default=GROUND_TRUTH_PATH.parent
    )
    compare.add_argument("--output", required=True, type=Path)
    for phase in (track, annotate, link):
        phase.add_argument("--v5", required=True, type=Path)
        phase.add_argument("--observations", required=True, type=Path)
        phase.add_argument("--output", required=True, type=Path)
    track.add_argument("--candidates", required=True, type=Path)
    for phase in (annotate, link):
        phase.add_argument("--tracking", required=True, type=Path)
    link_binding = link.add_mutually_exclusive_group(required=True)
    link_binding.add_argument(
        "--base-manifest-sha256", help="Bind sidecars to the final release manifest"
    )
    link.add_argument("--release-manifest", type=Path)
    link_binding.add_argument(
        "--staging",
        action="store_true",
        help="Bind sidecars to the tracking digest for local comparison",
    )
    annotate.add_argument("--v4", required=True, type=Path)
    annotate.add_argument("--old-tracking", required=True, type=Path)
    annotate.add_argument("--source-gt", type=Path, default=GROUND_TRUTH_PATH)
    annotate.add_argument("--visual-review", required=True, type=Path)
    annotate.add_argument("--review-bundle", required=True, type=Path)
    annotate.add_argument("--review-bundle-sha256", required=True)
    args = parser.parse_args(argv)
    if args.phase == "link" and (args.release_manifest is None) != args.staging:
        parser.error(
            "Release binding requires --release-manifest and --base-manifest-sha256"
        )
    requested = {
        name: value.expanduser().resolve()
        for name, value in vars(args).items()
        if isinstance(value, Path)
    }
    roots = RuntimePathRoots(
        project_root=PROJECT_ROOT,
        data_root=PROJECT_ROOT,
        checkpoint_root=PROJECT_ROOT,
        artifact_root=PROJECT_ROOT,
        output_root=requested["output"],
        cache_root=PROJECT_ROOT,
        external_asset_root=PROJECT_ROOT,
    )
    validated = PATH_BOUNDARY.validate(
        requested, resolver=PathResolver(roots), independent_artifact_inputs=True
    )
    paths = {entry.field.name: entry.path for entry in validated.entries}
    output = separate_identity_output(
        paths["output"],
        *(
            entry.path
            for entry in validated.entries
            if entry.field.direction is PathDirection.INPUT
        ),
    )

    if args.phase == "compare":
        _compare(
            paths["annotation"],
            paths["auto"],
            paths["historical_run"],
            output,
            annotation_sha256=args.annotation_sha256,
            visual_review_sha256=args.visual_review_sha256,
        )
        return

    clips = load_meiji_tracking_clips(paths["v5"], paths["observations"])
    if args.phase == "track":
        refs = regenerate_tracking(clips, paths["candidates"], output)
        manifest = tracking_manifest(refs)
        write_json_atomic(output / TRACKING_MANIFEST_FILE, manifest)
        print(manifest["tracking_sha256"])
        return

    tracking = paths["tracking"]
    refs = read_tracking_manifest(tracking / TRACKING_MANIFEST_FILE)
    if args.phase == "link":
        auto = build_tracking_auto_links(
            clips,
            tracking,
            refs,
            annotation=paths["annotation"],
            annotation_sha256=args.annotation_sha256,
            visual_review_sha256=args.visual_review_sha256,
        )
        digests = auto.write(
            output,
            base_manifest_sha256=(
                auto.inputs["tracking_sha256"]
                if args.staging
                else args.base_manifest_sha256
            ),
            release_manifest=paths.get("release_manifest"),
        )
        print(
            json.dumps(
                {
                    **asdict(digests),
                    "tracking_sha256": auto.inputs["tracking_sha256"],
                },
                sort_keys=True,
            )
        )
        return

    annotations = build_tracking_annotations(
        clips,
        tracking,
        refs,
        v4=paths["v4"],
        v5=paths["v5"],
        old_tracking=paths["old_tracking"],
        source_gt=paths["source_gt"],
        visual_review=VisualReviewInput(
            paths["visual_review"],
            args.visual_review_sha256,
            paths["review_bundle"],
            args.review_bundle_sha256,
        ),
    )
    annotation_digests = annotations.write(output)
    summary = {
        name: value
        for name, value in annotations.audit["summary"].items()
        if name != "non_accepted_tracks"
    }
    print(
        json.dumps(
            {
                **summary,
                "tracking_sha256": annotations.document["tracking_sha256"],
                **annotation_digests,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
