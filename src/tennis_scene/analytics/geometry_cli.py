"""CLI options and orchestration for pinned geometry extraction."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

from src.tennis_scene.analytics.export import write_json
from src.tennis_scene.match_manifest import read_match_inventory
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
    name="tennis_scene.analytics.geometry",
    fields=(
        BoundaryPathField(
            "match_directory",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "profile_overrides",
            PathRole.EXTERNAL_ASSET,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
            must_exist=True,
        ),
    ),
)


def add_geometry_arguments(
    parser: argparse.ArgumentParser,
    positive_int: Callable[[str], int],
) -> None:
    parser.add_argument("--match-directory", type=Path, required=True)
    parser.add_argument(
        "--manifest-sha256", help="expected match manifest SHA-256"
    )
    parser.add_argument(
        "--profile",
        help="standard profile key (defaults to the match's sport)",
    )
    parser.add_argument(
        "--profile-overrides",
        type=Path,
        help="JSON parameters for a measured/custom profile",
    )
    parser.add_argument(
        "--ingest-run",
        type=positive_int,
        help="write geometry against this existing ingest run",
    )
    parser.add_argument(
        "--owner-team", type=positive_int, help="owner of the existing ingest run"
    )


def run_geometry_command(args: argparse.Namespace) -> None:
    from src.tennis_scene.analytics.db.connection import analytics_engine
    from src.tennis_scene.analytics.db.geometry import store_geometry
    from src.tennis_scene.analytics.geometry import extract_geometry
    from src.tennis_scene.analytics.geometry_inputs import (
        audit_geometry,
        read_native_geometry,
    )
    from src.tennis_scene.analytics.identity.benchmark import IdentityBenchmark
    from src.tennis_scene.analytics.profiles import resolve_profile

    if (args.ingest_run is None) != (args.owner_team is None):
        raise ValueError("--ingest-run and --owner-team must be supplied together")
    match_directory = args.match_directory.expanduser().resolve()
    override_path = (
        args.profile_overrides.expanduser().resolve()
        if args.profile_overrides is not None
        else None
    )
    roots = RuntimePathRoots(
        project_root=PROJECT_ROOT,
        data_root=match_directory,
        checkpoint_root=PROJECT_ROOT,
        artifact_root=PROJECT_ROOT,
        output_root=PROJECT_ROOT,
        cache_root=PROJECT_ROOT,
        external_asset_root=PROJECT_ROOT
        if override_path is None
        else override_path.parent,
    )
    inputs = {"match_directory": match_directory}
    if override_path is not None:
        inputs["profile_overrides"] = override_path
    paths = PATH_BOUNDARY.validate(inputs, resolver=PathResolver(roots))
    overrides = None
    if override_path is not None:
        overrides = json.loads(
            paths.declared("profile_overrides").path.read_text(encoding="utf-8")
        )
        if not isinstance(overrides, dict):
            raise ValueError("Profile overrides must be a JSON object")
    inventory = read_match_inventory(
        paths.declared("match_directory").path, manifest_sha256=args.manifest_sha256
    )
    manifest_sha256 = inventory.manifest_sha256
    profile = (
        resolve_profile(
            dataset_id=inventory.layout.match_id,
            sport_type=inventory.read_json(inventory.layout.match_json)["rules"]["type"],
            profile_key=args.profile,
            overrides=overrides,
        )
        if args.ingest_run is None or args.profile is not None
        else None
    )
    if args.ingest_run is None:
        assert profile is not None
        match = IdentityBenchmark.load(inventory.layout.root, manifest_sha256)
        clips = tuple(read_native_geometry(clip) for clip in match.clips.values())
        results = {
            clip.clip_id: extract_geometry(
                clip.trajectory,
                clip.events,
                profile=profile,
                match_format=clip.match_format,
            )
            for clip in clips
        }
    else:
        engine = analytics_engine()
        try:
            with engine.begin() as connection:
                clips, results = store_geometry(
                    connection,
                    paths.declared("match_directory").path,
                    owner_team_id=args.owner_team,
                    ingest_run_id=args.ingest_run,
                    manifest_sha256=manifest_sha256,
                    profile=profile,
                    overrides=overrides if profile is None else None,
                )
        finally:
            engine.dispose()
    write_json(
        sys.stdout,
        audit_geometry(
            [clip for clip in clips if clip.clip_id in results],
            results,
            manifest_sha256=manifest_sha256,
            ingest_run_id=args.ingest_run,
        ),
    )
