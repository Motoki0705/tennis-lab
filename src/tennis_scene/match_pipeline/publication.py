"""Publish the active match files without changing the resumable work tree."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_manifest import (
    generate_match_manifest,
    read_match_inventory,
    register_point_review,
    verify_match_manifest,
)
from src.tennis_scene.pipeline.provenance.video_artifact import validate_digest
from src.tennis_scene.pipeline.storage.scene_index import (
    assert_current_component_lineage,
    scene_export_files,
)
from src.tennis_scene.pipeline.storage.scene_pointers import stable_scene_pointers
from src.tennis_scene.pipeline.video_court.diagnostics import (
    DriftReference,
    load_video_drift,
)
from src.tennis_scene.pipeline.video_court.store import VideoCourtStore
from src.tennis_scene.player_identity.export import (
    GALLERY_FILE,
    LINKS_FILE,
    REGISTRY_FILE,
)
from src.utils.io import sync_directory

from .progress import StageResult


def _physical_files(layout: MatchLayout) -> set[Path]:
    files = set()
    for path in layout.root.rglob("*"):
        name = layout.relative(path)
        if path.is_symlink():
            raise ValueError(f"Match publication requires physical files: {name}")
        if path.is_file():
            files.add(path)
        elif not path.is_dir():
            raise ValueError(f"Match publication requires regular files: {name}")
    return files


def _scene_files(root: Path) -> tuple[set[Path], str | None]:
    """Name the files of the active scene. The new manifest compares their checksums."""
    index_path, marker_path = root / "scene.json", root / "annotation.json"
    with stable_scene_pointers(root):
        index = json.loads(index_path.read_bytes())
        marker = json.loads(marker_path.read_bytes())
        archive, _ = scene_export_files(index, root)["scene"]
        config = root / marker["pipeline_config"]
        if (
            not config.is_relative_to(root / "configs")
            or config.resolve() != config
            or marker["scene_result"] != archive.relative_to(root).as_posix()
        ):
            raise ValueError("The published scene and completion marker disagree")
        files = {
            index_path,
            marker_path,
            config,
            archive,
            archive.with_suffix(".metadata.json"),
        }
        assert_current_component_lineage(
            index, root, index["artifacts"], retained_files=files
        )
    return files, marker.get("player_identity_links_sha256")


def _court_files(layout: MatchLayout) -> set[Path]:
    pointer = json.loads((layout.shared_scene_dir / "court.json").read_bytes())
    court = VideoCourtStore(layout.court_store).load(pointer["court"])
    drift = load_video_drift(
        court, DriftReference(layout.court_drift_store, pointer["drift"])
    )
    return {
        *(
            layout.court_store / "objects" / f"{digest}.json"
            for digest in (court.digest, *court.manifest["cameras"].values())
        ),
        *(
            layout.court_drift_store / "objects" / f"{digest}.json"
            for digest in (
                drift.drift.digest,
                *drift.drift_manifest["cameras"].values(),
            )
        ),
    }


def _publication_files(layout: MatchLayout) -> set[Path]:
    files = _physical_files(layout)
    retained = set()
    intermediate = {
        layout.court_side_store,
        layout.court_store,
        layout.court_drift_store,
        layout.player_identity_store,
    }
    links = set()
    for name in layout.clip_names():
        root = layout.clip_scene_dir(name)
        intermediate.add(root)
        scene, digest = _scene_files(root)
        retained.update(scene)
        links.add(digest)
    if len(links) != 1:
        raise ValueError("Match clips must share one identity sidecar generation")
    digest = next(iter(links))
    if digest is not None:
        directory = layout.player_identity_store / validate_digest(digest)
        retained.update(
            directory / name for name in (LINKS_FILE, REGISTRY_FILE, GALLERY_FILE)
        )
    retained.update(_court_files(layout))
    if retained - files:
        raise ValueError("Published match references a missing file")
    retained.update(
        path
        for path in files
        if not any(path.is_relative_to(root) for root in intermediate)
    )
    if any(path.name.endswith(".lock") for path in retained):
        raise ValueError("A runtime lock is outside the generated scene stores")
    return retained


def verify_published_match(layout: MatchLayout) -> dict[str, Any]:
    summary: dict[str, Any] = verify_match_manifest(layout.root)
    inventory = read_match_inventory(
        layout.root, manifest_sha256=summary["manifest_sha256"]
    )
    physical = {layout.relative(path) for path in _physical_files(layout)}
    if physical != set(inventory.checksums) | {"SHA256SUMS"}:
        raise ValueError("Published match contains files outside its inventory")
    return summary


def resume_published_match(
    layout: MatchLayout,
    receipt: dict[str, Any],
    parent: Path,
    *,
    register_review: bool,
) -> dict[str, Any]:
    """Verify a finished reconstruction against its publication receipt."""
    manifest, sums = (
        receipt["files"][path.relative_to(parent).as_posix()]
        for path in (layout.manifest_json, layout.checksums)
    )
    inventory = read_match_inventory(layout.root, manifest_sha256=manifest)
    immutable = receipt["details"].get("reconstruction_checksums_sha256")
    if (immutable is None and inventory.checksums_sha256 != sums) or (
        immutable is not None and inventory.reconstruction_checksums_sha256 != immutable
    ):
        raise ValueError(
            "Published match inputs other than the point outcome review have changed"
        )
    if register_review:
        register_point_review(inventory)
    return verify_published_match(layout)


def publish_match(
    source: MatchLayout, output: MatchLayout, workspace: Path
) -> StageResult:
    files = _publication_files(source)
    paths = {source.relative(path): path for path in files}
    if output.root.exists() and any(output.root.iterdir()):
        # A crash after the atomic rename can leave the final stage in progress.
        summary = verify_published_match(output)
        inventory = read_match_inventory(
            output.root, manifest_sha256=summary["manifest_sha256"]
        )
        if set(inventory.checksums) != {*paths, "manifest.json"} or any(
            not source_path.samefile(output.root / name)
            for name, source_path in paths.items()
            if source_path != source.point_outcome_review_json
        ):
            raise ValueError("Existing publication does not belong to this match build")
    else:
        with TemporaryDirectory(prefix=".publish-", dir=workspace) as temporary:
            destination = Path(temporary) / output.match_id
            for name, path in paths.items():
                target = destination / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.hardlink_to(path)
            summary = generate_match_manifest(destination)
            inventory = read_match_inventory(
                destination, manifest_sha256=summary["manifest_sha256"]
            )
            if set(inventory.checksums) != {*paths, "manifest.json"}:
                raise ValueError("Match inventory does not cover the publication files")
            destination.replace(output.root)
            sync_directory(output.root.parent)
    return StageResult(
        (output.manifest_json, output.checksums),
        {
            **summary,
            "reconstruction_checksums_sha256": inventory.reconstruction_checksums_sha256,
        },
    )
