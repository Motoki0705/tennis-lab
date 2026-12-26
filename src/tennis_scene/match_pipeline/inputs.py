"""Snapshot human edits and generate synchronized media in a separate match."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from src.tasks.court_detection.geometry.video_shared.fit import SharedPaintConfig
from src.tennis_scene.evaluation.match import EvaluationSplits, MatchEvaluationSplits
from src.tennis_scene.human_annotation.export import (
    ClipExportPlan,
    ExportSettings,
    plan_clip_export,
    publish_export,
    verify_existing_export,
)
from src.tennis_scene.human_annotation.project import HumanAnnotationProject
from src.tennis_scene.human_annotation.storage import (
    load_annotation,
    save_annotation,
)
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.pipeline.frame_sampling import full_frame_grid
from src.utils.checksum import dual_sha256, hash_files
from src.utils.io import sync_directory, write_json_atomic
from src.utils.video import probe_video_info

from .clip_encoder import ClipEncoder
from .progress import StageResult


def missing_human_inputs(layout: MatchLayout, selected: list[str] | None) -> str | None:
    """Identify edits the operator still needs to supply for match statistics."""
    missing = [
        layout.relative(path) for path in layout.annotation_files if not path.is_file()
    ]
    if missing:
        return "Human input files are missing: " + ", ".join(missing)
    project, _ = load_annotation(layout)
    return missing_project_edits(project, selected)


def missing_project_edits(
    project: HumanAnnotationProject, selected: list[str] | None
) -> str | None:
    if not project.clips:
        return "No point boundaries have been saved"
    if project.match is None:
        return "Match scoring settings have not been saved"
    unscored = [
        clip.clip_key
        for clip in project.clips
        if (selected is None or clip.clip_key in selected)
        and (clip.score is None or clip.score.status == "auto")
    ]
    if unscored:
        return "Human scores are missing for: " + ", ".join(unscored)
    return None


def input_snapshot(
    layout: MatchLayout, selected: list[str] | None
) -> tuple[HumanAnnotationProject, dict[str, str]]:
    project, annotation_digest = load_annotation(layout)
    paths = tuple(source.path for source in project.sources)
    if layout.discover_camera_paths() != paths or not 3 <= len(paths) <= 5:
        raise ValueError(
            "Reconstruction requires 3–5 registered cameras in camera order"
        )
    by_key = {clip.clip_key: clip for clip in project.clips}
    keys = list(by_key) if selected is None else selected
    if not keys or len(set(keys)) != len(keys) or set(keys) - by_key.keys():
        raise ValueError("Select distinct registered clip names")
    minimum = SharedPaintConfig().min_clips_per_line
    if len(keys) < minimum:
        raise ValueError(f"Shared court fitting requires at least {minimum} clips")
    project = replace(
        project, clips=[clip for clip in project.clips if clip.clip_key in keys]
    )
    raw = tuple(
        p for p in sorted(layout.raw_dir.rglob("*")) if not p.is_dir() or p.is_symlink()
    )
    # The calibration decides what the clips show, so it is an input like the videos.
    calibration = layout.camera_calibration_json
    optional = (calibration,) if calibration.exists() else ()
    inputs = {
        path: layout.relative(path)
        for path in (*layout.annotation_files, *optional, *raw)
    }
    for path, relative in inputs.items():
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Match input must be a regular file: {relative}")
    digests = hash_files(inputs)
    files = {relative: digests[path] for path, relative in inputs.items()}
    if load_annotation(layout)[1] != annotation_digest:
        raise ValueError("Human annotations changed during match registration")
    return project, files


def copy_verified(
    path: Path, destination: Path, digest: str, output: MatchLayout
) -> None:
    """Copy one file of a match and require its registered checksum."""
    relative = output.relative(destination)
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".copy-", dir=output.root.parent) as staging:
            temporary = Path(staging) / destination.name
            shutil.copyfile(path, temporary)
            if hash_files([temporary])[temporary] != digest:
                raise ValueError(
                    f"Match file differs from its registered checksum: {relative}"
                )
            with temporary.open("rb") as stream:
                os.fsync(stream.fileno())
            temporary.replace(destination)
            sync_directory(destination.parent)
    elif hash_files([destination])[destination] != digest:
        raise ValueError(f"Copied match input changed: {relative}")


def prepare_inputs(
    source: MatchLayout,
    output: MatchLayout,
    project: HumanAnnotationProject,
    files: dict[str, str],
) -> StageResult:
    calibration = output.relative(output.camera_calibration_json)
    copied = {
        output.root / relative: digest
        for relative, digest in files.items()
        if relative.startswith("raw/") or relative == calibration
    }

    def copy(destination: Path) -> None:
        original = source.root / output.relative(destination)
        copy_verified(original, destination, copied[destination], output)

    with ThreadPoolExecutor(4) as threads:
        list(threads.map(copy, copied))

    remapped = replace(
        project,
        sources=[
            replace(camera, path=output.raw_video(camera.camera_id))
            for camera in project.sources
        ],
    )
    save_annotation(output, remapped, reuse_identical=True)
    # An empty review supplies the normal AI-first reader contract.
    # Its subsequent edits are independent of the reproduction ledger.
    review = output.point_outcome_review_json
    if not review.exists():
        write_json_atomic(
            review,
            {
                "schema_version": 1,
                "created_by": "human",
                "match_id": output.match_id,
                "rounds": [],
            },
        )
    output.evaluation_dir.mkdir(exist_ok=True)
    # A rebuild carries the splits and the review of the published match over first.
    if not output.evaluation_splits_json.exists():
        splits = MatchEvaluationSplits(
            schema_version=1,
            match_id=output.match_id,
            splits=EvaluationSplits(
                train=[], val=[], test=[clip.clip_key for clip in project.clips]
            ),
        )
        write_json_atomic(output.evaluation_splits_json, splits.model_dump(mode="json"))
    return StageResult(
        (*output.annotation_files, output.evaluation_splits_json, *copied),
        digests=copied,
    )


def media_plans(
    layout: MatchLayout, settings: ExportSettings
) -> tuple[ClipExportPlan, ...]:
    project, _ = load_annotation(layout)
    videos = tuple(probe_video_info(camera.path) for camera in project.sources)
    return tuple(
        plan_clip_export(project, videos, clip, settings) for clip in project.clips
    )


def require_sampled_lengths(plans: Sequence[ClipExportPlan], max_frames: int) -> None:
    """Name every clip that a later stage would refuse, before any work on the clips."""
    too_long = {
        plan.clip_name: (sampled, plan)
        for plan in plans
        if (sampled := len(full_frame_grid(plan.num_frames, plan.fps))) > max_frames
    }
    if not too_long:
        return
    clips = ", ".join(
        f"{name} has {sampled} ({plan.num_frames} frames, {plan.num_frames / plan.fps:.1f} s)"
        for name, (sampled, plan) in too_long.items()
    )
    longest = max(sampled for sampled, _ in too_long.values())
    raise ValueError(
        f"A clip may have {max_frames} sampled frames (~30 fps), but {clips}. "
        f"Allow them with --max-sampled-frames {longest} or more"
    )


def export_media(
    plan: ClipExportPlan,
    settings: ExportSettings,
    workspace: Path,
    encode: ClipEncoder,
) -> StageResult:
    # Publish the export receipt before the rename to identify completed media on retry.
    pin = workspace / f"{plan.clip_name}.json"
    destination = plan.layout.clip_dir(plan.clip_name)
    media: dict[str, str]
    if verify_existing_export(plan, settings):
        if not pin.is_file():
            raise ValueError(
                f"{plan.clip_name}: existing export lacks its build receipt"
            )
        media = json.loads(pin.read_text())
        if any(
            dual_sha256(destination / name) != digest for name, digest in media.items()
        ):
            raise ValueError(f"{plan.clip_name}: existing clip media changed")
    else:
        with TemporaryDirectory(prefix=".clip-", dir=workspace) as staging:
            directory = Path(staging)
            encode(plan, directory, crf=settings.crf)
            media = {
                path.relative_to(directory).as_posix(): dual_sha256(path)
                for path in sorted(directory.rglob("*"))
                if path.is_file()
            }
            write_json_atomic(pin, media)
            publish_export(directory, plan, overwrite=False)
    return StageResult(
        (
            pin,
            plan.layout.clip_json(plan.clip_name),
            *(
                plan.layout.clip_video(plan.clip_name, camera.camera_id)
                for camera in plan.cameras
            ),
        ),
        digests={destination / name: digest for name, digest in media.items()},
    )
