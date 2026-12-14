"""Validate the player tracks, coverage and review status of a prepared clip."""

from __future__ import annotations

from .contracts import (
    ClipManifest,
    PlayerAnnotation,
    ValidationReport,
    annotation_clip_id,
)


def validate_annotation(
    annotation: PlayerAnnotation, manifest: ClipManifest
) -> ValidationReport:
    errors: list[str] = []
    issues = list(annotation.issues)
    count = len(manifest.frames)
    if (
        annotation.clip_id != annotation_clip_id(manifest)
        or annotation.width != manifest.width
        or annotation.height != manifest.height
        or annotation.frame_count != count
    ):
        errors.append("annotation clip identity/dimensions/frame count mismatch")
    if [frame.frame_index for frame in annotation.frames] != list(range(count)):
        errors.append(
            "annotation frames must exactly match all ordered clip frames, including context (no gaps or duplicates)"
        )
    reviewed = 0
    for frame in annotation.frames:
        index = frame.frame_index
        label = f"frame {index}"
        if not 0 <= index < count:
            errors.append(f"{label}: outside clip")
            continue
        if frame.reviewed:
            reviewed += 1
        else:
            issues.append(f"{label}: not fully reviewed")
        if frame.notes:
            issues.append(f"{label}: {frame.notes}")
        ids = [player.track_id for player in frame.players]
        if len(ids) != len(set(ids)):
            errors.append(f"{label}: duplicate player track ID")
        for player in frame.players:
            if player.bbox_xyxy is None:
                issues.append(
                    f"{label} player {player.track_id}: unresolved full-body bbox"
                )
                continue
            x1, y1, x2, y2 = player.bbox_xyxy
            if (
                not (0 <= x1 < x2 <= manifest.width and 0 <= y1 < y2 <= manifest.height)
                and not player.truncated
            ):
                errors.append(
                    f"{label}: amodal bbox outside image must be marked truncated"
                )
    if annotation.status == "completed" and issues:
        errors.append("completed annotation contains unreviewed or unresolved work")
    if annotation.status == "partial" and not issues:
        errors.append(
            "partial annotation requires an explanation in issues or frame notes"
        )
    return ValidationReport(
        status="failed" if errors else "partial" if issues else "completed",
        reviewed_frames=reviewed,
        target_frames=count,
        errors=errors,
        issues=issues,
    )
