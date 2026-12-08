"""Run the event rules on the adopted scenes of a reconstructed match."""

from __future__ import annotations

import argparse
import subprocess
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from src.tennis_scene.archive import load_scene_result
from src.tennis_scene.ball_events import detect_scene_events
from src.tennis_scene.ball_events.rules import (
    DEFAULT_THRESHOLDS,
    EVENT_KINDS,
    BallEvent,
    RuleThresholds,
)
from src.tennis_scene.match_manifest import read_match_inventory
from src.utils.checksum import FileIntegrityError
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    RuntimePathRoots,
)
from src.utils.configuration.output_layout import new_run_id, task_output_path
from src.utils.io import write_json_atomic
from src.utils.paths import PROJECT_ROOT

PATH_BOUNDARY = NonHydraPathBoundary(
    name="tennis_scene.rule_ball_events",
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
            "output_root",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.DIRECTORY,
            allow_role_root=True,
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class _Clip:
    clip_id: str
    frames: int
    fps: float
    scene_path: Path
    scene_sha256: str


def _selected(inputs: Path, manifest_sha256: str, clip_ids: list[str] | None) -> tuple[str, list[_Clip]]:
    inventory = read_match_inventory(inputs, manifest_sha256=manifest_sha256)
    selected = list(inventory.clips) if clip_ids is None else clip_ids
    if len(set(selected)) != len(selected) or not set(selected) <= inventory.clips.keys():
        raise ValueError("Unknown or duplicate match clip IDs")
    clips = []
    for clip_id in selected:
        clip = inventory.clip_manifest(clip_id)
        scene = inventory.clips[clip_id]["scene"]
        clips.append(_Clip(
            clip_id, clip.num_frames, clip.fps,
            inventory.layout.root / scene["path"], scene["sha256"],
        ))
    return inventory.layout.match_id, clips


def _predict(clip: _Clip, thresholds: RuleThresholds) -> tuple[list[BallEvent], int]:
    if sha256(clip.scene_path.read_bytes()).hexdigest() != clip.scene_sha256:
        raise ValueError("Scene index SHA-256 mismatch")
    scene = load_scene_result(clip.scene_path)
    if (scene.num_frames, scene.fps) != (clip.frames, clip.fps):
        raise ValueError("Scene timeline disagrees with match clip metadata")
    events = detect_scene_events(scene, thresholds=thresholds)
    valid_frames = int(np.count_nonzero(scene.ball_3d_valid))
    if valid_frames < 3:
        raise ValueError(
            f"At least three valid ball frames are required, got {valid_frames}"
        )
    return events, valid_frames


def run_match(
    match_directory: Path,
    manifest_sha256: str,
    output: Path,
    *,
    method_version: str,
    clip_ids: list[str] | None = None,
) -> bool:
    """Write one prediction per input plus an atomic progress receipt."""
    match_directory = match_directory.resolve()
    match_id, clips = _selected(match_directory, manifest_sha256, clip_ids)
    output = output.resolve()
    if output.is_relative_to(match_directory):
        raise ValueError("Output must be outside the match directory")
    output.mkdir(parents=True, exist_ok=False)
    thresholds = DEFAULT_THRESHOLDS
    rows: dict[str, dict[str, object]] = {}
    summary: dict[str, object] = {
        "schema": "ball_event_prediction_progress.v1",
        "match_id": match_id,
        "manifest_sha256": manifest_sha256,
        "method": "rule",
        "method_version": method_version,
        "thresholds": asdict(thresholds),
        "total": len(clips),
        "clip_ids": [clip.clip_id for clip in clips],
        "clips": rows,
    }

    def save_progress(state: str, successes: int, failures: int) -> None:
        write_json_atomic(
            output / "progress.json",
            {
                **summary,
                "state": state,
                "ok": successes,
                "failed": failures,
                "pending": len(clips) - successes - failures,
            },
        )

    successes = failures = 0
    save_progress("running", successes, failures)
    for index, clip in enumerate(clips, 1):
        events: list[BallEvent] = []
        valid_frames = None
        reason = None
        try:
            events, valid_frames = _predict(clip, thresholds)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            FileIntegrityError,
            BadZipFile,
        ) as error:
            reason = f"{type(error).__name__}: {error}"
        status = "ok" if reason is None else "failed"
        path = f"predictions/{clip.clip_id}.json"
        write_json_atomic(
            output / path,
            {
                "schema": "ball_event_predictions.v1",
                "clip_id": clip.clip_id,
                "fps": clip.fps,
                "frames": clip.frames,
                "method": "rule",
                "method_version": method_version,
                "inputs": {"scene_sha256": clip.scene_sha256},
                "status": status,
                "reason": reason,
                "events": events,
            },
        )
        successes += reason is None
        failures += reason is not None
        rows[clip.clip_id] = {
            "status": status,
            "reason": reason,
            "predictions": path,
            "valid_ball_frames": valid_frames,
            "events": {
                kind: sum(event.kind == kind for event in events)
                for kind in EVENT_KINDS
            },
            "events_spanning_ball_gaps": sum(
                "spans_ball_gap" in event.flags for event in events
            ),
        }
        state = (
            "running" if index < len(clips) else ("failed" if failures else "complete")
        )
        save_progress(state, successes, failures)
    print(f"{successes}/{len(clips)} clips OK. Progress: {output / 'progress.json'}")
    return failures == 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match-directory", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--run-id", default=new_run_id())
    parser.add_argument(
        "--clip-id", action="append", help="Select a clip. Repeat to select multiple."
    )
    args = parser.parse_args(argv)
    match_directory = args.match_directory.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    resolver = PathResolver(
        RuntimePathRoots(
            project_root=PROJECT_ROOT,
            data_root=match_directory,
            checkpoint_root=PROJECT_ROOT,
            artifact_root=PROJECT_ROOT,
            output_root=output_root,
            cache_root=PROJECT_ROOT,
            external_asset_root=PROJECT_ROOT,
        )
    )
    paths = PATH_BOUNDARY.validate(
        {"match_directory": match_directory, "output_root": output_root}, resolver=resolver
    )
    run_path = task_output_path(
        "tennis_scene", "analyze", "rule_ball_events", args.run_id
    )
    output = resolver.validate(
        PathRole.OUTPUT, paths.declared("output_root").path / run_path
    )
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
    ).strip()
    return (
        0
        if run_match(
            paths.declared("match_directory").path,
            args.manifest_sha256,
            output,
            method_version=commit,
            clip_ids=args.clip_id,
        )
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
