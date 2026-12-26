"""Join selected scene rows to the independent input timetable."""

from __future__ import annotations

from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import file_sha256, json_object
from src.utils.io import save_json

from .contacts import (
    Releases,
    contact_arrays,
    contact_runs,
    read_overrides,
    validate_releases,
)
from .dataset import Inputs, counts, example_name, provenance, publish
from .inputs import CAMERAS, Arrays, court_rotation
from .players import player_arrays
from .scene import Scene
from .tasks import TaskList


def targets(
    scene: Scene,
    table: Arrays,
    camera: str,
    intervals: np.ndarray,
    ignored: frozenset[str],
) -> Arrays:
    frame = table["frame"]
    turn = bool(table["half_turn"])
    return {
        "frame": frame,
        "ball_3d": scene.arrays["ball_3d"][frame] @ court_rotation(turn).T,
        **contact_arrays(scene.events, intervals, frame, ignored),
        **player_arrays(scene, frame, CAMERAS.index(camera), turn),
    }


def generate_teacher(
    scenes: Iterable[Scene],
    dataset: Path,
    inputs: Inputs,
    release_path: Path,
    *,
    allow_unreviewed_release: bool,
    test_only: bool,
    tasks: TaskList | None = None,
) -> dict[str, Any]:
    selected = {name for name, _ in inputs.rows}
    overrides, identity = read_overrides(inputs.root.parent, selected)
    # A pre-existing toss task can have an older end_frame. Only the contacts
    # and the current override file determine supervision intervals.
    by_clip = {}
    runs = {}
    for scene in scenes:
        name = scene.clip.name
        if name in by_clip or name not in selected:
            raise ValueError(f"Duplicate or unselected scene: {name}")
        ignored = overrides.ignored_for(name, scene.events)
        by_clip[name] = (scene, ignored)
        runs[name] = contact_runs(name, scene.events, ignored)
    if not test_only and set(runs) != selected:
        raise ValueError("Expected exactly one scene per selected clip")
    if not test_only:
        if tasks is None:
            raise ValueError("Teacher requires the toss task list")
        tasks.check_runs(runs, identity)
        identity["tasks_sha256"] = tasks.sha256
    raw = release_path.read_bytes()
    json_object(
        raw, release_path.name
    )  # Reject duplicate JSON keys before typed validation.
    document = Releases.model_validate_json(raw)
    intervals = validate_releases(
        document,
        runs,
        allow_unreviewed_release=allow_unreviewed_release,
        test_only=test_only,
    )
    manifest = provenance(dataset.name)
    status = "draft" if allow_unreviewed_release else "reviewed"
    rows = []
    with publish(dataset / "teacher") as directory:
        for scene, ignored in by_clip.values():
            clip = scene.clip
            manifest["source_sha256"].update(scene.hashes)
            for camera in CAMERAS:
                table = inputs.load(clip, camera)
                arrays = targets(scene, table, camera, intervals[clip.name], ignored)
                path = directory / example_name(clip.name, camera)
                np.savez(path, **arrays)
                rows.append(
                    dict(
                        clip=clip.name,
                        camera=camera,
                        split=clip.split,
                        frames=len(table["k"]),
                        file=path.name,
                        sha256=file_sha256(path),
                        valid_players=int(arrays["player_smpl_valid"].sum()),
                        ball_frames=int(arrays["ball_weight"].sum()),
                    )
                )
        summary = counts(rows)
        save_json(
            {
                **manifest,
                **identity,
                "status": status,
                "test_only": test_only,
                "inputs_sha256": inputs.sha256,
                "release_version": document.version,
                "release_file": release_path.name,
                "release_sha256": sha256(raw).hexdigest(),
                "counts": summary,
                "examples": rows,
                "runs": sum(map(len, runs.values())),
            },
            directory / "manifest.json",
        )
    return dict(status=status, counts=summary)
