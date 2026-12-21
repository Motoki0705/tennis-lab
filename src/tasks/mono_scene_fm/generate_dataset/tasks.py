"""Index every toss that can be reviewed without repairing any point labels."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.input_files import json_object
from src.utils.io import save_json

from .contacts import ContactOverrides, Run, audit_spans, is_serve, read_overrides
from .dataset import Inputs, provenance, publish
from .inputs import CAMERAS, SOURCE_SIZE, calibration
from .players import slot_order
from .scene import Scene, read_scene
from .source import Match

TASKS = "toss_release_tasks.json"


@dataclass(frozen=True)
class TaskList:
    """Replay the run definition pinned by the task producer, including A1 v1."""

    document: dict[str, Any]
    sha256: str
    overrides: ContactOverrides | None

    @classmethod
    def read(cls, match: Match, dataset: Path, inputs: Inputs) -> TaskList:
        raw = (dataset / TASKS).read_bytes()
        doc = json_object(raw, TASKS)
        tasks = doc["tasks"]
        if (
            doc["version"] != dataset.name
            or doc["inputs_sha256"] != inputs.sha256
            or len(tasks) != doc["tasks_count"]
            or {t["clip"] for t in tasks} != set(match.selected)
            or len({(t["clip"], t["serve_id"]) for t in tasks}) != len(tasks)
        ):
            raise ValueError("Inconsistent A1 task manifest")
        schema = doc["schema_version"]
        if type(schema) is not int or schema not in (1, 2):
            raise ValueError(f"Unknown task schema: {schema}")
        if schema == 1:
            if "contact_overrides_sha256" in doc or "contact_overrides_version" in doc:
                raise ValueError("Legacy tasks cannot declare contact overrides")
            overrides = None
        else:
            overrides, identity = read_overrides(dataset, match.selected)
            if not identity.items() <= doc.items():
                raise ValueError("Contact overrides differ from the task manifest")
        return cls(doc, sha256(raw).hexdigest(), overrides)

    def check_runs(self, runs: dict[str, list[Run]], identity: dict[str, str]) -> None:
        """Validate against the current contacts, never use task ends as targets."""
        current = self.document["schema_version"] == 2
        if current and not identity.items() <= self.document.items():
            raise ValueError("Contact overrides differ from the task manifest")
        tasks = self.document["tasks"]
        if len(tasks) != sum(map(len, runs.values())):
            raise ValueError("Task count differs from contact runs")
        for task in tasks:
            clip = task["clip"]
            index = task["run"] - 1
            spans = runs[clip]
            if (
                not 0 <= index < len(spans)
                or task["serve_id"] != spans[index].first.source_event_id
                or task["serve_frame"] != spans[index].first.frame
                or task["previous_end"] != (spans[index - 1].end if index else None)
                or (current and task["end_frame"] != spans[index].end)
            ):
                raise ValueError(f"{clip}: tasks differ from contact runs")

    def spans(self, scene: Scene) -> list[Run]:
        if self.overrides is None:
            return audit_spans(scene.events)
        ignored = self.overrides.ignored_for(scene.clip.name, scene.events)
        return audit_spans(scene.events, ignored)


def _camera_crop(
    scene: Scene, server: int, start: int, end: int
) -> tuple[int, list[int]]:
    data = scene.arrays
    xy = data["human_kp_2d"][server, :, start : end + 1] * SOURCE_SIZE
    visible = data["human_kp_vis"][server, :, start : end + 1] > 0
    areas = np.zeros(4)
    for i in range(4):
        joints = xy[i, -1, visible[i, -1]]
        if len(joints) >= 2:
            areas[i] = np.prod(np.ptp(joints, axis=0))
    if not np.isfinite(areas).all() or not areas.max() > 0:
        raise ValueError(f"{scene.clip.name} f{end}: no visible server box")
    camera = int(areas.argmax())
    # One stable rectangle for the whole sequence, including space above the head.
    points = xy[camera][visible[camera]]
    left, top = points.min(axis=0)
    right, bottom = points.max(axis=0)
    height = bottom - top
    unit = int(np.ceil(max((right - left + height * 0.6) / 4, height * 1.6 / 5)))
    width, size = 4 * unit, 5 * unit
    if not (0 < width <= SOURCE_SIZE[0] and 0 < size <= SOURCE_SIZE[1]):
        raise ValueError(f"{scene.clip.name} f{end}: bad crop")
    x = int(np.clip(round((left + right - width) / 2), 0, SOURCE_SIZE[0] - width))
    y = int(np.clip(round(bottom + 0.08 * height - size), 0, SOURCE_SIZE[1] - size))
    return camera, [x, y, width, size]


def _task(
    scene: Scene, run: Run, number: int, previous: int | None, slots: NDArray[np.int64]
) -> dict[str, Any]:
    event = run.first
    f = event.frame
    data = scene.arrays
    side = event.court_side
    if side not in (-1, 1):
        raise ValueError(f"{scene.clip.name} f{f}: missing serve side")
    team = slots[:2] if side == -1 else slots[2:]
    if not data["player_smpl_valid"][team, f].all():
        raise ValueError(f"{scene.clip.name} f{f}: missing server position")
    distance = np.linalg.norm(
        data["player_position"][team, f, :2] - data["ball_3d"][f, :2], axis=1
    )
    if not np.isfinite(distance).all() or distance[0] == distance[1]:
        raise ValueError(f"{scene.clip.name} f{f}: ambiguous server")
    server = int(team[distance.argmin()])
    start = max(0, f - 120)
    camera, crop = _camera_crop(scene, server, start, f)
    turn = bool(calibration(scene.clip.camera(CAMERAS[camera]))["half_turn"])
    # A half-turn swaps both teams and reverses each team's X order.
    ordered = slots[::-1] if turn else slots
    return dict(
        clip=scene.clip.name,
        split=scene.clip.split,
        run=number,
        serve_id=event.source_event_id,
        serve_frame=f,
        serve_subtype=event.subtype,
        previous_end=previous,
        end_frame=run.end,
        server_track_id=int(data["player_track_ids"][server]),
        server_slot=int(np.flatnonzero(ordered == server)[0] + 1),
        court_side=side,
        canonical_side=-side if turn else side,
        camera=CAMERAS[camera],
        start_frame=start,
        crop_xywh=crop,
        has_pre_serve_frame=f > 0,
    )


def generate_tasks(match: Match, dataset: Path, inputs: Inputs) -> dict[str, Any]:
    path = dataset / TASKS
    if path.exists():
        raise FileExistsError(path)
    overrides, identity = read_overrides(dataset, match.selected)
    manifest = provenance(dataset.name)
    manifest.update(schema_version=2, **identity)
    tasks = []
    invalid = []
    for name in match.selected:
        clip = match.clip(name)
        scene = read_scene(clip)
        manifest["source_sha256"].update(scene.hashes)
        table = inputs.load(clip, "cam0")
        frame = table["frame"]
        data = scene.arrays
        slots = slot_order(
            data["player_position"][:, frame], data["player_smpl_valid"][:, frame]
        )
        previous = None
        ignored = overrides.ignored_for(name, scene.events)
        for number, run in enumerate(audit_spans(scene.events, ignored), 1):
            if is_serve(run.first):
                tasks.append(_task(scene, run, number, previous, slots))
            else:
                invalid.append(
                    dict(
                        clip=name,
                        run=number,
                        start_id=run.first.source_event_id,
                        start_frame=run.first.frame,
                        end_frame=run.end,
                        kind=run.first.kind,
                    )
                )
            previous = run.end
    audit = dict(
        tasks_count=len(tasks),
        invalid_runs=invalid,
        no_pre_serve_frame=[t["clip"] for t in tasks if not t["has_pre_serve_frame"]],
    )
    with publish(path, file=True) as pending:
        save_json(
            {**manifest, "inputs_sha256": inputs.sha256, **audit, "tasks": tasks},
            pending,
        )
    return audit
