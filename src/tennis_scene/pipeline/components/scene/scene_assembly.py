"""Final typed SceneResult assembly from committed component results."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.tennis_scene.match_layout import MatchLayout, split_match_clip_id
from src.tennis_scene.pipeline.components.ball.triangulation import (
    BallTriangulationOutput,
)
from src.tennis_scene.pipeline.components.body.body_placement import BodyPlacementOutput
from src.tennis_scene.pipeline.components.court.camera_alignment import (
    CameraAlignmentOutput,
)
from src.tennis_scene.pipeline.components.court.court_calibration import (
    CourtCalibrationOutput,
)
from src.tennis_scene.pipeline.components.people.identity import IDENTITIES_PORT
from src.tennis_scene.pipeline.components.people.triangulation import (
    PlayerTriangulationOutput,
)
from src.tennis_scene.pipeline.components.scene.assembly import assemble_automatic_scene
from src.tennis_scene.pipeline.contracts import ClipSource, ComponentIO, InputPort
from src.tennis_scene.pipeline.observation_types import GroupedObservations
from src.tennis_scene.pipeline.runtime.errors import ReconstructionUnavailable
from src.tennis_scene.schema import SceneResult
from src.utils.video import VideoInfo


@dataclass(frozen=True)
class SceneAssemblyInput:
    source: ClipSource
    calibration: CourtCalibrationOutput
    alignment: CameraAlignmentOutput
    people: GroupedObservations
    skeleton: PlayerTriangulationOutput
    ball: BallTriangulationOutput | None
    placement: BodyPlacementOutput


def scene_video_references(source: ClipSource) -> tuple[Path, ...]:
    """Paths the scene records: relative to the match for the media of a registered clip.

    Raises when the clip ID is not the one of those media. This needs only the source,
    so a run checks it before any component.
    """
    paths: tuple[Path, ...] = source.paths
    first = paths[0]
    if (len(first.parents) < 4 or first.parent.name != "media" or first.parents[2].name != "clips"
            or not first.parents[3].name.startswith("match_")):
        return paths
    layout = MatchLayout(first.parents[3])
    expected = f"{layout.match_id}/{first.parents[1].name}"
    if source.clip_id != expected:
        raise ValueError(f"These videos belong to the registered clip {expected!r}: set clip_id to it, got {source.clip_id!r}")
    _, clip = split_match_clip_id(expected)
    if paths != tuple(layout.clip_video(clip, camera) for camera in source.camera_ids):
        raise ValueError("Scene media disagree with the registered match clip")
    return tuple(Path(layout.relative(path)) for path in paths)


class SceneAssemblyModule:
    def __init__(self, camera_ids: tuple[str, ...], *, require_people: bool, require_ball: bool, require_body: bool,
                 include_ball: bool = True) -> None:
        self.require_people, self.require_ball, self.require_body = require_people, require_ball, require_body
        self.io = ComponentIO("scene_assembly", SceneAssemblyInput, SceneResult,
            {"calibration": InputPort("local_court_calibration"), "alignment": InputPort("aligned_cameras"),
             "identities": IDENTITIES_PORT, "skeleton": InputPort("player_skeletons"),
             **({"ball": InputPort("ball_trajectory")} if include_ball else {}), "placement": InputPort("placed_bodies"),
             **{f"pose_{c}": InputPort("person_poses", 2) for c in camera_ids}}, "scene_result", 2)

    def process(self, inputs: SceneAssemblyInput) -> SceneResult:
        source = inputs.source
        geometry, skeleton, players = inputs.alignment.geometry, inputs.skeleton.skeleton, inputs.placement.players
        ball = None if inputs.ball is None else inputs.ball.ball
        active = tuple(v.source_index for v in inputs.calibration.calibration.views)
        if geometry is None:
            status = "empty"
        else:
            has_people = skeleton is not None and bool(skeleton.valid.any())
            has_ball = ball is not None and bool(ball.trajectory.valid.any())
            has_body = players is not None and bool(players.smpl_valid.any())
            if not has_people and not has_ball:
                raise ReconstructionUnavailable("no_valid_reconstruction", "Nonempty observations produced no supported 3D geometry")
            complete = (not self.require_people or has_people) and (not self.require_ball or has_ball) and (not self.require_body or has_body)
            status = "ok" if complete else "partial"
        first = source.videos[0]
        return assemble_automatic_scene(video_paths=scene_video_references(source), camera_ids=source.camera_ids,
            info=VideoInfo(first.fps, first.width, first.height, first.num_frames), court=inputs.calibration.court,
            active_indices=active, geometry=geometry, grouped_people=inputs.people,
            skeleton=skeleton, players=players, ball=ball,
            metadata={"status": status, "dataset_clip_id": source.clip_id, "pipeline_contract": "declared_components_v1"})
