"""Draw synchronized observation overlays and freshly placed SMPL meshes."""

from __future__ import annotations

import argparse
import subprocess
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
from benchmark import (
    file_sha256,
    input_options,
    inputs_from_args,
    read_json,
    require_sha256,
    write_json,
)
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D
from numpy.typing import NDArray
from review import cameras, draw_skeleton, text

from src.tennis_scene.archive import load_scene_result
from src.tennis_scene.multiview_tracking.schema import PoseTracks
from src.tennis_scene.multiview_tracking.storage import read_tracks
from src.tennis_scene.schema import SceneResult
from src.tennis_scene.visualization.rendering.tennis_scene_renderer import (
    TennisSceneRenderer,
    TennisSceneStyle,
)
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.rendering.camera_view import CameraController, CameraView3D
from src.utils.video.reader import RandomAccessVideoReader

_COLORS = ((97, 129, 255), (144, 225, 80), (35, 210, 250), (241, 167, 72))
_TILE_W, _TILE_H = 290, 164
_MESH_W = 352
_HEADER = 27


def decorate(
    raw: NDArray[np.uint8],
    frame: int,
    tracks: PoseTracks,
    camera: PinholeCamera,
) -> NDArray[np.uint8]:
    pane = cv2.resize(raw, (_TILE_W, _TILE_H), interpolation=cv2.INTER_AREA)
    scale = np.array([_TILE_W / raw.shape[1], _TILE_H / raw.shape[0]])
    ids = tracks.selection.selected_track_ids
    start, end = tracks.frame_offsets[frame : frame + 2]
    for i in range(start, end):
        track = int(tracks.track_ids[i])
        selected = track in ids
        if not selected and (
            abs(tracks.torso_m[i, 0]) > 5.485 or abs(tracks.torso_m[i, 1]) > 16.885
        ):
            continue
        points = tracks.positions_m[i]
        uv, depth = camera.project(points)
        observed = tracks.observed[i]
        joints = (
            tracks.measured_joints[i] if observed else tracks.predicted_joints[i]
        ) & depth
        if not joints.any():
            continue
        color = (
            _COLORS[ids.index(track) % len(_COLORS)] if selected else (163, 163, 163)
        )
        draw_skeleton(pane, uv * scale, joints, color, width=1 if observed else 2)
        label = f"P{track}" if selected else f"T{track}"
        label += f" C{tracks.candidate_indices[i]}" if observed else " I"
        if tracks.frame_ambiguous[i] or tracks.id_ambiguous[i]:
            label += "?"
        x, y = np.rint((uv[joints] * scale).min(axis=0)).astype(int)
        text(pane, label, int(x), max(9, int(y)), color)
    text(pane, camera.camera_id, 5, 16)
    return pane


class MeshPanel:
    def __init__(self, renderer: TennisSceneRenderer) -> None:
        self.renderer = renderer
        self.figure = Figure(figsize=(_MESH_W / 100, 2 * _TILE_H / 100), dpi=100)
        self.figure.set_facecolor(renderer.theme.figure_color)
        self.canvas = FigureCanvasAgg(self.figure)
        self.axis = Axes3D(self.figure, rect=(0, 0, 1, 1))
        self.figure.add_axes(self.axis)

    def draw(self, scene: SceneResult, frame: int) -> NDArray[np.uint8]:
        self.axis.clear()
        self.renderer.render_frame_3d(scene, frame, ax=self.axis)
        self.canvas.draw()
        return cv2.cvtColor(np.asarray(self.canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)


def case_panel(
    name: str,
    scene: SceneResult,
    tracks: PoseTracks,
    images: list[NDArray[np.uint8]],
    geometry: tuple[PinholeCamera, ...],
    frame: int,
    mesh: MeshPanel,
) -> NDArray[np.uint8]:
    views = [
        decorate(image, frame, tracks, camera)
        for image, camera in zip(images, geometry, strict=True)
    ]
    canvas = np.hstack(
        (
            np.vstack((np.hstack(views[:2]), np.hstack(views[2:]))),
            mesh.draw(scene, frame),
        )
    )
    header: NDArray[np.uint8] = np.zeros((_HEADER, canvas.shape[1], 3), np.uint8)
    text(
        header,
        f"{name}   source f{frame}   {frame / scene.fps:.3f} s   P selected   T extra   C candidate   I interpolated   ? ambiguous",
        6,
        19,
    )
    return np.vstack((header, canvas, np.zeros((1, canvas.shape[1], 3), np.uint8)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    input_options(parser)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--faces", type=Path, required=True)
    parser.add_argument("--regressor", type=Path, required=True)
    parser.add_argument("--clip", default="clip_014")
    parser.add_argument("--poster-frame", type=int, default=255)
    parser.add_argument("--per-clip-output", action="store_true")
    parser.add_argument("--still-only", action="store_true")
    args = parser.parse_args()
    (clip,) = inputs_from_args(args).clips(names=(args.clip,))
    if not 0 <= args.poster_frame < clip.source.num_frames:
        parser.error("--poster-frame must be in the original source timeline")
    if not args.still_only and args.poster_frame % 3 != 0:
        parser.error("--poster-frame must be included in the three-frame video stride")
    if args.per_clip_output:
        args.output /= clip.name
    cfg = read_json(args.scenes / "downstream.json")["clips"][clip.name]
    cases = []
    for variant in ("T0", "T2"):
        record = cfg[variant]
        scene_path = Path(record["scene_path"])
        require_sha256(scene_path, record["scene_sha256"])
        scene = load_scene_result(scene_path)
        if scene.fps != clip.source.fps or scene.num_frames != clip.source.num_frames:
            raise ValueError("Mesh comparison requires the original source timeline")
        tracks = read_tracks(
            args.replay / variant / clip.source.clip_id,
            expected_artifact_id=record["pins"]["tracking"]["artifact_id"],
        )
        cases.append((variant, scene, tracks))
    renderer = TennisSceneRenderer(
        TennisSceneStyle(
            player_representation="smpl",
            mesh_alpha=0.92,
            theme="dark",
            show_hud=False,
            show_minimap=False,
            show_bounces=False,
            show_player_trail=True,
        ),
        smpl_faces_path=args.faces.resolve(),
        smpl_joint_regressor_path=args.regressor.resolve(),
        camera=CameraController(CameraView3D(elev=29.0, azim=-65.0, zoom=1.30)),
    )
    views = cameras(clip)
    mesh_panel = MeshPanel(renderer)
    args.output.mkdir(parents=True, exist_ok=True)
    still = args.output / f"{clip.name}_f{args.poster_frame}.png"
    video = args.output / f"{clip.name}_T0_T2.mp4"
    output_fps = clip.source.fps / 3
    source_frames = (
        (args.poster_frame,)
        if args.still_only
        else tuple(range(0, clip.source.num_frames, 3))
    )
    width, height = 2 * (2 * _TILE_W + _MESH_W), 2 * _TILE_H + _HEADER + 1
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        f"{output_fps:.9f}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "21",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(video),
    ]
    with ExitStack() as stack:
        readers = [
            stack.enter_context(RandomAccessVideoReader(path)) for path in clip.videos
        ]
        child = (
            None
            if args.still_only
            else stack.enter_context(subprocess.Popen(command, stdin=subprocess.PIPE))
        )
        pipe = None if child is None else child.stdin
        if child is not None and pipe is None:
            raise RuntimeError("Missing ffmpeg frame input")
        for frame in source_frames:
            images = [reader.read(frame) for reader in readers]
            combined = np.hstack(
                [
                    case_panel(name, scene, tracks, images, views, frame, mesh_panel)
                    for name, scene, tracks in cases
                ]
            )
            if frame == args.poster_frame:
                small = cv2.resize(combined, (1430, 273), interpolation=cv2.INTER_AREA)
                if not cv2.imwrite(str(still), small, [cv2.IMWRITE_PNG_COMPRESSION, 9]):
                    raise OSError(f"Could not write {still}")
            if pipe is not None:
                pipe.write(combined.tobytes())
        if pipe is not None and child is not None:
            pipe.close()
            if child.wait():
                raise RuntimeError("Could not encode synchronized comparison")
    if still.stat().st_size > 512 * 1024:
        raise ValueError("Diagnostic PNG is over the knowledge storage budget")
    metadata = {
        "clip_id": clip.source.clip_id,
        "source_frames": source_frames,
        "input_fps": clip.source.fps,
        "output_fps": output_fps,
        "still": {"path": str(still), "sha256": file_sha256(still)},
        "cases": {
            name: {
                "scene_sha256": cfg[name]["scene_sha256"],
                "tracks": cfg[name]["pins"]["tracking"],
            }
            for name, _, _ in cases
        },
    }
    if not args.still_only:
        metadata["video"] = {
            "path": str(video),
            "sha256": file_sha256(video),
            "command": command,
        }
    write_json(
        args.output / ("poster.json" if args.still_only else "video.json"), metadata
    )


if __name__ == "__main__":
    main()
