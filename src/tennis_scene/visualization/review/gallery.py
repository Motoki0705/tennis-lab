"""Render adopted component artifacts into a static review gallery."""

from __future__ import annotations

import html
import json
import os
import shutil
import subprocess
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, cast

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.tennis_scene.pipeline.contracts import STANDARD_COMPONENTS
from src.tennis_scene.visualization.review.store import StoreReader
from src.tennis_scene.visualization.review.trajectory import (
    mask_intervals,
    masked_trajectory,
)
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.schema.court import HALF_DOUBLES_WIDTH, HALF_LENGTH
from src.utils.schema.player import COCO17_SKELETON

plt.switch_backend("Agg")


RenderResult = tuple[list[str], list[tuple[str, str]]]
Renderer = Callable[[Any, str, str, dict[str, Any]], RenderResult]
RENDERERS: dict[str, tuple[str, int | tuple[int, ...], Renderer]] = {}


def renders(component: str, schema: str, version: int | tuple[int, ...]) -> Callable[[Renderer], Renderer]:
    """Register the renderer of one component output schema/version."""
    def register(function: Renderer) -> Renderer:
        if component not in STANDARD_COMPONENTS:
            raise ValueError(f"Renderer for an undeclared component: {component}")
        RENDERERS[component] = (schema, version, function)
        return function
    return register


COLORS_BGR = ((48, 180, 255), (52, 220, 75), (230, 100, 255), (255, 170, 48))
COLORS_MPL = ("#ed8151", "#4bb985", "#9b70d7", "#4c92d5")
BODY_SKELETON = tuple(edge for edge in COCO17_SKELETON if min(edge) >= 5)  # torso and limbs


def _array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return cast(np.ndarray, value.detach().cpu().numpy())
    array: np.ndarray = np.asarray(value)
    return array


def _count(mask: Any) -> int:
    return int(np.count_nonzero(_array(mask)))


def _text(frame: np.ndarray, message: str, at: tuple[int, int], color: tuple[int, int, int] = (255, 255, 255)) -> None:
    cv2.putText(frame, message, at, cv2.FONT_HERSHEY_SIMPLEX, .85, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(frame, message, at, cv2.FONT_HERSHEY_SIMPLEX, .85, color, 2, cv2.LINE_AA)


def _save_image(path: Path, image: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")
    return str(path.name)


def _player_summary(frames: np.ndarray) -> str:
    """``player 0 (812 frames), none`` style summary of one track's per-frame player IDs."""
    ids, counts = np.unique(frames[frames >= 0], return_counts=True)
    return ", ".join(f"player {int(i)} ({int(c)} frames)" for i, c in zip(ids, counts, strict=True)) or "none"


def _save_plot(path: Path, draw: Callable[[Any], None], *, figsize: tuple[float, float] = (10, 5)) -> str:
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    try:
        draw(ax)
        fig.savefig(path, dpi=140)
    finally:
        plt.close(fig)
    return str(path.name)


def _court_axes(ax: Any) -> None:
    width, length = HALF_DOUBLES_WIDTH, HALF_LENGTH
    ax.plot([-width, width, width, -width, -width], [-length, -length, length, length, -length], color="#596b72")
    ax.plot([-width, width], [0, 0], color="#596b72", linestyle="--")
    ax.set_xlim(-width - 5, width + 5)
    ax.set_ylim(-length - 5, length + 5)
    ax.set_aspect("equal")
    ax.set_xlabel("court x (m)")
    ax.set_ylabel("court y (m)")
    ax.grid(alpha=.15)


def _calibration_overlay(image: np.ndarray, _: int, *, points: np.ndarray, visible: np.ndarray,
                         polygon: Any, size: tuple[int, int]) -> None:
    if polygon is not None:
        cv2.polylines(image, [np.rint(polygon).astype(np.int32)], True, (70, 210, 90), 5)
    for point, score in zip(points, visible, strict=True):
        if score > 0:
            pixel = tuple(np.rint(point * (np.asarray(size) - 1)).astype(int))
            cv2.circle(image, pixel, 7, (60, 175, 255), -1)


def _dashed_box(image: np.ndarray, box: np.ndarray, color: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = np.rint(box).astype(int)
    for start, end in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)),
                       ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        length = float(np.linalg.norm(np.subtract(end, start)))
        for step in range(0, int(np.ceil(length)), 18):
            a = step / length
            b = min(step + 9, length) / length
            p = tuple(np.rint(np.asarray(start) * (1 - a) + np.asarray(end) * a).astype(int))
            q = tuple(np.rint(np.asarray(start) * (1 - b) + np.asarray(end) * b).astype(int))
            cv2.line(image, p, q, color, 4)


class Review(StoreReader):
    def __init__(self, index: Path, output: Path, *, videos: bool = False, online: bool = False) -> None:
        super().__init__(index)
        self.output = output.resolve()
        self.online = online
        if self.output.is_relative_to(self.root):
            raise ValueError("Write the gallery outside the component store")
        self._frames: dict[tuple[str, int], np.ndarray] = {}
        self.make_videos = videos
        self.movies: dict[str, str] = {}
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / "images").mkdir(exist_ok=True)
        if videos:
            (self.output / "videos").mkdir(exist_ok=True)

    def frame(self, camera: str, index: int) -> np.ndarray:
        key = (camera, index)
        if key not in self._frames:
            if not self.videos[camera].is_file():
                raise FileNotFoundError(f"Source RGB unavailable: {self.videos[camera]}")
            capture = cv2.VideoCapture(str(self.videos[camera]))
            try:
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                    raise OSError(f"Cannot seek {camera} frame {index}")
                okay, image = capture.read()
                if not okay:
                    raise OSError(f"Cannot decode {camera} frame {index}")
                self._frames[key] = image
                if len(self._frames) > 12:
                    del self._frames[next(iter(self._frames))]
            finally:
                capture.release()
        return self._frames[key].copy()

    def samples(self) -> tuple[int, ...]:
        standard = np.rint(np.linspace(0, self.frame_count - 1, 5)).astype(int).tolist()
        return tuple(sorted(set(min(self.frame_count - 1, index) for index in standard)))

    def sheet(self, node: str, camera: str, draw: Callable[[np.ndarray, int], None], *,
              frames: tuple[int, ...] | None = None, caption: str | None = None) -> str:
        cells: list[np.ndarray] = []
        for index in self.samples() if frames is None else frames:
            image = self.frame(camera, index)
            draw(image, index)
            cell = cv2.resize(image, (720, 405), interpolation=cv2.INTER_AREA)
            cv2.rectangle(cell, (0, 0), (719, 43), (25, 33, 39), -1)
            _text(cell, f"{camera} | frame {index}", (12, 31))
            if caption is not None:
                cv2.rectangle(cell, (0, 43), (719, 81), (25, 33, 39), -1)
                _text(cell, caption, (12, 71), (40, 210, 255))
            cells.append(cell)
        columns = min(3, len(cells))
        blank = np.full_like(cells[0], 245)
        while len(cells) % columns:
            cells.append(blank)
        sheet = np.vstack([np.hstack(cells[row:row + columns]) for row in range(0, len(cells), columns)])
        return _save_image(self.output / "images" / f"{node.replace('/', '_')}_frames.png", sheet)

    def movie(self, node: str, camera: str, draw: Callable[[np.ndarray, int], None]) -> None:
        if not self.make_videos:
            return
        source = next(video for video in self.source["videos"] if video["camera_id"] == camera)
        capture = cv2.VideoCapture(str(self.videos[camera]))
        filename = f"{node.replace('/', '_')}.mp4"
        destination = self.output / "videos" / filename
        partial = destination.with_name(f"{destination.stem}.partial.mp4")
        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                   "-pix_fmt", "bgr24", "-s", "1280x720", "-r", str(float(source["fps"])),
                   "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "veryfast",
                   "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(partial)]
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            if not capture.isOpened() or encoder.stdin is None or encoder.stderr is None:
                raise OSError(f"Could not open review video stream for {node}")
            for index in range(self.frame_count):
                okay, image = capture.read()
                if not okay:
                    raise OSError(f"Review video ended before frame {index}: {camera}")
                draw(image, index)
                encoder.stdin.write(cv2.resize(image, (1280, 720), interpolation=cv2.INTER_AREA).tobytes())
            encoder.stdin.close()
            errors = encoder.stderr.read().decode(errors="replace")
            if encoder.wait() != 0:
                raise RuntimeError(f"H.264 review encoding failed for {node}: {errors}")
            os.replace(partial, destination)
        except BaseException:
            encoder.kill()
            encoder.wait()
            partial.unlink(missing_ok=True)
            raise
        finally:
            capture.release()
        self.movies[node] = f"videos/{filename}"

    def track_samples(self, boxes: np.ndarray, observed: np.ndarray,
                      source_ids: list[list[int]], links: list[dict[str, Any]]) -> tuple[int, ...]:
        """Include the largest gaps and duplicate-box handoffs in the contact sheet."""
        chosen = set(self.samples())
        linked_ids = {int(item["earlier_id"]) for item in links} | {int(item["later_id"]) for item in links}
        for row, members in enumerate(source_ids):
            if not linked_ids.intersection(members):
                continue
            present: np.ndarray = observed[row].astype(bool)
            frames = np.flatnonzero(present)
            if len(frames) < 2:
                continue
            gaps = sorted(((int(a), int(b)) for a, b in zip(frames[:-1], frames[1:], strict=False) if b - a > 1),
                          key=lambda pair: pair[1] - pair[0], reverse=True)[:2]
            for before, after in gaps:
                chosen.update((before, (before + after) // 2, after))
            if any(item.get("overlap_span_frames", 0) for item in links):
                width = boxes[row, :, 2] - boxes[row, :, 0]
                pair_valid = present[:-1] & present[1:] & (width[:-1] > 0) & (width[1:] > 0)
                changes: np.ndarray = np.full(self.frame_count - 1, -1., np.float64)
                changes[pair_valid] = np.abs(np.log(width[1:][pair_valid] / width[:-1][pair_valid]))
                if pair_valid.any():
                    boundary = int(np.argmax(changes))
                    chosen.update((boundary - 3, boundary, boundary + 1, boundary + 3))
        return tuple(sorted(index for index in chosen if 0 <= index < self.frame_count))

    def payload(self, node: str) -> tuple[dict[str, Any], dict[str, Any]]:
        reference = self.references[node]
        schema, version, _ = RENDERERS[node.split("/")[0]]
        versions = (version,) if isinstance(version, int) else version
        if reference["schema"] != schema or reference["version"] not in versions:
            raise ValueError(f"{node} is {reference['schema']} v{reference['version']}; the gallery renders {schema} v{version}")
        payload, descriptor = super().payload(node)
        return payload, descriptor

    def render(self, node: str) -> RenderResult:
        payload, descriptor = self.payload(node)
        name, _, camera = node.partition("/")
        images, details = RENDERERS[name][2](self, node, camera, payload)
        provenance = descriptor["provenance"]
        details.insert(0, ("origin", str(provenance["origin"]) + (f" ({provenance['importer']})" if "importer" in provenance else "")))
        details.insert(1, ("artifact", str(descriptor["artifact_id"])[:16]))
        details.insert(2, ("schema", f"{self.references[node]['schema']} v{self.references[node]['version']}"))
        return images, details

    def player_labels(self, camera: str, local_ids: np.ndarray) -> dict[int, np.ndarray] | None:
        """Per-frame player ID (``-1`` = none) of each track from the adopted ``player_association`` artifact, if current."""
        if "player_association" not in self.references or self.stale_dependencies("player_association"):
            return None
        if self.references["player_association"]["version"] != 3:
            return None  # historical ID schema is reported in its own card
        value, _ = self.payload("player_association")
        if camera not in value["camera_ids"]:
            return None
        row = value["camera_ids"].index(camera)
        tracks, players = _array(value["local_track_ids"])[row], _array(value["player_ids"])[row]
        labels = {int(track): np.asarray(player) for track, player in zip(tracks, players, strict=True) if track >= 0}
        if set(labels) != {int(track) for track in local_ids}:
            raise ValueError(f"Player association does not cover the {camera} tracks")
        return labels


    @renders("court_detection", "court_observations", (2, 3))
    def render_court_detection(self, node: str, camera: str, value: dict[str, Any]) -> RenderResult:
        points, visible = _array(value["keypoints"])[0, 0], _array(value["visibility"])[0, 0]
        if _array(value["frame_indices"]).tolist() != [0]:
            raise ValueError("Court reviewer expects frame-zero coordinates")
        diagnostics = value['diagnostics']
        caption = None
        if diagnostics.get('temporal_policy') == 'static_video_shared':
            reasons = [f"f{frame['frame_index']}: {frame['reason']}"
                       + (f" ({', '.join(frame['geometry_reasons'])})" if frame.get('geometry_reasons') else '')
                       for frame in diagnostics['drift']['frames'] if frame.get('reason')]
            policy = diagnostics['drift'].get('unobservable_policy', 'stored measurement')
            caption = f"video shared | {diagnostics['drift']['status']} | {policy} | {', '.join(reasons) or 'applied at frame 0'}"
        def draw(image: np.ndarray, _: int) -> None:
            for index, (point, score) in enumerate(zip(points, visible, strict=True)):
                if score <= 0:
                    continue
                pixel = tuple(np.rint(point * (np.asarray(self.size) - 1)).astype(int))
                cv2.circle(image, pixel, 8, (40, 210, 255), -1)
                _text(image, str(index), (pixel[0] + 9, pixel[1] - 9), (40, 210, 255))
        image = self.sheet(node, camera, draw, frames=(0,), caption=caption)
        frame = diagnostics["cameras"][0]["frames"][0]
        if diagnostics.get('temporal_policy') == 'static_video_shared':
            return [image], [('source', 'video shared; applied at frame 0'),
                             ('artifact', diagnostics['shared_court']['artifact_digest']),
                             ('drift', diagnostics['drift']['status']),
                             ('unobservable policy', diagnostics['drift'].get('unobservable_policy', 'stored measurement')),
                             ('diagnostic frames', '; '.join(reasons)), ('visible keypoints', f'{_count(visible)}/14')]
        return [image], [("observed frame", "0 only"), ("visible keypoints", f"{_count(visible)}/14"),
                         ("joint fitting", str(frame.get("status", "unknown")))]

    @renders("court_calibration", "local_court_calibration", 1)
    def render_court_calibration(self, node: str, camera: str, value: dict[str, Any]) -> RenderResult:
        images: list[str] = []
        court = value["court"]
        for view, camera_id in enumerate(self.camera_ids):
            points = _array(court["keypoints"])[view, 0]
            visible = _array(court["visibility"])[view, 0]
            polygon = value["footpoint_polygons"][camera_id]
            images.append(self.sheet(f"{node}_{camera_id}", camera_id,
                                     partial(_calibration_overlay, points=points, visible=visible, polygon=polygon, size=self.size)))
        views = value["calibration"]["views"]
        details = [("temporal policy", court["diagnostics"]["temporal_policy"]),
                   ("reference camera", value["reference_camera"])]
        details += [(f"{item['camera']['camera_id']} calibration RMSE", f"{item['rmse_px']:.2f} px (frame {item['frame_index']})") for item in views]
        details += [(f"{camera_id} excluded", reason) for camera_id, reason in value["calibration"]["excluded"].items()]
        return images, details

    @renders("ball_detection", "ball_detections", 2)
    def render_ball_detection(self, node: str, camera: str, value: dict[str, Any]) -> RenderResult:
        position, kinds = _array(value["uv_px"]), _array(value["point_kind"])
        labels = ("absent", "observed", "interpolated", "occlusion estimate")
        colors = ((100, 100, 100), (30, 220, 255), (30, 140, 255), (200, 60, 255))
        def draw(image: np.ndarray, frame: int) -> None:
            kind = int(kinds[frame])
            if kind:
                point = tuple(np.rint(position[frame]).astype(int))
                cv2.circle(image, point, 15, colors[kind], 4)
                _text(image, labels[kind], (point[0] + 18, point[1]), colors[kind])
            else:
                _text(image, "ball unresolved", (60, 110))
        image = self.sheet(node, camera, draw)
        self.movie(node, camera, draw)
        path = self.output / "images" / f"{camera}_ball_timeline.png"
        def plot(ax: Any) -> None:
            for coordinate, label in enumerate(("x", "y")):
                ax.plot(np.arange(len(position)), position[:, coordinate], lw=1, alpha=.6, label=f"{label} px")
            for kind in (1, 2, 3):
                frames = np.flatnonzero(kinds == kind)
                ax.scatter(frames, position[frames, 1], s=5, label=labels[kind])
            ax.set(xlabel="source frame", ylabel="pixel coordinate", title=f"{camera} ball output")
            ax.legend(loc="upper right", ncol=2)
        timeline = _save_plot(path, plot)
        details = [(labels[kind], str(_count(kinds == kind))) for kind in range(4)]
        details.append(("score semantics", str(value["score_semantics"])))
        evidence = value["evidence"]
        if evidence is None:
            details.append(("detector evidence", "unavailable (annotation import or disabled detector)"))
        else:
            details.extend([
                ("native heatmap shape", str(_array(evidence["heatmaps"]).shape)),
                ("pre-gate candidates", str(_count(_array(evidence["candidate_valid"])))),
                ("local patch shape", str(_array(evidence["patches"]).shape)),
            ])
        return [image, timeline], details

    @renders("ball_points", "ball_points", (3, 4, 5))
    def render_ball_points(self, node: str, camera: str, value: dict[str, Any]) -> RenderResult:
        positions = _array(value["uv_px"])
        observed: np.ndarray = _array(value["observed"]).astype(bool)
        confidence = _array(value["confidence"])
        selection = value.get("selection")
        track_start = None if selection is None else selection.get("track_start")
        reacquired = set() if track_start is None else set(np.flatnonzero(_array(track_start))[1:])

        def draw(image: np.ndarray, frame: int) -> None:
            if observed[frame]:
                pixel = tuple(np.rint(positions[frame]).astype(int))
                cv2.circle(image, pixel, 15, (30, 220, 255), 4)
            label = "observed" if observed[frame] else "missing"
            _text(image, f"{label}: confidence={confidence[frame]:.3f}", (60, 110))
            if frame in reacquired:
                _text(image, "track reacquired", (60, 145))

        image = self.sheet(node, camera, draw)
        self.movie(node, camera, draw)
        details = [("observed frames", str(_count(observed))),
                   ("missing frames", str(_count(~observed)))]
        if "smoothing" in value:
            smoothing = value["smoothing"]
            details.extend((name, str(_count(_array(smoothing[name]))))
                           for name in ("source_observed", "rejected", "interpolated", "smoothed", "restored_turn"))
            details.append(("point", "LOESS at accepted real observations; fills are diagnostic only"))
        else:
            details.append(("point", "detector observations only (historical v3)"))
        if selection is not None:
            details.extend([("selector", selection["method"]), ("reselected frames", str(_count(_array(selection["reselected"]))))])
        if track_start is not None:
            details.append(("reacquired frames", str(len(reacquired))))
        return [image], details

    @renders("person_detection", "person_detections", 2)
    def render_person_detection(self, node: str, camera: str, value: dict[str, Any]) -> RenderResult:
        offsets, boxes, scores = (_array(value[key]) for key in ("frame_offsets", "boxes_xyxy", "confidence"))
        def draw(image: np.ndarray, frame: int) -> None:
            for box, score in zip(boxes[offsets[frame]:offsets[frame + 1]], scores[offsets[frame]:offsets[frame + 1]], strict=True):
                cv2.rectangle(image, tuple(np.rint(box[:2]).astype(int)), tuple(np.rint(box[2:]).astype(int)), (70, 220, 85), 4)
                _text(image, f"{score:.2f}", tuple(np.rint(box[:2]).astype(int)), (70, 220, 85))
        image = self.sheet(node, camera, draw)
        self.movie(node, camera, draw)
        counts = np.diff(offsets)
        def plot(ax: Any) -> None:
            ax.plot(counts, lw=1, color=COLORS_MPL[1])
            ax.set(xlabel="source frame", ylabel="detected people", ylim=(-.1, max(4, int(counts.max()) + 1)), title=f"{camera} detections")
            ax.grid(alpha=.2)
        timeline = _save_plot(self.output / "images" / f"{camera}_detections_timeline.png", plot)
        return [image, timeline], [("detections", str(len(scores))), ("max in one frame", str(int(counts.max())))]

    @renders("person_pose_features", "person_pose_features", (1, 2))
    def render_person_pose_features(self, node: str, camera: str, value: dict[str, Any]) -> RenderResult:
        offsets, points = _array(value["frame_offsets"]), _array(value["keypoints"])
        rows = _array(value["source_rows"])
        def draw(image: np.ndarray, frame: int) -> None:
            for index in range(int(offsets[frame]), int(offsets[frame + 1])):
                valid = points[index, :, 2] >= .15
                for a, b in BODY_SKELETON:
                    if valid[a] and valid[b]:
                        cv2.line(image, tuple(np.rint(points[index, a, :2]).astype(int)),
                                 tuple(np.rint(points[index, b, :2]).astype(int)), COLORS_BGR[index % len(COLORS_BGR)], 3)
        return [self.sheet(node, camera, draw)], [("source detection rows", str(len(rows))), ("pose contract", "COCO17 / raw confidence")]

    @renders("person_appearance_features", "person_appearance_features", (1, 2, 3, 4))
    def render_person_appearance_features(self, node: str, camera: str, value: dict[str, Any]) -> RenderResult:
        return [], [("source detection rows", str(len(_array(value["source_rows"])))),
                    ("valid appearances", str(_count(value["appearance_valid"]))), ("encoder", value["encoder"])]

    @renders("person_tracking", "person_tracks", (5, 6, 7))
    def render_person_tracking(self, node: str, camera: str, value: dict[str, Any]) -> RenderResult:
        boxes, observed, ids = (_array(value[key]) for key in ("boxes_xyxy", "observed", "track_ids"))
        confirmed = self.player_labels(camera, ids) if node.startswith("player_selection/") else None
        def draw(image: np.ndarray, frame: int) -> None:
            for row, track_id in enumerate(ids):
                box = boxes[row, frame]
                global_id = None if confirmed is None else int(confirmed[int(track_id)][frame])
                color = (150, 150, 150) if global_id == -1 else COLORS_BGR[row % len(COLORS_BGR)]
                label = f"track {track_id}" if global_id is None else (f"excluded track {track_id}" if global_id < 0 else f"player {global_id} / track {track_id}")
                if not observed[row, frame]:
                    continue
                cv2.rectangle(image, tuple(np.rint(box[:2]).astype(int)), tuple(np.rint(box[2:]).astype(int)), color, 4)
                _text(image, label, tuple(np.rint(box[:2]).astype(int)), color)
        frames = self.track_samples(boxes, observed, value["source_track_ids"], value["tracklet_links"])
        image = self.sheet(node, camera, draw, frames=frames)
        self.movie(node, camera, draw)
        def plot(ax: Any) -> None:
            for row in range(len(ids)):
                frames = np.flatnonzero(observed[row])
                ax.scatter(frames, np.full(len(frames), row), marker="|", s=25, color=COLORS_MPL[row % len(COLORS_MPL)])
            ax.set(xlabel="source frame", ylabel="stable camera ID", yticks=np.arange(len(ids)), yticklabels=[str(v) for v in ids], title=f"{camera} observed tracks")
            ax.grid(axis="x", alpha=.2)
        timeline = _save_plot(self.output / "images" / f"{node.replace(chr(47), chr(95))}_tracks_timeline.png", plot)
        details = [(f"ID {track_id}", f"{_count(observed[row])} observed frames; source tracklets {value['source_track_ids'][row]}") for row, track_id in enumerate(ids)]
        if confirmed is not None:
            details += [(f"track {track_id} player", _player_summary(np.where(observed[row], confirmed[int(track_id)], -1)))
                        for row, track_id in enumerate(ids)]
        for item in value["tracklet_links"]:
            overlap = (f"overlap span {item['overlap_span_frames']} frames, {item['shared_observation_frames']} shared observations, "
                       f"containment {item['duplicate_containment']:.2f}; ") if item.get("overlap_span_frames") else ""
            details.append((f"link {item['earlier_id']} → {item['later_id']}",
                            f"gap {item['missing_frames']} frames; {overlap}location {item['center_distance_diagonals']:.2f} box diagonals; "
                            f"clothing ΔLab {item['appearance_lab_distance']:.1f}"))
        return [image, timeline], details

    @renders("player_selection", "selected_player_tracks", (2, 3))
    def render_player_selection(self, node: str, camera: str, value: dict[str, Any]) -> RenderResult:
        images, details = self.render_person_tracking(node, camera, value["tracks"])
        details.append(("retained raw observations", str(_count(value["selected"]))))
        details.append(("group observations", str(_count(value["tracks"]["observed"]))))
        details.append(("selection evidence", str(value["diagnostics"])))
        return images, details

    @renders("pose_estimation", "person_poses", (1, 2))
    def render_pose_estimation(self, node: str, camera: str, value: dict[str, Any]) -> RenderResult:
        points = _array(value["uv_px"])[0]
        confidence = _array(value["confidence"])[0]
        observed = _array(value["observed"])[0]
        ids = _array(value["local_track_ids"])[0]
        confirmed = self.player_labels(camera, ids)
        def draw(image: np.ndarray, frame: int) -> None:
            for row, track_id in enumerate(ids):
                if not observed[frame, row]:
                    continue
                global_id = None if confirmed is None else int(confirmed[int(track_id)][frame])
                color = (150, 150, 150) if global_id == -1 else COLORS_BGR[row % len(COLORS_BGR)]
                valid = confidence[frame, row] >= .15
                for a, b in BODY_SKELETON:
                    if valid[a] and valid[b]:
                        cv2.line(image, tuple(np.rint(points[frame, row, a]).astype(int)),
                                 tuple(np.rint(points[frame, row, b]).astype(int)), color, 4)
                for point in points[frame, row, valid]:
                    cv2.circle(image, tuple(np.rint(point).astype(int)), 6, color, -1)
                if valid.any():
                    anchor = tuple(np.rint(points[frame, row, valid][0]).astype(int))
                    label = f"track {track_id}" if global_id is None else (f"excluded track {track_id}" if global_id < 0 else f"player {global_id} / track {track_id}")
                    _text(image, label, anchor, color)
        image = self.sheet(node, camera, draw)
        self.movie(node, camera, draw)
        def plot(ax: Any) -> None:
            for row, track_id in enumerate(ids):
                mean = np.where(observed[:, row], confidence[:, row].mean(-1), np.nan)
                ax.plot(mean, label=f"ID {track_id}", color=COLORS_MPL[row % len(COLORS_MPL)])
            ax.set(xlabel="source frame", ylabel="mean COCO17 confidence", ylim=(0, 1), title=f"{camera} pose output")
            ax.legend()
        timeline = _save_plot(self.output / "images" / f"{camera}_pose_timeline.png", plot)
        return [image, timeline], [(f"ID {track_id}", f"{_count(observed[:, row])} observed pose frames") for row, track_id in enumerate(ids)]

    @renders("player_association", "person_identities", 3)
    def render_player_association(self, node: str, camera: str, value: dict[str, Any]) -> RenderResult:
        tracks, players = _array(value["local_track_ids"]), _array(value["player_ids"])
        details = [(str(camera_id), "; ".join(f"track {int(track)} → {_player_summary(players[row, column])}"
                                              for column, track in enumerate(tracks[row]) if track >= 0))
                   for row, camera_id in enumerate(value["camera_ids"])]
        association = value["diagnostics"].get("association")
        if association is not None:
            details.append(("decision", f"minimum player margin {association['min_player_margin']}; "
                                        f"{len(association['undecided_candidates'])} short undecided segments excluded; "
                                        f"{len(association['handoff_frames'])} handoffs"))
        def plot(ax: Any) -> None:
            # One row per camera-local track, colored by the player it carries at each frame (grey = none).
            labels, rows = [], []
            for row, camera_id in enumerate(value["camera_ids"]):
                for column, track in enumerate(tracks[row]):
                    if track >= 0:
                        labels.append(f"{camera_id}:{int(track)}")
                        rows.append(players[row, column])
            table = np.asarray(rows, np.float64).reshape(len(rows), players.shape[-1])
            palette = plt.get_cmap("tab10").copy()
            palette.set_bad("#e7eaeb")
            ax.imshow(np.ma.masked_less(table, 0), aspect="auto", interpolation="nearest", cmap=palette, vmin=0, vmax=9)
            ax.set(yticks=np.arange(len(labels)), yticklabels=labels, xlabel="source frame", title="Player carried by each camera-local track")
        images = [_save_plot(self.output / "images" / "player_association_table.png", plot, figsize=(10, 6))]
        required = ["court_calibration", "court_side", *(f"player_selection/{camera_id}" for camera_id in self.camera_ids)]
        if all(parent in self.references and not self.stale_dependencies(parent) for parent in required):
            ground_image, comparisons = self.ground_distance_matrix()
            images.append(ground_image)
            details.append(("ground-plane comparison", "bbox footpoints under the adopted court sides; diagnostic, not identity ground truth"))
            details += [(f"{a} ↔ {b}", f"median {distance:.2f} m over {frames} shared observed frames")
                        for a, b, distance, frames in comparisons if distance < 3.5]
        else:
            details.append(("ground-plane comparison", "unavailable: calibration, side, or tracking artifact is missing/stale"))
        return images, details

    def ground_distance_matrix(self) -> tuple[str, list[tuple[str, str, float, int]]]:
        """Compare camera-local bbox footpoints on the court plane of the adopted sides."""
        calibration, _ = self.payload("court_calibration")
        side, _ = self.payload("court_side")
        turns = dict(zip(side["camera_ids"], side["view_half_turns"], strict=True))
        tracks: list[tuple[str, np.ndarray, np.ndarray]] = []
        for view in calibration["calibration"]["views"]:
            camera_id = view["camera"]["camera_id"]
            camera = PinholeCamera(camera_id, *(_array(view["camera"][key]).astype(np.float64)
                                                for key in ("intrinsic", "rotation", "translation"))).half_turned(turns[camera_id])
            selection, _ = self.payload(f"player_selection/{camera_id}")
            tracking = selection["tracks"]
            boxes, observed = _array(tracking["boxes_xyxy"]), _array(tracking["observed"])
            for row, track_id in enumerate(_array(tracking["track_ids"])):
                box = boxes[row]
                ground, hits = camera.backproject_to_plane(np.column_stack(((box[:, 0] + box[:, 2]) / 2, box[:, 3])))
                tracks.append((f"{camera_id}:{int(track_id)}", ground[:, :2], observed[row] & hits))
        count = len(tracks)
        distances: np.ndarray = np.full((count, count), np.nan, np.float64)
        comparisons: list[tuple[str, str, float, int]] = []
        for a in range(count):
            for b in range(a + 1, count):
                if tracks[a][0].split(":")[0] == tracks[b][0].split(":")[0]:
                    continue
                shared = tracks[a][2] & tracks[b][2]
                frames = int(shared.sum())
                if frames < 30:
                    continue
                distance = float(np.median(np.linalg.norm(tracks[a][1][shared] - tracks[b][1][shared], axis=-1)))
                distances[a, b] = distances[b, a] = distance
                comparisons.append((tracks[a][0], tracks[b][0], distance, frames))
        labels = [item[0] for item in tracks]
        def plot(ax: Any) -> None:
            palette = plt.get_cmap("viridis").copy()
            palette.set_bad("#e7eaeb")
            image = ax.imshow(np.ma.masked_invalid(distances), vmin=0, vmax=10, cmap=palette)
            ax.figure.colorbar(image, ax=ax, label="median footpoint distance (m); color clipped at 10")
            ax.set(xticks=np.arange(count), yticks=np.arange(count), xticklabels=labels,
                   yticklabels=labels, title="Cross-camera court-plane footpoint distance")
            ax.tick_params(axis="x", labelrotation=70)
            for a in range(count):
                for b in range(count):
                    if np.isfinite(distances[a, b]):
                        ax.text(b, a, f"{distances[a, b]:.1f}", ha="center", va="center",
                                color="white" if distances[a, b] > 5 else "black", fontsize=8)
        image = _save_plot(self.output / "images" / "player_association_ground_distance.png", plot, figsize=(10, 8))
        return image, comparisons

    @renders("court_side", "court_side", 3)
    def render_court_side(self, node: str, camera: str, value: dict[str, Any]) -> RenderResult:
        turns = value["view_half_turns"]
        cells: list[np.ndarray] = []
        for camera_id, turn in zip(value["camera_ids"], turns, strict=True):
            image = cv2.resize(self.frame(camera_id, 0), (720, 405), interpolation=cv2.INTER_AREA)
            cv2.rectangle(image, (0, 0), (719, 78), (25, 33, 39), -1)
            _text(image, f"{camera_id}: {'180 deg' if turn else '0 deg'}", (20, 49), (70, 220, 255))
            cells.append(image)
        sheet = _save_image(self.output / "images" / "court_side_cameras.png", np.hstack(cells))
        details = [(camera_id, "180°" if turn else "0°") for camera_id, turn in zip(value["camera_ids"], turns, strict=True)]
        details.append(("reference", value["reference_camera"]))
        details.append(("ball evidence", f"{value['frames']} multi-view frames, margin {value['margin']:.3f}"))
        details += [(f"hypothesis {['180°' if t else '0°' for t in item['view_half_turns']]}",
                     f"cost {item['cost']:.3f}, support {item['support']:.3f}") for item in value["hypotheses"]]
        return [sheet], details

    @renders("camera_alignment", "aligned_cameras", 1)
    def render_camera_alignment(self, node: str, camera: str, value: dict[str, Any]) -> RenderResult:
        geometry = value["geometry"]
        if geometry is None:
            return [], [("output", "none (the component published an explicit empty result)")]
        def plot(ax: Any) -> None:
            _court_axes(ax)
            for item, turn in zip(geometry["cameras"], geometry["view_half_turns"], strict=True):
                rotation = _array(item["rotation"])
                translation = _array(item["translation"])
                center = -rotation.T @ translation
                direction = rotation.T @ np.array([0., 0., 1.])
                ax.scatter(center[0], center[1], s=90)
                ax.arrow(center[0], center[1], direction[0] * 3, direction[1] * 3,
                         head_width=.3, length_includes_head=True)
                ax.annotate(f"{item['camera_id']} ({'180°' if turn else '0°'})", center[:2], xytext=(4, 5), textcoords="offset points")
            ax.set_title("Aligned camera centers and view directions")
        image = _save_plot(self.output / "images" / "camera_alignment_topdown.png", plot, figsize=(7, 8))
        return [image], [("reference", geometry["reference_camera"]),
                         ("aligned cameras", ", ".join(geometry["camera_ids"]))]

    @renders("player_triangulation", "player_skeletons", 1)
    def render_player_triangulation(self, node: str, camera: str, value: dict[str, Any]) -> RenderResult:
        skeleton = value["skeleton"]
        if skeleton is None:
            return [], [("output", "none (the component published an explicit empty result)")]
        positions, valid = _array(skeleton["positions"]), _array(skeleton["valid"])
        def plot(ax: Any) -> None:
            _court_axes(ax)
            for player in range(len(positions)):
                joint_mask = valid[player]
                count = joint_mask.sum(-1)
                xy = (positions[player, ..., :2] * joint_mask[..., None]).sum(1)
                xy = np.divide(xy, count[:, None], out=np.zeros_like(xy), where=count[:, None] > 0)
                ax.scatter(xy[count > 0, 0], xy[count > 0, 1], s=5, alpha=.5,
                           color=COLORS_MPL[player % len(COLORS_MPL)], label=f"player {player}")
            ax.set_title("Triangulated player joint centers")
            if len(positions):
                ax.legend()
        image = _save_plot(self.output / "images" / "player_triangulation_topdown.png", plot, figsize=(7, 8))
        details = [(f"player {player}", f"{_count(valid[player])} valid joints across {_count(valid[player].any(-1))} frames")
                   for player in range(len(positions))]
        return [image], details

    @renders("ball_triangulation", "ball_trajectory", 1)
    def render_ball_triangulation(self, node: str, camera: str, value: dict[str, Any]) -> RenderResult:
        ball = value["ball"]
        if ball is None:
            return [], [("output", "none (the component published an explicit empty result)")]
        trajectory = ball["trajectory"]
        positions, valid = _array(trajectory["positions"]), _array(trajectory["valid"])
        def topdown(ax: Any) -> None:
            _court_axes(ax)
            if valid.any():
                dots = ax.scatter(positions[valid, 0], positions[valid, 1], c=positions[valid, 2],
                                  s=12, cmap="viridis", vmin=0, vmax=max(4., float(positions[valid, 2].max())))
                ax.figure.colorbar(dots, ax=ax, label="height (m)")
            ax.set_title("Triangulated ball positions")
        def height(ax: Any) -> None:
            ax.plot(np.arange(len(valid)), masked_trajectory(positions[:, 2], valid), lw=1,
                    marker=".", markersize=2, color=COLORS_MPL[0])
            for start, end in mask_intervals(~valid):
                ax.axvspan(start - .5, end - .5, color="#c5573d", alpha=.15)
            ax.set(xlabel="source frame", ylabel="height (m)", title="Ball height — gaps are missing, never interpolated")
            ax.grid(alpha=.2)
        images = [_save_plot(self.output / "images" / "ball_triangulation_topdown.png", topdown, figsize=(7, 8)),
                  _save_plot(self.output / "images" / "ball_triangulation_height.png", height)]
        return images, [("status", ball["status"]), ("valid frames", f"{_count(valid)}/{len(valid)}"),
                        ("inlier camera observations", str(_count(trajectory["inliers"])))]

    @renders("body_view_selection", "body_view_selection", 1)
    def render_body_view_selection(self, node: str, camera: str, value: dict[str, Any]) -> RenderResult:
        selections = value["selections"]
        def plot(ax: Any) -> None:
            for row, selection in enumerate(selections):
                for request in selection["requests"]:
                    frames = _array(request["source_frames"])
                    ax.plot(frames, np.full(len(frames), row), marker="|", markersize=5,
                            color=COLORS_MPL[row % len(COLORS_MPL)])
            ax.set(xlabel="source frame", ylabel="selected player / camera", yticks=np.arange(len(selections)),
                   yticklabels=[f"{item['person_id']} / {item['camera_id']}" for item in selections],
                   title="GVHMR input view and frame segments")
            ax.grid(axis="x", alpha=.2)
        image = _save_plot(self.output / "images" / "body_view_selection_timeline.png", plot)
        return [image], [(f"player {item['person_id']}", f"{item['camera_id']}; {len(item['requests'])} segments; {sum(item['observed_samples'])} observed samples")
                         for item in selections]

    @renders("hmr2_features", "hmr2_features", 1)
    def render_hmr2_features(self, node: str, camera: str, value: dict[str, Any]) -> RenderResult:
        bodies = value["bodies"]
        def plot(ax: Any) -> None:
            for row, body in enumerate(bodies):
                for segment in body["segments"]:
                    ax.plot(_array(segment["source_frames"]), np.linalg.norm(_array(segment["features"]), axis=1),
                        marker=".", lw=1, color=COLORS_MPL[row % len(COLORS_MPL)],
                        label=f"player {body['person_id']} / {body['camera_id']} / segment {segment['segment_index']}")
            ax.set(xlabel="source frame", ylabel="image feature L2 norm", title="Stored HMR2 image features by body segment")
            if any(body["segments"] for body in bodies):
                ax.legend()
            ax.grid(alpha=.2)
        image = _save_plot(self.output / "images" / "hmr2_feature_norms.png", plot)
        details = [("clip", value["clip_id"])]
        details.extend((f"player {body['person_id']}",
            f"{body['camera_id']}; {len(body['segments'])} segments; {sum(len(s['source_frames']) for s in body['segments'])} feature frames")
            for body in bodies)
        return [image], details

    @renders("gvhmr", "body_parameters", (1, 2))
    def render_gvhmr(self, node: str, camera: str, value: dict[str, Any]) -> RenderResult:
        bodies = value["bodies"]
        def plot(ax: Any) -> None:
            for row, body in enumerate(bodies):
                for segment in body["segments"]:
                    frames = _array(segment["source_frames"])
                    translation = _array(segment["parameters"]["transl"])
                    ax.plot(frames, translation[:, 2], lw=1,
                            color=COLORS_MPL[row % len(COLORS_MPL)], label=f"player {body['person_id']}" if frames[0] == _array(body["segments"][0]["source_frames"])[0] else None)
            ax.set(xlabel="source frame", ylabel="in-camera translation z (m)", title="GVHMR recovered body segments")
            if bodies:
                ax.legend()
            ax.grid(alpha=.2)
        image = _save_plot(self.output / "images" / "gvhmr_segments.png", plot)
        def pose_plot(ax: Any) -> None:
            for row, body in enumerate(bodies):
                for segment in body["segments"]:
                    frames = _array(segment["source_frames"])
                    parameters = segment["parameters"]
                    pose = np.linalg.norm(_array(parameters["body_pose"]), axis=-1)
                    orient = np.linalg.norm(_array(parameters["global_orient"]), axis=-1)
                    color = COLORS_MPL[row % len(COLORS_MPL)]
                    ax.plot(frames, pose, lw=1, color=color, label=f"player {body['person_id']} pose")
                    ax.plot(frames, orient, lw=1, linestyle="--", color=color, label=f"player {body['person_id']} orient")
            ax.set(xlabel="source frame", ylabel="rotation-vector norm (rad)", title="GVHMR body pose and global orientation")
            if bodies:
                handles, labels = ax.get_legend_handles_labels()
                unique = dict(zip(labels, handles, strict=True))
                ax.legend(unique.values(), unique.keys(), ncol=2)
            ax.grid(alpha=.2)
        pose_image = _save_plot(self.output / "images" / "gvhmr_pose_norms.png", pose_plot)
        details = [(f"player {body['person_id']}", f"{body['camera_id']}; {len(body['segments'])} recovered segments") for body in bodies]
        return [image, pose_image], details

    @renders("body_placement", "placed_bodies", 1)
    def render_body_placement(self, node: str, camera: str, value: dict[str, Any]) -> RenderResult:
        players = value["players"]
        if players is None:
            return [], [("output", "none (the component published an explicit empty result)")]
        position, yaw = _array(players["position"]), _array(players["yaw"])
        root_valid, smpl_valid = _array(players["root_valid"]), _array(players["smpl_valid"])
        def plot(ax: Any) -> None:
            _court_axes(ax)
            for player in range(len(position)):
                valid = root_valid[player]
                xy = masked_trajectory(position[player, :, :2], valid)
                ax.plot(xy[:, 0], xy[:, 1], lw=1, marker=".", markersize=2,
                        color=COLORS_MPL[player % len(COLORS_MPL)], label=f"player {player}")
                heading = valid & _array(players["heading_valid"])[player]
                frames = np.flatnonzero(heading)[::max(1, _count(heading) // 20)]
                ax.quiver(position[player, frames, 0], position[player, frames, 1],
                          np.sin(yaw[player, frames]), np.cos(yaw[player, frames]),
                          color=COLORS_MPL[player % len(COLORS_MPL)], scale=24)
            ax.set_title("Placed bodies: root positions and yaw")
            if len(position):
                ax.legend()
        image = _save_plot(self.output / "images" / "body_placement_topdown.png", plot, figsize=(7, 8))
        images = [image]
        if players["vertices_local"] is not None and smpl_valid.any():
            vertices = _array(players["vertices_local"])
            fig = plt.figure(figsize=(8, 7), constrained_layout=True)
            axis = fig.add_subplot(111, projection="3d")
            try:
                for player in range(len(position)):
                    valid_frames = np.flatnonzero(smpl_valid[player])
                    if not len(valid_frames):
                        continue
                    frame = int(valid_frames[len(valid_frames) // 2])
                    sample = vertices[player, frame, ::max(1, vertices.shape[2] // 350)]
                    axis.scatter(sample[:, 0], sample[:, 1], sample[:, 2], s=2,
                                 color=COLORS_MPL[player % len(COLORS_MPL)], label=f"player {player}, frame {frame}")
                axis.set(xlabel="local x (m)", ylabel="local y (m)", zlabel="local z (m)",
                         title="Body placement local SMPL vertex samples")
                axis.legend()
                destination = self.output / "images" / "body_placement_mesh_samples.png"
                fig.savefig(destination, dpi=140)
                images.append(destination.name)
            finally:
                plt.close(fig)
        details = [(f"player {player}", f"{_count(root_valid[player])} valid roots; {_count(smpl_valid[player])} valid SMPL frames")
                   for player in range(len(position))]
        details.append(("local mesh", "present" if players["vertices_local"] is not None else "absent"))
        return images, details

    @renders("scene_assembly", "scene_result", 2)
    def render_scene_assembly(self, node: str, camera: str, value: dict[str, Any]) -> RenderResult:
        positions = _array(value["player_position"])
        player_valid = _array(value["player_valid"])
        ball = _array(value["ball_3d"])
        ball_valid = _array(value["ball_3d_valid"])
        def plot(ax: Any) -> None:
            _court_axes(ax)
            for player in range(len(positions)):
                valid = player_valid[player]
                xy = masked_trajectory(positions[player, :, :2], valid)
                ax.plot(xy[:, 0], xy[:, 1], lw=1.3, marker=".", markersize=2,
                        color=COLORS_MPL[player % len(COLORS_MPL)], label=f"player {player}")
            ax.scatter(ball[ball_valid, 0], ball[ball_valid, 1], s=4, color="#d0aa25", label="ball")
            ax.set_title("Assembled court scene with validity masks")
            ax.legend()
        image = _save_plot(self.output / "images" / "scene_assembly_topdown.png", plot, figsize=(7, 8))
        def quality(ax: Any) -> None:
            masks = np.vstack((player_valid, ball_valid[None]))
            ax.imshow(masks, aspect="auto", interpolation="nearest", cmap="RdYlGn", vmin=0, vmax=1,
                      extent=(-.5, len(ball_valid)-.5, len(masks)-.5, -.5))
            ax.set(xlabel="source frame", yticks=np.arange(len(masks)),
                   yticklabels=[*(f"player {p} root" for p in range(len(player_valid))), "ball 3D"],
                   title="Saved validity — green: valid / red: rejected")
        quality_image = _save_plot(self.output / "images" / "scene_assembly_quality.png", quality)
        return [image, quality_image], [("scene status", str(value["metadata"]["status"])),
                         ("valid ball frames", f"{_count(ball_valid)}/{self.frame_count}"),
                         ("valid player frames", str(_count(player_valid))),
                         ("trajectory policy", "source-frame axis retained; no line across missing frames")]

    @renders("event_detection", "scene_result", 3)
    def render_event_detection(self, node: str, camera: str, value: dict[str, Any]) -> RenderResult:
        events = value["metadata"]["ball_events"]
        kinds = _array(value["ball_event_kind"])
        coverage = _array(value["ball_event_coverage"])
        return [], [
            ("event source", str(events["source"])),
            ("covered frames", f"{_count(coverage)}/{len(coverage)}"),
            *((kind, str(_count(kinds == code))) for code, kind in enumerate(events["classes"])),
        ]

    def build(self) -> Path:
        nodes: list[str] = []
        for name in STANDARD_COMPONENTS:
            scoped = sorted(node for node in self.references if node.split("/")[0] == name)
            nodes += scoped or [name]
        nodes += sorted(set(self.references) - set(nodes))
        cards: list[str] = []
        manifest: dict[str, Any] = {"source": self.source["clip_id"], "scene_index": str(self.index_path), "components": {}}
        for node in nodes:
            if node not in self.references:
                cards.append(f'<section id="{html.escape(node.replace("/", "-"))}" class="missing"><h2>{html.escape(node)}</h2><p>未生成（scene.json に成果物なし。失敗理由は未保存）</p></section>')
                manifest["components"][node] = {"status": "missing"}
                continue
            stale = self.stale_dependencies(node)
            if stale:
                reasons = "; ".join(stale)
                cards.append(f'<section id="{html.escape(node.replace("/", "-"))}" class="missing"><h2>{html.escape(node)}</h2><p>旧入力に依存する成果物。現版の可視化から除外: {html.escape(reasons)}</p></section>')
                manifest["components"][node] = {"status": "stale", "reasons": stale,
                                                 "artifact_id": self.references[node]["artifact_id"]}
                continue
            specification = RENDERERS.get(node.split("/")[0])
            reference = self.references[node]
            if specification is None:
                self.descriptor(node)
                reason = "保存component名は現gallery readerの対象外。履歴artifactを読み替えません。"
                cards.append(f'<section id="{html.escape(node.replace("/", "-"))}" class="missing"><h2>{html.escape(node)}</h2><p>{reason}</p></section>')
                manifest["components"][node] = {"status": "unsupported", "reasons": [reason], "artifact_id": reference["artifact_id"]}
                continue
            schema, versions, _ = specification
            versions = (versions,) if isinstance(versions, int) else versions
            if reference["schema"] != schema or reference["version"] not in versions:
                self.descriptor(node)  # integrity is required even for unsupported history
                reason = f"保存schema {reference['schema']} v{reference['version']} は現gallery readerの対象外。履歴artifactを読み替えません。"
                cards.append(f'<section id="{html.escape(node.replace("/", "-"))}" class="missing"><h2>{html.escape(node)}</h2><p>{html.escape(reason)}</p></section>')
                manifest["components"][node] = {"status": "unsupported", "reasons": [reason], "artifact_id": reference["artifact_id"]}
                continue
            try:
                images, details = self.render(node)
            except FileNotFoundError as error:
                reason = str(error)
                cards.append(f'<section id="{html.escape(node.replace("/", "-"))}" class="missing"><h2>{html.escape(node)}</h2><p>RGB不在 / 図未描画: {html.escape(reason)}</p></section>')
                manifest["components"][node] = {"status": "unavailable", "reasons": [reason], "artifact_id": reference["artifact_id"]}
                continue
            rows = "".join(f"<tr><th>{html.escape(key)}</th><td>{html.escape(value)}</td></tr>" for key, value in details)
            figures = "".join(f'<a href="images/{html.escape(name)}"><img src="images/{html.escape(name)}" alt="{html.escape(node)} visualization"></a>' for name in images)
            movie = self.movies.get(node)
            playback = "" if movie is None else f'<video controls preload="metadata" src="{html.escape(movie)}"></video>'
            cards.append(f'<section id="{html.escape(node.replace("/", "-"))}"><h2>{html.escape(node)}</h2><div class="figures">{figures}</div>{playback}<table>{rows}</table></section>')
            manifest["components"][node] = {"status": "rendered", "images": [f"images/{name}" for name in images],
                                             "video": movie, "details": dict(details), "artifact_id": self.references[node]["artifact_id"]}
        (self.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
        from src.tennis_scene.visualization.review.snapshot import build_snapshot
        snapshot = build_snapshot(self, manifest["components"], online=self.online)
        self.snapshot = snapshot
        (self.output / "review.json").write_text(json.dumps(snapshot, ensure_ascii=False, allow_nan=False))
        static = Path(__file__).resolve().parent / "static"
        for name in ("review.js", "model.mjs", "style.css"):
            shutil.copyfile(static / name, self.output / name)
        inspector = (static / "panel.html").read_text()
        navigation = "".join(f'<a href="#{html.escape(node.replace("/", "-"))}">{html.escape(node)}</a>' for node in nodes if node in self.references)
        page = f'''<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Component review — {html.escape(self.source['clip_id'])}</title>
<style>body{{font:16px system-ui,sans-serif;color:#182631;background:#f2f5f5;margin:0}}header{{background:#19333d;color:white;padding:24px 3vw}}h1{{margin:0 0 6px}}nav{{display:flex;gap:8px;flex-wrap:wrap;padding:14px 3vw;background:white;position:sticky;top:0;z-index:2;box-shadow:0 2px 8px #0002}}nav a{{color:#245d70;text-decoration:none;font-size:13px;padding:4px 8px;border-radius:8px;background:#e8f1f2}}main{{padding:20px 3vw}}section{{background:white;border-radius:12px;margin:0 0 24px;padding:20px;box-shadow:0 2px 10px #0001}}section.missing{{opacity:.58}}h2{{margin:0 0 16px;font-size:22px}}.figures{{display:flex;gap:12px;overflow-x:auto;align-items:flex-start}}.figures a{{flex:0 0 auto;max-width:100%}}img{{width:min(100%,720px);max-height:620px;object-fit:contain;border:1px solid #d7e1e4;border-radius:8px}}video{{display:block;width:min(100%,1280px);margin-top:16px;border-radius:8px}}table{{border-collapse:collapse;margin-top:14px;max-width:100%}}th,td{{border-bottom:1px solid #e3e9eb;padding:6px 14px 6px 0;text-align:left;vertical-align:top}}th{{color:#536a72;white-space:nowrap}}</style>
<header><h1>Component review</h1><div>{html.escape(self.source['clip_id'])} · {len(self.references)} 保存index採用artifact · {self.frame_count} source frames</div><small>各panelは保存済みcomponent出力から生成。画像をクリックすると原寸で開きます。未生成componentは明示します。</small></header>
<link rel="stylesheet" href="style.css">
<nav><a href="#dataset-overview">Source / 採用 / 品質</a>{navigation}</nav><main>{inspector}{''.join(cards)}</main>
<script id="review-data" type="application/json">{json.dumps(snapshot, ensure_ascii=False, allow_nan=False).replace('<', chr(92) + 'u003c')}</script>
<script type="module" src="review.js"></script></html>'''
        destination = self.output / "index.html"
        destination.write_text(page)
        return destination
