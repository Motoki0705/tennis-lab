"""Render pinned validation windows with four original views and three body states."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import av
import cv2
import numpy as np
import torch
from compare_validation import sha256
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from turn2_validation import read
from turn3_validation import specifications

from src.submodules.vendor.gvhmr.body_model import load_smpl_faces
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.provenance.source_identity import source_digests
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec, unpack_value
from src.tennis_scene.pipeline.storage.scene_index import read_component_descriptor
from src.tennis_scene.player_motion_refinement.component import refine_player_motion
from src.tennis_scene.player_motion_refinement.contracts import Origin
from src.tennis_scene.player_motion_refinement.geometry import load_geometry
from src.tennis_scene.player_motion_refinement.storage import read_motion
from src.tennis_scene.player_motion_refinement.v5_replay import (
    EVALUATION_SHA256,
    FACES_SHA256,
    load_replay,
    read_manifest,
)
from src.tennis_scene.visualization.blender.export.pointcache import read_pc2
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import json_value, write_json_atomic
from src.utils.rendering.court_renderer import CourtRenderer
from src.utils.rendering.mesh_renderer import MeshRenderer
from src.utils.video.reader import RandomAccessVideoReader, probe_video_info
from src.utils.video.writer import VideoWriter

ROOT = Path(__file__).resolve().parent
FPS = Fraction(60000, 1001)
CONTEXT = 30
SIZE = (1920, 1008)
SOURCE_TILE = (459, 258)
BODY_TILE = (616, 420)
E6_RECEIPT_SHA = "3249ca831da21bdd2180797e6717f389fca57cde34def3b46687a6383e3f62fc"
PC2_RECEIPT_SHA = "7d29b794c61948c725c81b16dce83940ec03f5d1524ccf8e33b1c931e5d1ef9c"
PC2_PLAYER_SHA = "1498403a9c2abe4bf8d934205befcd2915726503fd70a6b6e08a98c44dcb299e"
CONDITIONS = {"E0": "RAW", "E5": "CANDIDATE", "E6": "REFERENCE"}
FIELDS = ("root", "heading", "pose")
BG, TILE = (20, 18, 16), (39, 34, 28)
TEXT, MUTED = (240, 242, 243), (181, 176, 169)
INTERPOLATED, CORRECTED, FOCUS, PC2_COLOR = (
    (184, 236, 88),
    (238, 178, 137),
    (68, 215, 255),
    (150, 161, 255),
)
ORIGIN_DISPLAY = {
    Origin.observed_supported: ("observed", TEXT),
    Origin.interpolated: ("interpolated", INTERPOLATED),
    Origin.corrected: ("corrected", CORRECTED),
    Origin.unavailable: ("unavailable", MUTED),
    Origin.recovered: ("recovered", TEXT),
    Origin.predicted: ("predicted", MUTED),
}


@dataclass(frozen=True)
class Window:
    name: str
    clip: str
    player: int
    first: int
    last: int
    poster: int
    caption: str
    review: str

    @property
    def clip_id(self):
        return f"video_000/clip_{self.clip}"

    def frames(self, preview):
        context = 0 if preview else CONTEXT
        return np.arange(self.first - context, self.last + 1 + context, dtype=np.int64)


WINDOWS = (
    Window(
        "01-033-p5-gap",
        "033",
        5,
        363,
        372,
        366,
        "Eight missing meshes | compare the transitions at both gap boundaries",
        "f364–371の8 frame。E0のmesh消失とE5/E6のpose補完、肩・手首、区間端の連続性。",
    ),
    Window(
        "02-023-p6-turn",
        "023",
        6,
        1333,
        1352,
        1344,
        "Supported turn | compare timing, amplitude and stance",
        "正式な幾何参照が支持する旋回。E5/E6で向きの立ち上がり、ピーク、足の運びを比べる。",
    ),
    Window(
        "03-023-p4-heading-improves",
        "023",
        4,
        1568,
        1572,
        1570,
        "Large heading discrepancy | inspect the remaining difference",
        "A2で円周差が下がった例。E6の回転が映像に近づくか、大きい差が残るか。",
    ),
    Window(
        "04-023-p4-heading-worsens",
        "023",
        4,
        1273,
        1277,
        1275,
        "Heading discrepancy increases | compare with the camera images",
        "A2で円周差が増えた比較窓。同じplayerのE0/E5とE6を映像に照らす。",
    ),
    Window(
        "05-012-p3-fast-change",
        "012",
        3,
        781,
        787,
        785,
        "Abrupt heading change | check delayed or intermediate poses",
        "大きな急変。ID接戦と参照不足を伴う。E6の中間姿勢と遅れを確認。",
    ),
    Window(
        "06-012-p3-spread-change",
        "012",
        3,
        270,
        280,
        276,
        "Turn spread over time | check the heading reached after the change",
        "E6の最大stepが小さくなり変化が分散した例。終点で到達する向きも比べる。",
    ),
    Window(
        "07-022-p20-reappearance",
        "022",
        20,
        318,
        320,
        319,
        "First observation after absence | check where the mesh resumes",
        "片側が観測されない先頭側の欠落。観測前の補完がなく、meshが再観測後に現れるか。",
    ),
    Window(
        "08-024-p1-blender-pc2",
        "024",
        1,
        228,
        230,
        229,
        "Blender export PC2 | compare vertex interpolation and E5 body regeneration",
        "f229のPC2頂点線形補間による収縮と、E5のSMPL再生成を比較。E0内の小窓が既定PC2。",
    ),
)


def checked(root, ref):
    path = (root / ref["path"]).resolve()
    if not path.is_relative_to(root) or sha256(path) != ref["sha256"]:
        raise ValueError(f"Unexpected pinned file {ref['path']}")
    return path


def adopted_boxes(benchmark, observation_root, entry, clip):
    index_path = checked(benchmark, entry["index"])
    index = read(index_path)
    ref = index["artifacts"]["multiview_scene_inputs"]
    frozen = read_component_descriptor(
        index_path.parent,
        ref,
        node="multiview_scene_inputs",
        source_sha256=entry["source_sha256"],
    )
    payload, arrays = frozen["payload"], frozen["arrays"]
    directory = (index_path.parent / ref["path"]).parent
    ids = unpack_value(payload["people"]["grouped"]["identities"], directory, arrays)
    rows = unpack_value(payload["people"]["source_rows"], directory, arrays)
    np.testing.assert_array_equal(ids, clip.inputs.player_ids)
    timeline = clip.inputs.support.timeline
    if rows.shape != (len(ids), len(timeline.camera_ids), len(timeline.frames)):
        raise ValueError("Unexpected detection camera/source-row axis")
    clip_id = Path(entry["clip_id"])
    root = (
        observation_root
        / clip_id.parent
        / "clips"
        / clip_id.name
        / "annotations/tennis_scene"
    ).resolve()
    obs_index = read(root / "scene.json")
    if (
        obs_index["source_sha256"] != entry["source_sha256"]
        or document_digest(obs_index["source"]) != entry["source_sha256"]
    ):
        raise ValueError("Original detections use a different video")
    result = np.full((*rows.shape, 4), np.nan, dtype=np.float32)
    for view, camera in enumerate(timeline.camera_ids):
        node = f"person_detection/{camera}"
        pinned = payload["pins"]["observations"][node]
        if obs_index["artifacts"][node] != pinned:
            raise ValueError(f"Different detection artifact for {camera}")
        obs = read_component_descriptor(
            root, pinned, node=node, source_sha256=entry["source_sha256"]
        )
        detection = ArtifactCodec(PersonDetectionOutput).load(
            obs["payload"], (root / pinned["path"]).parent, obs["arrays"]
        )
        if (
            (pinned["schema"], pinned["version"]) != ("person_detections", 2)
            or obs["status"] != "complete"
            or detection.camera_id != camera
            or detection.source_rows is None
            or len(detection.frame_offsets) != len(timeline.frames) + 1
        ):
            raise ValueError("Detections lack verified source rows and offsets")
        player, frame = np.nonzero(rows[:, view] >= 0)
        assigned = rows[player, view, frame]
        locations = np.searchsorted(detection.source_rows, assigned)
        if (
            np.any(locations < detection.frame_offsets[frame])
            or np.any(locations >= detection.frame_offsets[frame + 1])
            or not np.array_equal(detection.source_rows[locations], assigned)
        ):
            raise ValueError(
                f"Assigned bbox does not belong to its source frame: {camera}"
            )
        result[player, view, frame] = detection.boxes_xyxy[locations]
    return result


def motion_slice(motion, target, frames):
    player = int(np.flatnonzero(motion.player_ids == target).item())
    if frames[0] < 0 or frames[-1] >= len(motion.timeline.frames):
        raise ValueError("Review frames exceed the pinned source clip")
    np.testing.assert_array_equal(motion.timeline.frames[frames], frames)
    valid = motion.state.mesh_valid[player, frames]
    vertices = np.zeros(
        (len(frames), motion.provenance.body_model.vertex_count, 3), np.float32
    )
    vertices[valid] = motion.mesh_court(player, frames[valid])
    return {
        "vertices": vertices,
        "valid": valid,
        "origins": np.stack(
            [getattr(motion.state, key).origin[player, frames] for key in FIELDS],
            axis=-1,
        ),
        "heading": motion.forward_heading_rad[player, frames],
        "root": motion.state.root_m[player, frames],
    }


def load_pc2(bundle, entry, e0, frames, faces):
    manifest = read(bundle / "manifest.json", PC2_RECEIPT_SHA)
    if (
        manifest["num_frames"] != entry["clip_frame_half_open"][1]
        or Fraction(manifest["fps"]).limit_denominator(1_000_000) != FPS
        or manifest["player_max_gap_frames"] != 12
        or sha256(Path(manifest["source"]["scene"])) != entry["scene"]["sha256"]
    ):
        raise ValueError("Existing Blender bundle differs from the pinned 024 scene")
    record = next(row for row in manifest["players"] if row["track_id"] == 1)
    path = bundle / record["pc2"]
    if sha256(path) != PC2_PLAYER_SHA:
        raise ValueError("Default Blender PC2 differs from the D0 artifact")
    np.testing.assert_array_equal(
        np.load(bundle / manifest["smpl_faces"], allow_pickle=False), faces
    )
    vertices, start, step = read_pc2(path)
    if (start, step) != (0, 1) or record["filled_frames"] != [229]:
        raise ValueError("PC2 samples do not correspond to the original 024 frames")
    visibility = np.load(bundle / manifest["player_valid"], allow_pickle=False)[
        record["index"]
    ]
    expected = np.ones(len(vertices), dtype=bool)
    expected[record["invalid_frames"]] = False
    np.testing.assert_array_equal(visibility, expected)
    np.testing.assert_allclose(
        vertices[frames[e0["valid"]]],
        e0["vertices"][e0["valid"]],
        atol=2e-5,
        rtol=0,
    )
    edges = np.unique(
        np.sort(np.concatenate((faces[:, :2], faces[:, 1:], faces[:, [0, 2]])), axis=1),
        axis=0,
    )
    length = np.linalg.norm(np.diff(vertices[228:231, edges], axis=2)[:, :, 0], axis=-1)
    reference = (length[0] + length[2]) * 0.5
    positive = reference > 0
    ratio = float(np.median(length[1, positive] / reference[positive]))
    if not np.isclose(ratio, 0.595, atol=0.002):
        raise ValueError("PC2 no longer reproduces the documented mesh shrinkage")
    return {
        "vertices": vertices[frames],
        "valid": visibility[frames],
        "filled_frames": record["filled_frames"],
        "median_edge_length_ratio_229": ratio,
        "manifest_sha256": PC2_RECEIPT_SHA,
        "pc2_sha256": PC2_PLAYER_SHA,
    }


def fixed_court_camera(sequences):
    vertices = np.concatenate([s["vertices"][s["valid"]] for s in sequences])
    if not len(vertices):
        raise ValueError("The comparison window contains no valid target mesh")
    centre = np.r_[np.median(vertices[..., :2].reshape(-1, 2), axis=0), 1.0]
    outward = np.array([-0.57, -0.76, 0.31])
    outward /= np.linalg.norm(outward)
    depth = -outward
    right = np.cross(depth, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    rotation = np.stack((right, np.cross(depth, right), depth))
    translation = -rotation @ (centre + outward * 36.0)
    camera_vertices = vertices.astype(np.float64) @ rotation.T + translation
    if camera_vertices[..., 2].min() <= 0:
        raise ValueError("Virtual camera has subject vertices behind it")
    envelope = np.max(
        np.abs(camera_vertices[..., :2] / camera_vertices[..., 2, None]), axis=(0, 1)
    )
    half = np.array(BODY_TILE, dtype=np.float64) / 2.0
    focal = min(36.0 * 190.0, float(np.min(0.89 * half / envelope)))
    intrinsic = np.array(
        [[focal, 0.0, half[0]], [0.0, focal, half[1]], [0.0, 0.0, 1.0]]
    )
    return PinholeCamera("fixed-court-view", intrinsic, rotation, translation)


def court_background(camera):
    w, h = BODY_TILE
    color = "#202a31"
    figure = Figure(figsize=(w / 100, h / 100), dpi=100, facecolor=color)
    canvas = FigureCanvasAgg(figure)
    axis = figure.add_axes((0, 0, 1, 1), facecolor=color)
    court = CourtRenderer()
    uv, front = camera.project(court.get_court_keypoints_3d())
    if not front.all():
        raise ValueError("The virtual court is behind the camera")
    court.render_projected_2d(
        axis,
        uv,
        front,
        view_bounds=(0, w, 0, h),
        show_keypoints=False,
        line_color="#a0b6be",
        line_width=1.6,
        visible_line_alpha=0.54,
    )
    axis.set(xlim=(0, w), ylim=(h, 0))
    axis.set_axis_off()
    canvas.draw()
    image = cv2.cvtColor(np.asarray(canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)
    figure.clear()
    if image.shape != (h, w, 3):
        raise ValueError("Rendered virtual court has an unexpected size")
    return image


def label(image, value, x, y, size=0.55, color=TEXT, weight=1):
    cv2.putText(
        image,
        value,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        size,
        color,
        weight,
        cv2.LINE_AA,
    )


def camera_tile(reader, frame, boxes, ids, target, ambiguous, size):
    source = reader.read(frame)
    if tuple(source.shape[:2][::-1]) != size:
        raise ValueError("Video frame disagrees with the replay size")
    w, h = SOURCE_TILE
    image = cv2.resize(source, SOURCE_TILE, interpolation=cv2.INTER_AREA)
    scale = np.array([w / size[0], h / size[1]] * 2)
    rows = sorted(
        zip(ids, boxes, ambiguous, strict=True), key=lambda row: row[0] == target
    )
    for player, xyxy, uncertain in rows:
        if not np.isfinite(xyxy).all():
            continue
        x0, y0, x1, y1 = np.round(xyxy * scale).astype(int)
        color = FOCUS if player == target else (245, 214, 158)
        cv2.rectangle(image, (x0, y0), (x1, y1), (15, 15, 15), 4)
        cv2.rectangle(image, (x0, y0), (x1, y1), color, 2)
        value = f"P{player}" + ("?" if uncertain else "")
        (text_width, _), _ = cv2.getTextSize(value, cv2.FONT_HERSHEY_SIMPLEX, 0.49, 1)
        tag_width = text_width + 7
        left = int(np.clip(x0, 0, w - tag_width))
        bottom = int(np.clip(y0, 20, h))
        cv2.rectangle(image, (left, bottom - 19), (left + tag_width, bottom), BG, -1)
        label(image, value, left + 3, bottom - 4, 0.49, color)
    return image


def body_image(renderer, camera, background, vertices, color):
    camera_vertices = vertices @ camera.rotation.T + camera.translation
    return renderer.render_overlay(
        background,
        camera_vertices,
        camera.intrinsic,
        color=tuple(c / 255 for c in color),
        alpha=1.0,
    )


def body_tile(renderer, camera, background, shot, offset):
    fields = tuple(Origin(i) for i in shot["origins"][offset])
    valid = shot["valid"][offset]
    color = INTERPOLATED if Origin.interpolated in fields else (225, 217, 204)
    panel = background.copy()
    if valid:
        panel = body_image(renderer, camera, panel, shot["vertices"][offset], color)
    angle = shot["heading"][offset]
    if np.isfinite(angle) and valid:
        first = np.r_[shot["root"][offset, :2], 0.04]
        last = first + 0.52 * np.array([np.cos(angle), np.sin(angle), 0.0])
        uv, front = camera.project(np.stack((first, last)))
        if front.all():
            u, v = np.round(uv).astype(int)
            cv2.arrowedLine(
                panel, tuple(u), tuple(v), (16, 18, 21), 6, cv2.LINE_AA, tipLength=0.28
            )
            cv2.arrowedLine(
                panel, tuple(u), tuple(v), FOCUS, 2, cv2.LINE_AA, tipLength=0.28
            )
    if not valid:
        label(panel, "MESH UNAVAILABLE", 32, 197, 0.92, MUTED, 2)
    value = (
        f"Heading {np.rad2deg(angle):+.1f} deg"
        if np.isfinite(angle)
        else "Heading unavailable"
    )
    cv2.rectangle(panel, (14, 12), (220, 43), BG, -1)
    label(panel, value, 23, 33, 0.53)
    return panel, fields


def insert_pc2(panel, renderer, camera, base, pc2, i, frame):
    small = body_image(renderer, camera, base, pc2["vertices"][i], PC2_COLOR)
    small = cv2.resize(small, (220, 150), interpolation=cv2.INTER_AREA)
    x, y = 12, 256
    panel[y : y + 150, x : x + 220] = small
    filled = frame in pc2["filled_frames"]
    border = PC2_COLOR if filled else MUTED
    cv2.rectangle(panel, (x, y), (x + 220, y + 150), border, 2)
    cv2.rectangle(panel, (x + 1, y + 1), (x + 219, y + 23), BG, -1)
    label(
        panel,
        "PC2  |  VERTEX FILL" if filled else "PC2  |  SAVED",
        x + 8,
        y + 17,
        0.46,
        border,
    )


def pc2_still(path, renderer, camera, background, pc2, candidate, offset):
    width, height = BODY_TILE
    image = np.full((height + 91, 2 * width + 36, 3), BG, dtype=np.uint8)
    left = body_image(renderer, camera, background, pc2["vertices"][offset], PC2_COLOR)
    right, _ = body_tile(renderer, camera, background, candidate, offset)
    image[76 : 76 + height, 12 : 12 + width] = left
    image[76 : 76 + height, width + 24 : 2 * width + 24] = right
    ratio = pc2["median_edge_length_ratio_229"]
    label(image, "clip_024  /  P1  /  f229  /  IDENTICAL COURT CAMERA", 12, 30, 0.8)
    label(
        image,
        f"DEFAULT PC2 VERTEX FILL  ({ratio:.1%} median edge length)",
        12,
        63,
        0.59,
        PC2_COLOR,
    )
    label(
        image,
        "E5 SMPL REGENERATION  /  POSE INTERPOLATED",
        width + 24,
        63,
        0.59,
        INTERPOLATED,
    )
    if not cv2.imwrite(str(path), image):
        raise ValueError("Cannot write the f229 PC2 comparison still")


def compose(
    window, frame, i, readers, clip, boxes, shots, renderer, camera, background, pc2
):
    width, height = SIZE
    image = np.full((height, width, 3), BG, dtype=np.uint8)
    timeline = clip.inputs.support.timeline
    ids = clip.inputs.player_ids
    tracks = clip.inputs.support.tracks
    active = window.first <= frame <= window.last
    title = f"clip_{window.clip}   /   P{window.player}   /   CLIP FRAME {frame:05}"
    label(image, title, 24, 43, 1.05, FOCUS if active else TEXT, 2)
    label(image, "VALIDATION   /   60000/1001 FPS", 1476, 41, 0.65, MUTED)
    label(image, window.caption, 25, 82, 0.69, TEXT)
    for view, reader in enumerate(readers):
        x, y = 24 + view * 471, 129
        original = timeline.source_frames[frame, view]
        label(
            image,
            f"{timeline.camera_ids[view].upper()}     RECORDING FRAME {original}",
            x,
            119,
        )
        video = clip.source["videos"][view]
        tile = camera_tile(
            reader,
            frame,
            boxes[:, view, frame],
            ids,
            window.player,
            tracks.identity_ambiguous[:, frame],
            (video["width"], video["height"]),
        )
        image[y : y + SOURCE_TILE[1], x : x + SOURCE_TILE[0]] = tile
    label(image, "3D COURT VIEW    /    SAME CAMERA AND SCALE", 24, 424, 0.64, MUTED)
    label(
        image,
        "Gold = target    |    ?  ID ambiguous    |    Green = interpolated",
        1208,
        424,
        0.54,
        MUTED,
    )
    for panel_index, (key, name) in enumerate(CONDITIONS.items()):
        x, y = 24 + panel_index * 628, 485
        label(image, f"{key}   {name}    /    P{window.player}", x, 467, 0.84, TEXT, 2)
        panel, fields = body_tile(renderer, camera, background, shots[key], i)
        if key == "E0" and pc2 is not None and 228 <= frame <= 230 and pc2["valid"][i]:
            insert_pc2(panel, renderer, camera, background, pc2, i, frame)
        image[y : y + BODY_TILE[1], x : x + BODY_TILE[0]] = panel
        for j, (field, state) in enumerate(zip(FIELDS, fields, strict=True)):
            xx = x + j * 205
            cv2.rectangle(image, (xx, 915), (xx + 198, 968), TILE, -1)
            text, color = ORIGIN_DISPLAY[state]
            label(image, field.upper(), xx + 11, 934, 0.45, MUTED)
            label(image, text, xx + 11, 957, 0.63, color)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_back(path, expected, poster=None):
    started = perf_counter()
    count = 0
    with av.open(str(path)) as container:
        (stream,) = container.streams.video
        stream.codec_context.thread_count = 2
        if stream.average_rate != FPS or (stream.width, stream.height) != SIZE:
            raise ValueError(f"{path.name}: encoded rate or canvas is incorrect")
        for count, frame in enumerate(container.decode(stream), start=1):
            if (frame.width, frame.height) != SIZE or frame.pts * frame.time_base != (
                count - 1
            ) / FPS:
                raise ValueError(
                    f"{path.name}: bad frame shape or native PTS at {count}"
                )
            if (
                poster is not None
                and count - 1 == poster[0]
                and not cv2.imwrite(str(poster[1]), frame.to_ndarray(format="bgr24"))
            ):
                raise ValueError(f"Cannot write decoded still {poster[1]}")
    if count != expected:
        raise ValueError(f"{path.name}: decoded {count} instead of {expected} frames")
    return {
        "file": path.name,
        "decoded_frames": count,
        "fps": str(FPS),
        "resolution": list(SIZE),
        "all_native_pts_exact": True,
        "sha256": sha256(path),
        "decode_s": perf_counter() - started,
    }


def write_window(
    stage, args, entry, clip, boxes, readers, window, shots, renderer, combined
):
    started = perf_counter()
    frames = window.frames(args.preview)
    pc2 = None
    if window.clip == "024":
        pc2 = load_pc2(args.pc2, entry, shots["E0"], frames, renderer.faces)
    camera = fixed_court_camera([*shots.values(), *([pc2] if pc2 else [])])
    background = court_background(camera)
    out = stage / f"{window.name}.mp4"
    with VideoWriter(out, fps=float(FPS), crf=19) as writer:
        for i, frame in enumerate(frames):
            rgb = compose(
                window,
                int(frame),
                i,
                readers,
                clip,
                boxes,
                shots,
                renderer,
                camera,
                background,
                pc2,
            )
            writer.write_frame(rgb)
            combined.write_frame(rgb)
    render_s = perf_counter() - started
    poster = stage / f"{window.name}-f{window.poster:04}.png"
    verified = read_back(out, len(frames), (window.poster - frames[0], poster))
    timeline = clip.inputs.support.timeline
    record = {
        **verified,
        "clip_id": window.clip_id,
        "raw_player_id": window.player,
        "focus_frames_inclusive": [window.first, window.last],
        "clip_frames_inclusive": [int(frames[0]), int(frames[-1])],
        "source_recording_frames_inclusive": dict(
            zip(
                timeline.camera_ids,
                timeline.source_frames[frames[[0, -1]]].T.tolist(),
                strict=True,
            )
        ),
        "review": window.review,
        "poster": poster.name,
        "poster_sha256": sha256(poster),
        "render_and_encode_s": render_s,
        "camera": {
            "intrinsic": camera.intrinsic.tolist(),
            "rotation": camera.rotation.tolist(),
            "translation": camera.translation.tolist(),
        },
        "conditions": {
            key: {
                "mesh_valid_clip_frames": frames[shot["valid"]].tolist(),
                "interpolated_clip_frames": {
                    field: frames[shot["origins"][:, j] == Origin.interpolated].tolist()
                    for j, field in enumerate(FIELDS)
                },
            }
            for key, shot in shots.items()
        },
    }
    if pc2:
        record["blender_default_pc2"] = {
            k: v for k, v in pc2.items() if k not in ("vertices", "valid")
        }
        filename = "024-f0229-pc2-vs-e5.png"
        offset = int(np.flatnonzero(frames == 229).item())
        if (
            shots["E0"]["valid"][offset]
            or not shots["E5"]["valid"][offset]
            or shots["E5"]["origins"][offset, FIELDS.index("pose")]
            != Origin.interpolated
        ):
            raise ValueError(
                "The f229 reference no longer shows the intended 024 contrast"
            )
        pc2_still(
            stage / filename, renderer, camera, background, pc2, shots["E5"], offset
        )
        record["blender_default_pc2"]["still"] = filename
        record["blender_default_pc2"]["still_sha256"] = sha256(stage / filename)
    print(
        f"{out.name}: {len(frames)} frames, render {render_s:.2f} s, "
        f"decode {verified['decode_s']:.2f} s",
        flush=True,
    )
    return record


def motion_sequences(args, clip, windows, model, configs, e6_root, e6_ref):
    result = {w: {} for w in windows}
    for key in CONDITIONS:
        motion = (
            read_motion(
                e6_root / clip.inputs.support.timeline.clip_id / key,
                ArtifactRef(**e6_ref),
            )
            if key == "E6"
            else refine_player_motion(clip.inputs, model, configs[key])
        )
        if motion.config != configs[key] or motion.provenance != clip.inputs.provenance:
            raise ValueError(f"Unmatched {key} artifact for {motion.timeline.clip_id}")
        np.testing.assert_array_equal(
            motion.timeline.source_frames, clip.inputs.support.timeline.source_frames
        )
        np.testing.assert_array_equal(motion.player_ids, clip.inputs.player_ids)
        if key == "E0":
            np.testing.assert_array_equal(
                motion.state.mesh_valid, clip.inputs.raw.mesh_valid
            )
        for window, shots in result.items():
            shots[key] = motion_slice(
                motion, window.player, window.frames(args.preview)
            )
        del motion
    return result


def save_windows(args, stage):
    started = perf_counter()
    benchmark = args.benchmark.resolve()
    manifest = read_manifest(benchmark, ROOT / "evaluation-manifest.json")
    validation = set(manifest["splits"]["val"])
    clips = {
        e["clip_id"]: e
        for e in manifest["clips"]
        if e["split"] == "val" and e["clip_id"] in validation
    }
    windows = WINDOWS[-1:] if args.preview else WINDOWS
    wanted = tuple(dict.fromkeys(w.clip_id for w in windows))
    if not set(wanted) <= clips.keys():
        raise ValueError("All review windows must belong to frozen validation")
    if sha256(args.faces) != FACES_SHA256:
        raise ValueError("The renderer must use the vetted SMPL faces")
    configs = specifications()
    e6_root = ROOT / "turn3-e6-cli"
    e6 = read(e6_root / "metrics.json", E6_RECEIPT_SHA)
    receipts = {row["clip_id"]: row for row in e6["clips"]}
    if (
        e6["split"] != "val"
        or set(e6["clip_ids"]) != validation
        or e6["configurations"] != {"E6": json_value(configs["E6"])}
        or e6["code_sha256"] != document_digest(source_digests(Path("src")))
        or e6["evaluation_manifest_sha256"] != EVALUATION_SHA256
    ):
        raise ValueError(
            "Saved E6 results do not match the frozen validation configuration"
        )
    renderer = MeshRenderer(load_smpl_faces(args.faces.resolve()))
    records = []
    setup = {}
    model = None
    with VideoWriter(stage / "all-windows.mp4", fps=float(FPS), crf=19) as combined:
        for clip_id in wanted:
            tick = perf_counter()
            entry = clips[clip_id]
            clip = load_replay(
                benchmark, entry, args.tracks, e6["code_commit"], e6["code_sha256"]
            )
            if model is None:
                model = load_geometry(
                    clip.body_spec,
                    args.faces.resolve(),
                    expected_faces_sha256=FACES_SHA256,
                )
            boxes = adopted_boxes(benchmark, args.observations, entry, clip)
            trace = read(e6_root / receipts[clip_id]["metrics"])
            e6_ref = trace["conditions"]["E6"]["artifact"]
            sequences = motion_sequences(
                args,
                clip,
                [w for w in windows if w.clip_id == clip_id],
                model,
                configs,
                e6_root,
                e6_ref,
            )
            paths = [checked(benchmark, v) for v in entry["cameras"]]
            for path, video in zip(paths, clip.source["videos"], strict=True):
                info = probe_video_info(path)
                if Fraction(info.fps).limit_denominator(1_000_000) != FPS or (
                    info.width,
                    info.height,
                    info.frame_count,
                ) != (video["width"], video["height"], video["num_frames"]):
                    raise ValueError(
                        f"Native video header disagrees with frozen input {path.name}"
                    )
            setup[clip_id] = perf_counter() - tick
            print(f"{clip_id}: verified setup {setup[clip_id]:.2f} s", flush=True)
            with ExitStack() as stack:
                readers = [
                    stack.enter_context(RandomAccessVideoReader(p)) for p in paths
                ]
                for window, shots in sequences.items():
                    record = write_window(
                        stage,
                        args,
                        entry,
                        clip,
                        boxes,
                        readers,
                        window,
                        shots,
                        renderer,
                        combined,
                    )
                    records.append({**record, "E6_artifact_sha256": e6_ref["sha256"]})
    expected = sum(row["decoded_frames"] for row in records)
    evidence = {
        "split": "val",
        "preview": args.preview,
        "code_commit": e6["code_commit"],
        "code_sha256": e6["code_sha256"],
        "script_sha256": sha256(Path(__file__)),
        "evaluation_manifest_sha256": EVALUATION_SHA256,
        "benchmark_manifest_sha256": e6["benchmark_manifest_sha256"],
        "faces_sha256": FACES_SHA256,
        "E6_receipt_sha256": E6_RECEIPT_SHA,
        "videos": records,
        "verified_clip_setup_s": setup,
        "combined": read_back(stage / "all-windows.mp4", expected),
    }
    evidence["elapsed_s"] = perf_counter() - started
    write_json_atomic(stage / "verification.json", json_value(evidence))
    render_readme(stage, evidence)
    print(
        f"Verified {len(records)} windows and the combined {expected} frames at "
        f"{FPS} FPS in {evidence['elapsed_s']:.2f} s",
        flush=True,
    )


def render_readme(directory, evidence):
    lines = [
        "# validationの人物motion比較動画",
        "",
        "上段は同期4視点とv5でraw player IDに結合済みの検出bbox。金枠が比較対象、? がID接戦。",
        "各視点の収録元frameと共通のclip内frameを表示した。下段の3DはE0・E5・E6で同一カメラ・縮尺。",
        "root・heading・poseの出所を表示し、緑の身体は補間したfieldを含む。床面の矢印は各構成のheading。",
        "024のE0内の小窓は既定Blender exportのPC2を同じカメラから縮小表示した。",
        "f229は[PC2とE5の等倍比較](024-f0229-pc2-vs-e5.png)でも確認できる。",
        "",
        f"[全窓を連続再生](all-windows.mp4)（{evidence['combined']['decoded_frames']} frame）",
        "",
        "| 動画 | 対象・clip内frame | 見る箇所 | 静止画 |",
        "|---|---|---|---|",
    ]
    for row in evidence["videos"]:
        low, high = row["clip_frames_inclusive"]
        target = (
            f"{row['clip_id'].split('/')[-1]} P{row['raw_player_id']} f{low}–{high}"
        )
        lines.append(
            f"| [{row['file']}]({row['file']}) | {target} | "
            f"{row['review']} | [静止画]({row['poster']}) |"
        )
    lines += [
        "",
        "各MP4と連結版を全frame復号し、1920×1008、60000/1001 fps、"
        "frame数と全PTSの等間隔を検証した。動画SHA-256、収録元frame、"
        "各方式が補完したfieldとframe、実行時間は[読み戻し記録](verification.json)。",
    ]
    (directory / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("benchmark", "tracks", "observations", "faces", "pc2", "output"):
        parser.add_argument(f"--{path}", required=True, type=Path)
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Use the three Blender-PC2 inspection frames",
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    out = args.output.resolve()
    if not out.is_relative_to(ROOT) or out.exists():
        raise ValueError("Use a new output directory inside outputs/validation-2855")
    with TemporaryDirectory(prefix=".video-staging-", dir=ROOT) as directory:
        stage = Path(directory) / "verified"
        stage.mkdir()
        save_windows(args, stage)
        stage.rename(out)


if __name__ == "__main__":
    main()
