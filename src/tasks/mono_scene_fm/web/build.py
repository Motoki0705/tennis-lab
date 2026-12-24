"""Publish the calibrated fixed-camera Web clips as one 30 Hz input version. CPU only.

inspect writes one record per clip (shots, kept segment, court check) and can be
repeated. publish reads those records and makes the version.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import ceil
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from src.tasks.ball_detection.data.datasets.contracts import WebClip
from src.tasks.ball_detection.data.datasets.reader import (
    BallDataset,
    BallSample,
    CameraClip,
)
from src.tasks.player_association.geometry.footpoints import (
    FootpointConfig,
    ground_footpoints,
)
from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import load_json, save_json

from ..features.inputs import Row
from ..generate_dataset.dataset import example_name, publish
from ..generate_dataset.inputs import IMAGE_SIZE, Arrays, nearest_frames
from ..skeleton.slots import assign
from .segments import (
    FADES,
    MAX_LINE_OFFSET,
    MIN_CHANGED,
    MIN_RATIO,
    MIN_SECONDS,
    SAME_PLAYER,
    find_cuts,
    line_offsets,
    longest,
    shots,
)
from .store import JPEG_SIZE, MIN_SCORE, VERSION, WebInputs

COURTS_SHA = "115508bc196b9e7b750868d74de6b710a06362a705ccf7c09a2213a6a5492347"
SCALE = np.divide(IMAGE_SIZE, JPEG_SIZE)
COUNTS = ("joints", "ball_frames", "hidden_frames", "hidden_limbs", "hidden_balls")
RULES = dict(
    selection="E026 courts: accepted calibrations, train and val. Test is never opened.",
    cuts=f"isolated change of >= {MIN_CHANGED} of the 1/8 picture and >= {MIN_RATIO} times"
    " the median of four frames on each side, with a lost track and a player crop"
    f" correlation < {SAME_PLAYER}. Cross-fades were marked by eye: {FADES}",
    segment="longest shot where every approved player has a ground point,"
    f" at least {MIN_SECONDS} s, median court line offset <= {MAX_LINE_OFFSET} native px",
    timeline="from the start of the segment, nearest PTS to k/30 s, earlier on ties, below last PTS + 1/fps",
    calibration="middle frame of three accepted fits, fixed for the clip",
    joints="COCO17 inside an observed box, finite, in the image, detector score >= 0.15, capped at 1",
    ball="target, reviewed, one observed ball, not occluded, no blocking note. Weight 1: confidence unrecorded",
    slots="E009 footpoint rule per approved player. Val uses the visible times only.",
    hidden="val: every fifth 0.5 s interval of source time, phase = SHA-256(recording ID) mod 5",
    media="byte ranges of the original 1280x720 JPEG shards, not copied. Resize with INTER_AREA when decoding",
)


def presentation_times(clip: CameraClip) -> NDArray[np.int64]:
    return np.array([row.pts for row in clip.rows], np.int64)


def timetable(pts: NDArray[np.int64], time_base: Fraction, fps: Fraction) -> Arrays:
    """The match rule for any native rate. Exact integer time in 1/(30 b) s."""
    if pts.ndim != 1 or not len(pts) or np.any(np.diff(pts) <= 0):
        raise ValueError("Expected increasing presentation times")
    scale = time_base.denominator
    relative = (pts - pts[0]).astype(np.int64) * time_base.numerator * 30
    count = ceil((int(relative[-1]) + 30 * scale / fps) / scale)
    k: NDArray[np.int32] = np.arange(count, dtype=np.int32)
    frame = nearest_frames(relative, k.astype(np.int64) * scale)
    first = k[::2]
    return dict(
        k=k,
        seconds=k / 30,
        frame=frame.astype(np.int32),
        pts=pts[frame],
        num_frames=np.array(len(pts), np.int32),
        patch_center_s=(first + np.minimum(first + 1, count - 1)) / 60,
    )


def hidden_times(
    pts: NDArray[np.int64], start: int, time_base: Fraction, video_key: str
) -> NDArray[np.bool_]:
    """Source time decides, so repeated 30 Hz samples of a frame hide together."""
    half_seconds = (pts - start) * 2 * time_base.numerator // time_base.denominator
    result: NDArray[np.bool_] = half_seconds % 5 == int(video_key, 16) % 5
    return result


def ball_point(sample: BallSample) -> tuple[float, float] | None:
    """A teacher needs one reviewed, visible observation. Never an estimate."""
    if (
        not sample.is_target
        or sample.reviewed is not True
        or sample.has_blocking_note
        or len(sample.balls) != 1
    ):
        return None
    (ball,) = sample.balls
    if ball.kind != "observed" or ball.occluded or ball.xy_image is None:
        return None
    x, y = ball.xy_image
    return float(x), float(y)


def resize_pixels(uv: NDArray[np.floating]) -> NDArray[np.float64]:
    return (np.asarray(uv, np.float64) + 0.5) * SCALE - 0.5


def footpoints(
    boxes: NDArray[np.floating], seen: NDArray[np.bool_], camera: PinholeCamera
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Ground points [player, time] of the box bottoms. boxes is [time, player]."""
    result: tuple[NDArray[np.float64], NDArray[np.bool_]] = ground_footpoints(
        boxes.transpose(1, 0, 2), seen, camera, JPEG_SIZE[1], FootpointConfig()
    )
    return result


def player_slots(
    boxes: NDArray[np.floating],
    observed: NDArray[np.bool_],
    camera: PinholeCamera,
    use: NDArray[np.bool_],
) -> list[int]:
    """One court slot per approved identity, from the given times only."""
    seen = (observed & use[:, None]).T
    xy, valid = footpoints(boxes, seen, camera)
    players = len(seen)
    rows = np.where(seen, np.arange(players)[:, None], -1)
    slots, report = assign(rows, xy, valid)
    # Approved identities are whole-clip players. A merge or drop would be an error.
    found = [np.unique(np.nonzero(slots == p)[1]) for p in range(players)]
    if (
        report["dropped"]
        or report["joined"]
        or any(len(f) != 1 for f in found)
        or not np.array_equal(slots >= 0, _occupied(seen, found))
    ):
        raise ValueError("Approved players do not fit one slot each")
    result = [int(f[0]) for f in found]
    if sorted(s // 2 for s in result) != sorted([0, 1] * (players // 2)):
        raise ValueError("Expected the same number of players on both sides")
    return result


def _occupied(seen: NDArray[np.bool_], slots: list[np.ndarray]) -> NDArray[np.bool_]:
    result = np.zeros((seen.shape[1], 4), bool)
    for p, slot in enumerate(slots):
        result[seen[p], slot[0]] = True
    return result


def observations(
    pose: Arrays,
    clip: CameraClip,
    camera: PinholeCamera,
    video_key: str,
    split: str,
    segment: tuple[int, int],
) -> tuple[Arrays, Row]:
    """30 Hz observations of one shot. frame counts from the start of the clip."""
    start, stop = segment
    pts = presentation_times(clip)[start:stop]
    table = timetable(pts, clip.time_base, clip.fps)
    table["frame"] = frame = table["frame"] + np.int32(start)
    hidden: NDArray[np.bool_] = np.zeros(len(frame), bool)
    if split == "val":
        hidden = hidden_times(table["pts"], int(pts[0]), clip.time_base, video_key)
    observed, kp = pose["observed"][frame], pose["keypoints"][frame]
    slots = player_slots(pose["boxes_xyxy"][frame], observed, camera, ~hidden)
    uv, score = kp[..., :2], kp[..., 2]
    ok = (
        observed[..., None]
        & np.isfinite(kp).all(-1)
        & (score >= MIN_SCORE)
        & ((uv >= 0) & (uv < JPEG_SIZE)).all(-1)
    )
    shape = (len(frame), 4, 17)
    joints: NDArray[np.float32] = np.zeros((*shape, 2), np.float32)
    scores: NDArray[np.float32] = np.zeros(shape, np.float32)
    valid: NDArray[np.bool_] = np.zeros(shape, bool)
    joints[:, slots] = np.where(ok[..., None], resize_pixels(uv), 0)
    scores[:, slots] = np.where(ok, score.clip(max=1), 0)
    valid[:, slots] = ok

    ball: NDArray[np.float32] = np.zeros((len(frame), 4), np.float32)
    for i, source in enumerate(frame.tolist()):
        point = ball_point(clip[source])
        if point is not None:
            ball[i] = [*resize_pixels(np.array(point)), 1, 1]
    occupied = np.isin(np.arange(4), slots)
    table.update(
        uv=joints,
        score=scores,
        valid=valid,
        ball=ball,
        player_slots=occupied,
        hidden=hidden,
        camera_side=np.array(-1, np.int8),
        half_turn=np.array(False),
    )
    return table, dict(
        slots=[s + 1 for s in slots],
        joints=int(valid.sum()),
        capped_scores=int((ok & (score > 1)).sum()),
        ball_frames=int(ball[:, 3].sum()),
        hidden_frames=int(hidden.sum()),
        hidden_joints=int(valid[hidden].sum()),
        hidden_limbs=int(valid[hidden][..., 5:].sum()),
        hidden_balls=int(ball[hidden, 3].sum()),
    )


def camera_for(record: Row) -> tuple[PinholeCamera, Arrays]:
    native, resized = record["middle_native"], record["middle_768x448"]
    camera = PinholeCamera(
        "cam0", *(np.array(native[k], np.float64) for k in ("K", "R", "t"))
    )
    affine = np.diag([*SCALE, 1.0])
    affine[:2, 2] = (SCALE - 1) * 0.5
    k = affine @ camera.intrinsic
    if (
        resized["half_turn"]
        or camera.center[1] >= 0
        or not np.allclose(k, resized["K"], atol=1e-9, rtol=0)
        or resized["R"] != native["R"]
        or resized["t"] != native["t"]
    ):
        raise ValueError("Calibration is not canonical near side at 768x448")
    return camera, dict(K=k, R=camera.rotation, t=camera.translation)


def jpeg_ranges(clip: CameraClip, frames: list[int]) -> NDArray[np.int64]:
    """Byte ranges [start, length] in the original shard, per 30 Hz time."""
    images = [clip[i].image for i in frames]
    return np.array([(image.offset, image.length) for image in images], np.int64)


@dataclass(frozen=True)
class Source:
    record: Row
    meta: WebClip
    clip: CameraClip
    pose: Arrays
    camera: PinholeCamera
    calibration: Arrays

    @property
    def name(self) -> str:
        return f"web_{self.record['index']:03d}"


class Sources:
    """The accepted train and val clips. Test clips are counted, never opened."""

    def __init__(self, courts: Path, data: Path):
        self.doc = doc = FileRef(courts, COURTS_SHA).read_json()
        digests = doc["input_sha256"]
        root = data / "ball_detection/web"
        FileRef(root / "hashes.json", digests["web_hashes"]).verify()
        self.images = BallDataset(
            root, "web", expected_digest=doc["web_dataset_digest"]
        )
        self.poses = data / "player_detection/poses-web"
        self.entries = FileRef(
            self.poses / "manifest.json", digests["pose_manifest"]
        ).read_json()["clips"]
        accepted = [c for c in doc["clips"] if c["accepted"]]
        self.selected = [c for c in accepted if c["split"] in ("train", "val")]
        self.unopened = len(accepted) - len(self.selected)
        self.recordings: dict[str, set[str]] = defaultdict(set)
        for clip in self.images.clips:
            self.recordings[clip.recording_id].add(self.images.split_of(clip.clip_id))

    def open(self, record: Row) -> Source:
        entry = self.entries[record["index"]]
        name, sources = entry["clip_id"], record["input_sha256"]
        meta = self.images.metadata(name)
        # Check the original video, not only the selected clips, for leakage.
        if (
            self.recordings[meta.recording_id] != {record["split"]}
            or entry["split"] != record["split"]
            or entry["pose_status"] != "approved"
            or entry["players"] != record["players"]
            or not isinstance(meta, WebClip)
            or tuple(meta.image_size) != JPEG_SIZE
        ):
            raise ValueError(f"{record['index']}: split or approval mismatch")
        path = FileRef(self.poses / entry["file"], sources["pose"]).verify()
        FileRef(self.poses / entry["review_file"], sources["review"]).verify()
        if (
            entry["sha256"] != sources["pose"]
            or self.images.file_digest(meta.annotation) != sources["annotation"]
            or self.images.shard_digest(name) != sources["shard"]
        ):
            raise ValueError(f"{record['index']}: stale calibration sources")
        clip = self.images.read_clip(name)
        with np.load(path, allow_pickle=False) as archive:
            pose = dict(archive)
        pts = presentation_times(clip)
        if not np.array_equal(pose["pts"], pts) or not np.array_equal(
            pose["frame_index"], np.arange(len(pts))
        ):
            raise ValueError("Pose and ball timelines differ")
        # The calibration counted the whole clip. The same rules must repeat it.
        frame = timetable(pts, clip.time_base, clip.fps)["frame"].tolist()
        balls = sum(ball_point(clip[i]) is not None for i in frame)
        if (len(frame), balls) != (
            record["frames_30hz"],
            record["observed_balls_30hz"],
        ):
            raise ValueError(f"{record['index']}: counts differ from calibration")
        return Source(record, meta, clip, pose, *camera_for(record))


def inspect(source: Source) -> Row:
    clip, pose, count = source.clip, source.pose, len(source.clip)
    pictures = [clip[i].image.read_jpeg() for i in range(count)]
    changes = find_cuts(pictures, pose["boxes_xyxy"], pose["observed"])
    _, grounded = footpoints(pose["boxes_xyxy"], pose["observed"].T, source.camera)
    cuts = [c["frame"] for c in changes if c["cut"]]
    found = shots(count, cuts, FADES.get(source.record["index"]))
    kept = longest(found, grounded)
    start, stop = kept["start"], kept["stop"]
    court = []
    for i in (start, (start + stop) // 2, stop - 1):
        gray = cv2.imdecode(np.frombuffer(pictures[i], np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"{source.name}: invalid JPEG at frame {i}")
        court.append(
            dict(frame=i, **line_offsets(gray.astype(np.uint8), source.camera))
        )
    pts = presentation_times(clip)
    seconds = float((pts[stop - 1] - pts[start]) * clip.time_base + 1 / clip.fps)
    reasons = []
    if seconds < MIN_SECONDS:
        reasons.append(f"shorter than {MIN_SECONDS} s")
    if max(c["median_px"] for c in court) > MAX_LINE_OFFSET:
        reasons.append("court lines moved")
    return dict(
        clip=source.name,
        source_sha256=source.record["input_sha256"],
        code_sha256=file_sha256(Path(__file__).with_name("segments.py")),
        num_frames=count,
        sudden_changes=changes,
        shots=[
            dict(
                **s,
                kept=s is kept,
                source_video_frames=[
                    clip.rows[s["start"]].source_frame_index,
                    clip.rows[s["stop"] - 1].source_frame_index,
                ],
                ground_points=grounded[:, s["start"] : s["stop"]].sum(1).tolist(),
            )
            for s in found
        ],
        segment=[start, stop],
        seconds=round(seconds, 3),
        court_lines=court,
        rejected=reasons,
    )


def example(source: Source, segment: Row, directory: Path) -> Row:
    record, clip = source.record, source.clip
    if (
        segment["source_sha256"] != record["input_sha256"]
        or segment["code_sha256"]
        != file_sha256(Path(__file__).with_name("segments.py"))
        or segment["num_frames"] != len(clip)
        or segment["rejected"]
    ):
        raise ValueError(f"{source.name}: stale or rejected segment")
    start, stop = segment["segment"]
    table, counts = observations(
        source.pose,
        clip,
        source.camera,
        record["video_key"],
        record["split"],
        (start, stop),
    )
    images = [clip[i].image for i in table["frame"].tolist()]
    jpeg = np.array([(image.offset, image.length) for image in images], np.int64)
    path = directory / example_name(source.name, "cam0")
    np.savez_compressed(path, **table, **source.calibration, jpeg=jpeg)
    shard = Path(source.meta.shard)
    return dict(
        clip=source.name,
        camera="cam0",
        split=record["split"],
        media=str(shard),
        media_sha256=record["input_sha256"]["shard"],
        file=path.name,
        sha256=file_sha256(path),
        frames=len(table["k"]),
        num_frames=stop - start,
        players=record["players"],
        video_key=record["video_key"],
        fps=source.meta.fps,
        time_base=source.meta.time_base,
        counts=counts,
        segment=segment,
    )


def build(sources: Sources, segments: Path, output: Path) -> str:
    rows, rejected = [], []
    with publish(output) as pending:
        for record in sources.selected:
            name = f"web_{record['index']:03d}"
            segment = load_json(segments / f"{name}.json")
            if segment["rejected"]:
                rejected.append(segment)
                continue
            rows.append(example(sources.open(record), segment, pending))
            print(name, record["split"], rows[-1]["frames"], rows[-1]["counts"])
        summary = {}
        for split in ("train", "val"):
            group = [r for r in rows if r["split"] == split]
            summary[split] = dict(
                clips=len(group),
                videos=len({r["video_key"] for r in group}),
                players=dict(Counter(str(r["players"]) for r in group)),
                frames=sum(r["frames"] for r in group),
                patches=sum((r["frames"] + 1) // 2 for r in group),
                **{k: sum(r["counts"][k] for r in group) for k in COUNTS},
            )
        save_json(
            dict(
                schema_version=1,
                version=VERSION,
                rules=RULES,
                counts=summary,
                rejected=rejected,
                accepted_test_clips_not_opened=sources.unopened,
                courts_sha256=COURTS_SHA,
                web_dataset_digest=sources.doc["web_dataset_digest"],
                input_sha256=sources.doc["input_sha256"],
                code_sha256={
                    p: file_sha256(Path(__file__).parents[1] / p)
                    for p in ("web/build.py", "web/segments.py", "skeleton/slots.py")
                },
                examples=rows,
            ),
            pending / "manifest.json",
        )
        digest: str = file_sha256(pending / "manifest.json")
        reader = WebInputs(pending, digest=digest)
        for row in reader.rows:
            reader.read(row)
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "publish"))
    parser.add_argument("--courts", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--segments", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--limit", type=int, help="inspect: at most this many new clips"
    )
    args = parser.parse_args()
    if (args.command == "publish") != (args.output is not None):
        parser.error("--output is for publish only")
    sources = Sources(args.courts, args.data)
    if args.command == "publish":
        print(build(sources, args.segments, args.output))
        return
    args.segments.mkdir(parents=True, exist_ok=True)
    paths = [
        (record, args.segments / f"web_{record['index']:03d}.json")
        for record in sources.selected
    ]
    for record, path in [p for p in paths if not p[1].exists()][: args.limit]:
        source = sources.open(record)
        sources.images.verify_shard(source.meta.clip_id)
        save_json(result := inspect(source), path)
        cuts = [c["frame"] for c in result["sudden_changes"] if c["cut"]]
        print(
            source.name, cuts, result["segment"], result["seconds"], result["rejected"]
        )


if __name__ == "__main__":
    main()
