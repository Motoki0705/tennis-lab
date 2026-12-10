"""Plan and decode a user's video on the A1 presentation-time grid."""

from __future__ import annotations

import hashlib
import math
from base64 import b64decode
from bisect import bisect_left
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Annotated, Any

import av
from pydantic import Field, model_validator

from src.tasks.base.annotation.media import Timeline, probe_video
from src.tasks.event_vlm.inputs import model_image, sample_presentation_frames
from src.tasks.event_vlm.media import iter_presentation_frames
from src.tasks.event_vlm.schema import PresentationClock, Record, Size
from src.tasks.event_vlm.sft.adapters import pack_video_frames
from src.tasks.event_vlm.sft.chat import WEB_SETTINGS, contact_question
from src.tasks.event_vlm.vlm_inputs import VideoFrames

from ..generation import SamplingOptions
from ..video_chat import MAX_UPLOAD_BYTES, UPLOAD_SIZE_ERROR, VIDEO_DRAFT

CAMERAS = WEB_SETTINGS.camera_ids
_WEB_SIZE = WEB_SETTINGS.size
assert _WEB_SIZE is not None
_DEFAULT_WIDTH, _DEFAULT_HEIGHT = _WEB_SIZE
_MAX_RGB_BYTES = 128 * 1024 * 1024
_MAX_SETUP_VIDEOS = 8


FrameIndex = Annotated[int, Field(ge=0)]


class FrameWindow(Record):
    start_frame: FrameIndex
    end_frame: FrameIndex
    event_frame: FrameIndex | None = None


class VideoSettings(Record):
    window: FrameWindow | None = None
    # Persisted drafts and existing API clients also use seconds-based settings.
    duration_s: Annotated[float, Field(gt=0, le=4)] = (
        WEB_SETTINGS.before_s + WEB_SETTINGS.after_s
    )
    start_s: Annotated[float, Field(ge=0)] = 0
    target_s: Annotated[float, Field(ge=0)] | None = None
    fps: Annotated[int, Field(ge=1)] = WEB_SETTINGS.sample_fps[0]
    width: Annotated[int, Field(ge=32, multiple_of=2)] = _DEFAULT_WIDTH
    height: Annotated[int, Field(ge=32, multiple_of=2)] = _DEFAULT_HEIGHT
    enable_thinking: bool | None = None
    generation: SamplingOptions = Field(default_factory=SamplingOptions)

    @model_validator(mode="after")  # type: ignore[untyped-decorator]
    def _validate_window(self) -> VideoSettings:
        if self.window is not None and self.model_fields_set & {
            "start_s",
            "duration_s",
            "target_s",
        }:
            raise ValueError("フレーム指定と秒数指定は同時に使えません。")
        return self

    @property
    def size(self) -> Size:
        return self.width, self.height


class Upload(Record):
    data: Annotated[
        str, Field(min_length=1, max_length=4 * math.ceil(MAX_UPLOAD_BYTES / 3))
    ]
    media_type: Annotated[str, Field(pattern=r"^video/[a-zA-Z0-9.+-]+$")] | None = None
    # The setup command omits settings. An inference request always supplies an object.
    settings: VideoSettings | None = None


@dataclass(frozen=True)
class VideoPlan:
    settings: VideoSettings
    clock: PresentationClock
    frames: tuple[int, ...]
    frame_times_s: tuple[float, ...]
    start_s: Fraction
    end_s: Fraction
    event_s: Fraction | None
    event_offset_s: Fraction | None
    event_sample: int | None
    training_differences: tuple[str, ...]
    draft: str | None

    def info(self) -> dict[str, Any]:
        legacy = (
            {"start_s", "duration_s", "target_s"}
            if self.settings.window is not None
            else set()
        )
        return {
            **self.settings.model_dump(mode="json", exclude=legacy),
            "interval_start_s": float(self.start_s),
            "interval_end_s": float(self.end_s),
            "interval_duration_s": float(self.end_s - self.start_s),
            "event_s": float(self.event_s) if self.event_s is not None else None,
            "event_offset_s": float(self.event_offset_s)
            if self.event_offset_s is not None
            else None,
            "event_sample": self.event_sample,
            "training_differences": list(self.training_differences),
            "first_s": self.frame_times_s[0],
            "last_s": self.frame_times_s[-1],
            "frame_times_s": list(self.frame_times_s),
            "frames": len(self.frames),
        }


def _interval(
    timeline: Timeline, settings: VideoSettings
) -> tuple[Fraction, Fraction, int, bool]:
    count = len(timeline.pts)
    if (window := settings.window) is not None:
        start, end, event = window.start_frame, window.end_frame, window.event_frame
        if not start <= end < count or (start == end and count > 1):
            raise ValueError("動画の範囲内で終了を開始より後に指定してください。")
        if event is not None and not start <= event <= end:
            raise ValueError("イベントを区間内のフレームに指定してください。")
        return (
            timeline.boundary(start),
            timeline.boundary(end),
            start if event is None else event,
            event is not None,
        )
    centered = settings.target_s is not None
    if centered and settings.start_s != 0:
        raise ValueError(
            "学習プロンプトでは開始秒数の代わりに判定する秒数を指定してください。"
        )
    at = Fraction(str(settings.target_s if centered else settings.start_s))
    if at >= timeline.boundary(count):
        raise ValueError("開始または判定する秒数を動画の長さより小さくしてください。")
    tick = timeline.pts[0] + at / timeline.time_base
    right = bisect_left(timeline.pts, tick)
    duration = Fraction(str(settings.duration_s))
    if centered:
        if right == count or (
            right and tick - timeline.pts[right - 1] <= timeline.pts[right] - tick
        ):
            right -= 1
        midpoint = timeline.boundary(right)
        return midpoint - duration / 2, midpoint + duration / 2, right, centered
    if right == count or timeline.boundary(right) > at + duration:
        raise ValueError(
            "指定した区間にフレームがありません。開始秒数か区間の長さを調整してください。"
        )
    return at, at + duration, right, centered


def _plan(timeline: Timeline, settings: VideoSettings) -> VideoPlan:
    if settings.fps > timeline.rate:
        raise ValueError(
            f"fps は元動画の {float(timeline.rate):.3f} 以下にしてください。"
        )
    start, end, anchor, training = _interval(timeline, settings)
    duration = end - start
    if duration > 4:
        raise ValueError("区間は最長4秒です。")
    clock = PresentationClock(
        time_base=(timeline.time_base.numerator, timeline.time_base.denominator),
        frame_pts=timeline.pts,
        last_duration=timeline.durations[-1],
    )
    at = timeline.boundary(anchor)
    frames = sample_presentation_frames(
        clock, anchor, at - start, end - at, (settings.fps, 1)
    )
    if settings.width * settings.height * len(frames) * 3 > _MAX_RGB_BYTES:
        raise ValueError(
            "入力フレームが大きすぎます。区間・fps・解像度を下げてください。"
        )
    first = timeline.boundary(frames[0])
    start = max(Fraction(0), start)
    end = min(timeline.boundary(len(timeline.pts)), end)
    differences = []
    sample = frames.index(anchor) + 1 if training else None
    if training:
        if at - start != end - at:
            differences.append("イベントが区間の中央にありません")
        if end - start != WEB_SETTINGS.before_s + WEB_SETTINGS.after_s:
            differences.append("区間長が学習時の2秒と異なります")
    draft = (
        contact_question(
            "tennis",
            at - first,
            sample - 1,
            len(frames),
            CAMERAS,
            "separate",
        )
        if sample is not None
        else None
    )
    # The settings player uses the original media timeline, including any
    # delay before the first video frame. Legacy seconds are video-relative.
    origin = timeline.pts[0] * timeline.time_base if settings.window else Fraction(0)
    return VideoPlan(
        settings,
        clock,
        frames,
        tuple(float(origin + timeline.boundary(frame)) for frame in frames),
        start + origin,
        end + origin,
        at + origin if training else None,
        at - first if training else None,
        sample,
        tuple(differences),
        draft,
    )


@contextmanager
def _original(data: str) -> Iterator[tuple[Path, str]]:
    raw = b64decode(data, validate=True)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError(UPLOAD_SIZE_ERROR)
    with TemporaryDirectory(prefix="event-vlm-video-") as temp:
        path = Path(temp) / "upload"
        path.write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        del raw
        yield path, digest


@dataclass(frozen=True)
class SetupVideo:
    digest: str
    timeline: Timeline
    path: Path
    media_type: str | None


class VideoUploads:
    """Keep a bounded temporary cache for the settings player's range requests."""

    def __init__(self) -> None:
        self._timelines: OrderedDict[str, Timeline] = OrderedDict()
        self._setup_videos: OrderedDict[str, SetupVideo] = OrderedDict()
        self._setup_dir = TemporaryDirectory(prefix="event-vlm-video-settings-")
        self._lock = Lock()

    def _lookup(self, digest: str) -> Timeline | None:
        with self._lock:
            if timeline := self._timelines.get(digest):
                self._timelines.move_to_end(digest)
        return timeline

    def _probe(self, path: Path, digest: str) -> Timeline:
        if timeline := self._lookup(digest):
            return timeline
        try:
            with av.open(str(path)) as reader:
                if len(reader.streams.video) != 1:
                    raise ValueError(
                        "動画ストリームが1本のファイルを添付してください。"
                    )
            timeline = probe_video(path)
        except (av.FFmpegError, ValueError) as exc:
            # Avoid exposing the temporary path in shared errors and logs.
            reason = str(exc).replace(str(path), "添付動画")
            raise ValueError(f"添付動画を読み取れません。{reason}") from exc
        with self._lock:
            self._timelines[digest] = timeline
            if len(self._timelines) > 32:
                self._timelines.popitem(last=False)
        return timeline

    def register(self, upload: Upload) -> str:
        with _original(upload.data) as (path, digest):
            timeline = self._probe(path, digest)
            # The loopback player uses a fresh capability instead of the upload hash.
            token = token_hex(32)
            target = Path(self._setup_dir.name) / token
            with self._lock:
                existing = next(
                    (
                        key
                        for key, entry in self._setup_videos.items()
                        if entry.digest == digest
                    ),
                    None,
                )
                if existing is not None:
                    self._setup_videos.move_to_end(existing)
                    return existing
                path.replace(target)
                self._setup_videos[token] = SetupVideo(
                    digest, timeline, target, upload.media_type
                )
                if len(self._setup_videos) > _MAX_SETUP_VIDEOS:
                    _, evicted = self._setup_videos.popitem(last=False)
                    evicted.path.unlink()
        return token

    def setup(self, token: str) -> SetupVideo:
        with self._lock:
            entry = self._setup_videos.get(token)
            if entry is None:
                raise ValueError(
                    "設定画面の期限が切れました。チャットで /video を送信し直してください。"
                )
            self._setup_videos.move_to_end(token)
            return entry

    def page_config(self, token: str) -> dict[str, Any]:
        timeline = self.setup(token).timeline
        count = len(timeline.pts)
        return {
            "command": VIDEO_DRAFT,
            "duration": timeline.boundary_seconds(count),
            "media_end": float(
                (timeline.pts[-1] + timeline.durations[-1]) * timeline.time_base
            ),
            "frame_times": [float(pts * timeline.time_base) for pts in timeline.pts],
            "source_fps": float(timeline.rate),
            "defaults": VideoSettings().model_dump(mode="json"),
        }

    def draft(self, token: str, settings: VideoSettings) -> dict[str, Any]:
        plan = _plan(self.setup(token).timeline, settings)
        visual = (
            math.ceil(len(plan.frames) / 2)
            * round(settings.width / 32)
            * round(settings.height / 32)
        )
        return {"draft": plan.draft, "visual_tokens_estimate": visual, **plan.info()}

    def prepare(self, upload: Upload) -> tuple[str, VideoPlan, tuple[VideoFrames, ...]]:
        assert upload.settings is not None
        with _original(upload.data) as (path, digest):
            timeline = self._probe(path, digest)
            plan = _plan(timeline, upload.settings)
            try:
                videos = pack_video_frames(
                    (
                        (model_image(frame, plan.settings.size),)
                        for frame in iter_presentation_frames(
                            path, timeline, plan.frames
                        )
                    ),
                    plan.clock,
                    plan.frames,
                    "separate",
                )
            except av.FFmpegError as exc:
                raise ValueError(
                    "区間のフレームをデコードできません。別の動画を添付してください。"
                ) from exc
        return digest, plan, videos
