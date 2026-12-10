"""Plan and decode a user's video on the A1 presentation-time grid."""

from __future__ import annotations

import hashlib
import json
import math
from base64 import b64decode
from bisect import bisect_left
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Annotated, Any

import av
from pydantic import Field

from src.tasks.base.annotation.media import Timeline, probe_video
from src.tasks.event_vlm.inputs import model_image, sample_presentation_frames
from src.tasks.event_vlm.media import iter_presentation_frames
from src.tasks.event_vlm.schema import PresentationClock, Record, Size
from src.tasks.event_vlm.sft.adapters import pack_video_frames
from src.tasks.event_vlm.sft.chat import WEB_SETTINGS, contact_question
from src.tasks.event_vlm.vlm_inputs import VideoFrames

from ..engine.profile import PROFILES
from ..video_chat import MAX_UPLOAD_BYTES, UPLOAD_SIZE_ERROR, VIDEO_DRAFT

CAMERAS = WEB_SETTINGS.camera_ids
_WEB_SIZE = WEB_SETTINGS.size
assert _WEB_SIZE is not None
_DEFAULT_WIDTH, _DEFAULT_HEIGHT = _WEB_SIZE
_TEMPLATE = Path(__file__).with_name("video_settings.html")
_MAX_RGB_BYTES = 128 * 1024 * 1024


class VideoSettings(Record):
    duration_s: Annotated[float, Field(gt=0, le=4)] = (
        WEB_SETTINGS.before_s + WEB_SETTINGS.after_s
    )
    start_s: Annotated[float, Field(ge=0)] = 0
    target_s: Annotated[float, Field(ge=0)] | None = None
    fps: Annotated[int, Field(ge=1)] = WEB_SETTINGS.sample_fps[0]
    width: Annotated[int, Field(ge=32, multiple_of=2)] = _DEFAULT_WIDTH
    height: Annotated[int, Field(ge=32, multiple_of=2)] = _DEFAULT_HEIGHT
    enable_thinking: bool | None = None

    @property
    def size(self) -> Size:
        return self.width, self.height


class Upload(Record):
    data: Annotated[
        str, Field(min_length=1, max_length=4 * math.ceil(MAX_UPLOAD_BYTES / 3))
    ]
    # The setup command omits settings. An inference request always supplies an object.
    settings: VideoSettings | None = None


@dataclass(frozen=True)
class VideoPlan:
    settings: VideoSettings
    clock: PresentationClock
    frames: tuple[int, ...]
    first_s: float
    last_s: float
    draft: str | None

    def info(self) -> dict[str, Any]:
        return {
            **self.settings.model_dump(mode="json"),
            "first_s": self.first_s,
            "last_s": self.last_s,
            "frames": len(self.frames),
        }


def _plan(timeline: Timeline, settings: VideoSettings) -> VideoPlan:
    if settings.fps > timeline.rate:
        raise ValueError(
            f"fps は元動画の {float(timeline.rate):.3f} 以下にしてください。"
        )
    count = len(timeline.pts)
    clock = PresentationClock(
        time_base=(timeline.time_base.numerator, timeline.time_base.denominator),
        frame_pts=timeline.pts,
        last_duration=timeline.durations[-1],
    )
    origin = timeline.pts[0]
    centered = settings.target_s is not None
    if centered and settings.start_s != 0:
        raise ValueError(
            "学習プロンプトでは開始秒数の代わりに判定する秒数を指定してください。"
        )
    at = Fraction(str(settings.target_s if centered else settings.start_s))
    if at >= timeline.boundary(count):
        raise ValueError("開始または判定する秒数を動画の長さより小さくしてください。")
    tick = origin + at / timeline.time_base
    right = bisect_left(timeline.pts, tick)
    duration = Fraction(str(settings.duration_s))
    if centered:
        if right == count or (
            right and tick - timeline.pts[right - 1] <= timeline.pts[right] - tick
        ):
            right -= 1
        before = after = duration / 2
    else:
        if right == count or timeline.boundary(right) > at + duration:
            raise ValueError(
                "指定した区間にフレームがありません。開始秒数か区間の長さを調整してください。"
            )
        before = timeline.boundary(right) - at
        after = duration - before
    # Bound the work before allocating the array, including absurd requested sizes.
    if (
        settings.width
        * settings.height
        * min(count, 1 + math.ceil(duration * settings.fps))
        * 3
        > _MAX_RGB_BYTES
    ):
        raise ValueError(
            "入力フレームが大きすぎます。区間・fps・解像度を下げてください。"
        )
    frames = sample_presentation_frames(clock, right, before, after, (settings.fps, 1))
    first = timeline.boundary(frames[0])
    draft = (
        contact_question(
            "tennis",
            timeline.boundary(right) - first,
            frames.index(right),
            len(frames),
            CAMERAS,
            "separate",
        )
        if centered
        else None
    )
    return VideoPlan(
        settings,
        clock,
        frames,
        float(first),
        float(timeline.boundary(frames[-1])),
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


class VideoUploads:
    """Cache timing for the settings UI without keeping a second copy of the upload."""

    def __init__(self) -> None:
        self._timelines: OrderedDict[str, Timeline] = OrderedDict()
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
            self._probe(path, digest)
        return digest

    def timeline(self, digest: str) -> Timeline:
        timeline = self._lookup(digest)
        if timeline is None:
            raise ValueError(
                "設定画面の期限が切れました。チャットで /video を送信し直してください。"
            )
        return timeline

    def page(self, digest: str) -> str:
        timeline = self.timeline(digest)
        config = {
            "command": VIDEO_DRAFT,
            "duration": float(timeline.boundary(len(timeline.pts))),
            "source_fps": float(timeline.rate),
            "budget": PROFILES.runtime.max_model_len,
            "output_budget": max(
                profile.max_new_tokens for profile in PROFILES.models.values()
            ),
            "defaults": VideoSettings().model_dump(mode="json"),
        }
        return _TEMPLATE.read_text("utf-8").replace(
            "<!-- config -->", json.dumps(config)
        )

    def draft(self, digest: str, settings: VideoSettings) -> dict[str, Any]:
        plan = _plan(self.timeline(digest), settings)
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
