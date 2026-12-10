"""Shared model-frame selection, teacher frame sheets, and evidence validation."""

from __future__ import annotations

import hashlib
import json
import math
from bisect import bisect_left, bisect_right
from collections.abc import Generator
from contextlib import ExitStack, closing
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal

import av
from av.video.frame import VideoFrame
from PIL import Image, ImageDraw, ImageFont
from pydantic import Field

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file, verify_file
from src.tasks.event_vlm.media import iter_selected_frames
from src.tasks.event_vlm.schema import (
    Asset,
    Candidate,
    Nonempty,
    Prediction,
    PresentationClock,
    Ratio,
    Record,
    Size,
    Teacher,
    Window,
    WindowView,
    require_training_split,
)
from src.tasks.event_vlm.sources import within
from src.utils.data.verification import file_version
from src.utils.io import write_json_atomic

DEFAULT_BEFORE_S = 2.0
DEFAULT_AFTER_S = 3.0
ROWS_PER_SHEET = 6


class InputSettings(Record):
    schema_version: Literal["event_vlm.input_settings.v1"] = (
        "event_vlm.input_settings.v1"
    )
    before_s: Annotated[float, Field(ge=0)]
    after_s: Annotated[float, Field(ge=0)]
    sample_fps: Ratio
    camera_ids: Annotated[tuple[Nonempty, ...], Field(min_length=1)]
    size: Size | None = None
    context: Literal["shared", "teacher_only"] = "shared"


def bounded_span(
    target: int, clip_frames: int, fps: Ratio, before_s: float, after_s: float
) -> tuple[int, int]:
    rate = Fraction(*fps)
    if not 0 <= target < clip_frames or min(before_s, after_s) < 0:
        raise ValueError(
            "Window needs a native target in the clip and nonnegative context"
        )
    before = math.floor(Fraction(str(before_s)) * rate)
    after = math.floor(Fraction(str(after_s)) * rate)
    return max(0, target - before), min(clip_frames, target + after + 1)


def presentation_span(
    clock: PresentationClock, target: int, before_s: float, after_s: float
) -> tuple[int, int]:
    """Return the native frames whose presentation starts lie within the context."""
    if min(before_s, after_s) < 0:
        raise ValueError("Window context must be nonnegative")
    anchor = clock.pts(target)
    base = Fraction(*clock.time_base)
    return (
        bisect_left(clock.frame_pts, anchor - Fraction(str(before_s)) / base),
        bisect_right(clock.frame_pts, anchor + Fraction(str(after_s)) / base),
    )


def sample_presentation_frames(
    clock: PresentationClock,
    target: int,
    before_s: float | Fraction,
    after_s: float | Fraction,
    fps: Ratio,
) -> tuple[int, ...]:
    """Select native PTS nearest a grid anchored at the target frame."""
    anchor = clock.pts(target)
    rate = Fraction(*fps)
    base = Fraction(*clock.time_base)
    step = 1 / (base * rate)
    before, after = Fraction(str(before_s)) / base, Fraction(str(after_s)) / base
    start = bisect_left(clock.frame_pts, anchor - before)
    stop = bisect_right(clock.frame_pts, anchor + after)
    first = max(Fraction(clock.first_pts - anchor), -before)
    last = min(Fraction(clock.frame_pts[-1] - anchor), after)
    selected = set()
    for index in range(math.ceil(first / step), math.floor(last / step) + 1):
        wanted = anchor + index * step
        right = bisect_left(clock.frame_pts, wanted, start, stop)
        if right > start and (
            right == stop or wanted - clock.pts(right - 1) <= clock.pts(right) - wanted
        ):
            right -= 1
        selected.add(right)
    return tuple(sorted(selected))


@dataclass(frozen=True, slots=True)
class InputPlan:
    window: Window
    settings: InputSettings
    views: tuple[WindowView, ...]
    source_frames: tuple[int, ...]

    def relative_time(self, source_frame: int) -> Fraction:
        clock = self.views[0].source_clock
        if isinstance(clock, PresentationClock):
            delta = clock.pts(source_frame) - clock.pts(self.window.target_frame)
            return Fraction(delta) * Fraction(*clock.time_base)
        return Fraction(source_frame - self.window.target_frame) / Fraction(
            *self.window.original_fps
        )

    def descriptor(self) -> dict[str, object]:
        """Hash the media assets, selected frames and the runtime producing RGB pixels."""
        return {
            "schema_version": "event_vlm.input.v1",
            "candidate_id": self.window.candidate_id,
            "clip_id": self.window.clip_id,
            "original_fps": self.window.original_fps,
            "target_frame": self.window.target_frame,
            "window_start_frame": self.window.source_start,
            "window_stop_frame": self.window.source_stop,
            "source_frames": self.source_frames,
            "settings": self.settings.model_dump(mode="json"),
            "views": [
                {
                    "camera_id": view.camera_id,
                    "video": view.video.model_dump(mode="json"),
                    "window_clock": view.window_clock.model_dump(mode="json"),
                    "size": view.size,
                }
                for view in self.views
            ],
            "pixels": {
                "format": "rgb24",
                "resize": "pillow-bilinear",
                "pyav": av.__version__,
                "libav": av.library_versions,
                "pillow": Image.__version__,
            },
        }

    @property
    def sha256(self) -> str:
        return hashlib.sha256(
            json.dumps(
                self.descriptor(),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()


def derive_input(window: Window, settings: InputSettings) -> InputPlan:
    available = {view.camera_id: view for view in window.camera_views}
    camera_ids = settings.camera_ids
    if (
        len(set(camera_ids)) != len(camera_ids)
        or not set(camera_ids) <= available.keys()
    ):
        raise ValueError("Input cameras must be distinct views of the saved window")
    stride = Fraction(*window.original_fps) / Fraction(*settings.sample_fps)
    if stride < 1:
        raise ValueError("Input FPS cannot exceed original FPS")
    target = window.target_frame
    views = tuple(available[camera_id] for camera_id in camera_ids)
    clock = views[0].source_clock
    if isinstance(clock, PresentationClock):
        start, stop = presentation_span(
            clock, target, settings.before_s, settings.after_s
        )
        if not window.source_start <= start < stop <= window.source_stop:
            raise ValueError("Input context exceeds the saved window")
        return InputPlan(
            window,
            settings,
            views,
            sample_presentation_frames(
                clock, target, settings.before_s, settings.after_s, settings.sample_fps
            ),
        )
    start, stop = bounded_span(
        target,
        window.clip_frames,
        window.original_fps,
        settings.before_s,
        settings.after_s,
    )
    if not window.source_start <= start < stop <= window.source_stop:
        raise ValueError("Input context exceeds the saved window")
    # Sample symmetrically around the target. Exact half-frame ties go to the earlier frame.
    selected = (
        target + math.ceil(index * stride - Fraction(1, 2))
        for index in range(start - target, stop - target)
    )
    return InputPlan(
        window,
        settings,
        views,
        tuple(frame for frame in selected if start <= frame < stop),
    )


def validate_teacher(
    teacher: Teacher,
    candidate: Candidate,
    shared: InputPlan,
    teacher_only: InputPlan | None = None,
    *,
    for_training: bool = False,
) -> None:
    shared.window.require_candidate(candidate)
    if (teacher.candidate_id, teacher.split) != (
        candidate.candidate_id,
        candidate.split,
    ):
        raise ValueError("Teacher identity or split differs from the candidate")
    if shared.settings.context != "shared" or teacher.input_sha256 != shared.sha256:
        raise ValueError("Teacher lacks the matching shared VLM input hash")
    if teacher_only is not None:
        teacher_only.window.require_candidate(candidate)
        if (
            teacher_only.settings.context != "teacher_only"
            or teacher_only.window != shared.window
        ):
            raise ValueError(
                "Auxiliary context must be declared on the same candidate window"
            )
    if teacher.teacher_context_sha256 != (
        teacher_only.sha256 if teacher_only else None
    ):
        raise ValueError("Teacher-only input hash differs")
    by_context = {"shared": shared, "teacher_only": teacher_only}
    for observation in teacher.observations:
        plan = by_context[observation.context]
        frame = candidate.original_frame + observation.relative_frame
        if (
            plan is None
            or observation.camera_id not in plan.settings.camera_ids
            or frame not in plan.source_frames
            or not math.isclose(
                observation.relative_time_s,
                float(plan.relative_time(frame)),
                rel_tol=0,
                abs_tol=1e-9,
            )
        ):
            raise ValueError(
                f"Observation is outside its declared input: {observation.observation_id}"
            )
    if for_training:
        require_training_split(candidate.split)
        if teacher.audit_status != "accepted":
            raise ValueError("SFT requires an accepted audit")
        if any(o.context == "teacher_only" for o in teacher.observations):
            raise ValueError(
                "SFT observations, temporal order and evidence must use shared input"
            )
        _validate_training_decision(teacher, candidate)


def _validate_training_decision(teacher: Teacher, candidate: Candidate) -> None:
    if teacher.status == "unresolved":
        return
    truth = candidate.ground_truth
    if truth is not None:
        if truth.annotation_status == "uncertain":
            raise ValueError("Uncertain GT requires an unresolved teacher")
        if candidate.match == "timing_shift":
            raise ValueError("A timing-shifted contact requires an unresolved teacher")
        if (teacher.kind, teacher.subtype) != (truth.kind, truth.subtype):
            raise ValueError(
                "SFT teacher kind/subtype must agree with the candidate GT"
            )
        return
    if teacher.status == "no_event" and is_no_event_training_candidate(candidate):
        return
    raise ValueError(
        "SFT requires confirmed GT or a covered FP without nearby annotations"
    )


def is_no_event_training_candidate(candidate: Candidate) -> bool:
    return (
        candidate.match == "fp"
        and candidate.score_clip_outcome == "fp"
        and candidate.annotation_coverage is True
        and not candidate.nearby_gt_event_ids
        and not candidate.nearby_excluded_contacts
    )


def validate_prediction(
    prediction: Prediction, candidate: Candidate, shared: InputPlan
) -> None:
    shared.window.require_candidate(candidate)
    prediction.require_candidate(candidate)
    if shared.settings.context != "shared" or prediction.input_sha256 != shared.sha256:
        raise ValueError("Prediction lacks the matching shared VLM input hash")


@dataclass(frozen=True, slots=True)
class ModelFrame:
    source_frame: int
    relative_time_s: Fraction
    images: tuple[Image.Image, ...]


def model_image(frame: VideoFrame, size: Size | None) -> Image.Image:
    image = frame.to_image()
    return image.resize(size, Image.Resampling.BILINEAR) if size is not None else image


def iter_model_frames(
    plan: InputPlan, dataset: Path
) -> Generator[ModelFrame, None, None]:
    """Yield RGB images in the same time/view order used by the teacher sheets."""
    window = plan.window
    indices = tuple(index - window.source_start for index in plan.source_frames)
    with ExitStack() as stack:
        decoders = []
        assets = []
        for view in plan.views:
            path = within(dataset, view.video.path)
            version = file_version(path)
            verify_file(path, view.video.sha256)
            assets.append((path, version))
            decoder = iter_selected_frames(
                path, view, window.original_fps, window.frames, indices
            )
            decoders.append(stack.enter_context(closing(decoder)))
        for source_frame, frames in zip(
            plan.source_frames, zip(*decoders, strict=True), strict=True
        ):
            pictures = tuple(model_image(frame, plan.settings.size) for frame in frames)
            yield ModelFrame(source_frame, plan.relative_time(source_frame), pictures)
        for path, version in assets:
            if file_version(path) != version:
                raise ValueError(f"Window media changed while reading: {path}")


def render_frame_sheets(
    plan: InputPlan, dataset: Path, output: Path
) -> tuple[Asset, ...]:
    """Write train PNG pages from the exact RGB frames exposed by iter_model_frames."""
    require_training_split(plan.window.split)
    if output.exists():
        raise FileExistsError(output)
    font = ImageFont.load_default()
    width = max(max((plan.settings.size or view.size)[0] for view in plan.views), 196)
    height = max((plan.settings.size or view.size)[1] for view in plan.views) + 22
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as working:
        stage = Path(working)
        sheets: list[Asset] = []
        with closing(iter_model_frames(plan, dataset)) as source:
            for start in range(0, len(plan.source_frames), ROWS_PER_SHEET):
                rows = min(len(plan.source_frames) - start, ROWS_PER_SHEET)
                sheet = Image.new(
                    "RGB", (width * len(plan.views), height * rows), (20, 20, 20)
                )
                draw = ImageDraw.Draw(sheet)
                for row in range(rows):
                    frame = next(source)
                    target = frame.source_frame == plan.window.target_frame
                    for column, (view, image) in enumerate(
                        zip(plan.views, frame.images, strict=True)
                    ):
                        x, y = width * column, height * row
                        if target:
                            draw.rectangle(
                                (x, y, x + width - 1, y + 21), fill=(104, 39, 0)
                            )
                        caption = f"{view.camera_id}  {float(frame.relative_time_s):+.4f} s  f{frame.source_frame}"
                        if target:
                            caption += "  TARGET"
                        draw.text((x + 4, y + 4), caption, fill="white", font=font)
                        sheet.paste(image, (x, y + 22))
                path = stage / f"sheet-{len(sheets):03d}.png"
                sheet.save(path, format="PNG", compress_level=3)
                sheets.append(Asset(path=path.name, sha256=sha256_file(path)))
            # Exhaust the shared reader so it verifies that no media changed during rendering.
            if next(source, None) is not None:
                raise ValueError("Frame-sheet reader returned extra frames")
        write_json_atomic(
            stage / "manifest.json",
            {
                "schema_version": "event_vlm.frame_sheets.v1",
                "input_sha256": plan.sha256,
                "input": plan.descriptor(),
                "sheets": [sheet.model_dump(mode="json") for sheet in sheets],
            },
        )
        stage.rename(output)
    return tuple(sheets)
