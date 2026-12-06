"""Per-QA video input design, nonuniform sampling, overlap guards, and token budgets."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from src.tasks.event_vlm.camera_layout import (
    VideoLayout,
    composed_frame_size,
    video_item_count,
)

from .schema import DbQaQuestionType, SamplingMode, VideoWindowSpec

# Qwen3.5-4B (M2) visual tokenizer parameters (patch=16, spatial_merge=2, temporal=2).
QWEN35_SPATIAL_STRIDE = 32
QWEN35_TEMPORAL_PATCH = 2
DEFAULT_TOKEN_BUDGET_MAX = 8192
DEFAULT_TEXT_TOKEN_RESERVE = 1024
INTER_CLIP_GUARD_MARGIN_SEC = 2.0


@dataclass(frozen=True)
class VideoInputDesign:
    """Visual input policy tailored to one QA category."""

    question_type: DbQaQuestionType
    visual_rationale: str
    window_rule: str
    sampling_mode: SamplingMode
    primary_fps: float
    background_fps: float | None
    max_frames: int
    allow_post_clip_extension: bool
    post_terminal_reaction_sec: float
    cell_size_2cam: tuple[int, int]
    cell_size_3cam: tuple[int, int]
    cell_size_4cam: tuple[int, int]

    def cell_size_for(self, layout: VideoLayout) -> tuple[int, int]:
        if layout == "separate":
            return self.cell_size_2cam
        if layout == "horizontal_3":
            return self.cell_size_3cam
        if layout == "grid_2x2":
            return self.cell_size_4cam
        raise ValueError(f"Unsupported video layout: {layout}")


VIDEO_DESIGN_BY_QUESTION_TYPE: dict[DbQaQuestionType, VideoInputDesign] = {
    "contact_classification": VideoInputDesign(
        question_type="contact_classification",
        visual_rationale=(
            "Swing preparation, racket-ball or court/net contact moment, and immediate "
            "post-contact trajectory at high temporal and spatial resolution."
        ),
        window_rule="[target - 1.0s, target + 1.0s] clamped to clip bounds",
        sampling_mode="uniform",
        primary_fps=8.0,
        background_fps=None,
        max_frames=17,
        allow_post_clip_extension=False,
        post_terminal_reaction_sec=0.0,
        cell_size_2cam=(640, 360),
        cell_size_3cam=(480, 288),
        cell_size_4cam=(480, 288),
    ),
    "same_player_pair_comparison": VideoInputDesign(
        question_type="same_player_pair_comparison",
        visual_rationale=(
            "Hitter identity, attire, court position, and continuous movement across "
            "two consecutive same-side shots."
        ),
        window_rule="[shot1 - 0.5s, shot2 + 0.5s] clamped to clip bounds",
        sampling_mode="nonuniform",
        primary_fps=4.0,
        background_fps=1.0,
        max_frames=24,
        allow_post_clip_extension=False,
        post_terminal_reaction_sec=0.0,
        cell_size_2cam=(480, 288),
        cell_size_3cam=(416, 256),
        cell_size_4cam=(416, 256),
    ),
    "net_zone_player_count": VideoInputDesign(
        question_type="net_zone_player_count",
        visual_rationale=(
            "Instantaneous court-wide positions of all 4 players relative to the net "
            "and service lines at shot contact."
        ),
        window_rule="[shot - 0.5s, shot + 0.5s] clamped to clip bounds",
        sampling_mode="uniform",
        primary_fps=4.0,
        background_fps=None,
        max_frames=5,
        allow_post_clip_extension=False,
        post_terminal_reaction_sec=0.0,
        cell_size_2cam=(640, 360),
        cell_size_3cam=(480, 288),
        cell_size_4cam=(480, 288),
    ),
    "shot_course": VideoInputDesign(
        question_type="shot_course",
        visual_rationale=(
            "Lateral travel of the ball from contact point to first landing across "
            "the court (crosscourt diagonal vs down-the-line)."
        ),
        window_rule="[shot - 0.3s, first_bounce + 0.3s] clamped to clip bounds",
        sampling_mode="uniform",
        primary_fps=6.0,
        background_fps=None,
        max_frames=16,
        allow_post_clip_extension=False,
        post_terminal_reaction_sec=0.0,
        cell_size_2cam=(512, 288),
        cell_size_3cam=(448, 256),
        cell_size_4cam=(448, 256),
    ),
    "landing_line_call": VideoInputDesign(
        question_type="landing_line_call",
        visual_rationale=(
            "Ball bounce location relative to baseline and sidelines; dense sampling "
            "around impact with spatial detail preserved."
        ),
        window_rule="[shot - 0.2s, first_bounce + 0.5s] clamped to clip bounds",
        sampling_mode="nonuniform",
        primary_fps=8.0,
        background_fps=4.0,
        max_frames=18,
        allow_post_clip_extension=False,
        post_terminal_reaction_sec=0.0,
        cell_size_2cam=(640, 360),
        cell_size_3cam=(480, 288),
        cell_size_4cam=(480, 288),
    ),
    "shot_to_bounce_duration": VideoInputDesign(
        question_type="shot_to_bounce_duration",
        visual_rationale=(
            "Exact contact and first-bounce timestamps aligned to 8 fps (0.125s grid) "
            "matching the +/-0.125s evaluation tolerance."
        ),
        window_rule="[shot - 0.3s, first_bounce + 0.3s] clamped to clip bounds",
        sampling_mode="uniform",
        primary_fps=8.0,
        background_fps=None,
        max_frames=20,
        allow_post_clip_extension=False,
        post_terminal_reaction_sec=0.0,
        cell_size_2cam=(480, 288),
        cell_size_3cam=(416, 256),
        cell_size_4cam=(416, 256),
    ),
    "net_split_time_comparison": VideoInputDesign(
        question_type="net_split_time_comparison",
        visual_rationale=(
            "Three-point flight progression (contact -> net plane -> first bounce) "
            "at 8 fps to compare pre-net vs post-net travel duration."
        ),
        window_rule="[shot - 0.2s, first_bounce + 0.3s] clamped to clip bounds",
        sampling_mode="uniform",
        primary_fps=8.0,
        background_fps=None,
        max_frames=20,
        allow_post_clip_extension=False,
        post_terminal_reaction_sec=0.0,
        cell_size_2cam=(480, 288),
        cell_size_3cam=(416, 256),
        cell_size_4cam=(416, 256),
    ),
    "bounce_within_fixed_window": VideoInputDesign(
        question_type="bounce_within_fixed_window",
        visual_rationale=(
            "Fixed-horizon observation window [shot - 0.25s, shot + 0.75s] to verify "
            "whether the first bounce visibly occurs before the clip ends."
        ),
        window_rule="[shot - 0.25s, shot + 0.75s] fixed window",
        sampling_mode="uniform",
        primary_fps=8.0,
        background_fps=None,
        max_frames=9,
        allow_post_clip_extension=False,
        post_terminal_reaction_sec=0.0,
        cell_size_2cam=(640, 360),
        cell_size_3cam=(480, 288),
        cell_size_4cam=(480, 288),
    ),
    "interval_shot_count": VideoInputDesign(
        question_type="interval_shot_count",
        visual_rationale=(
            "Full rally interval overview at moderate FPS to count every shot "
            "including serve without exceeding the token budget on long rallies."
        ),
        window_rule="[interval_start - 0.5s, interval_end + 0.5s] clamped to clip bounds",
        sampling_mode="uniform",
        primary_fps=2.0,
        background_fps=None,
        max_frames=32,
        allow_post_clip_extension=False,
        post_terminal_reaction_sec=0.0,
        cell_size_2cam=(384, 224),
        cell_size_3cam=(384, 224),
        cell_size_4cam=(384, 224),
    ),
    "serve_result": VideoInputDesign(
        question_type="serve_result",
        visual_rationale=(
            "Serve contact, net clearance/cord touch, service-box bounce, and "
            "subsequent return or replay reaction."
        ),
        window_rule="[serve - 0.5s, evidence_end + 1.0s] clamped to clip bounds",
        sampling_mode="nonuniform",
        primary_fps=6.0,
        background_fps=2.0,
        max_frames=24,
        allow_post_clip_extension=False,
        post_terminal_reaction_sec=0.0,
        cell_size_2cam=(480, 288),
        cell_size_3cam=(416, 256),
        cell_size_4cam=(416, 256),
    ),
    "point_terminal_cause": VideoInputDesign(
        question_type="point_terminal_cause",
        visual_rationale=(
            "Deciding shot, net/out/unreturned terminal moment at high density, plus "
            "immediate post-point ball/player aftermath."
        ),
        window_rule=(
            "[deciding_contact - 1.5s, terminal + 2.5s] extending past clip end up to "
            "next_clip_start - 2.0s"
        ),
        sampling_mode="nonuniform",
        primary_fps=6.0,
        background_fps=2.0,
        max_frames=24,
        allow_post_clip_extension=True,
        post_terminal_reaction_sec=2.5,
        cell_size_2cam=(480, 288),
        cell_size_3cam=(416, 256),
        cell_size_4cam=(416, 256),
    ),
    "point_winner_side": VideoInputDesign(
        question_type="point_winner_side",
        visual_rationale=(
            "Serve setup (identifying serving vs receiving side), deciding exchange, "
            "and post-point player reactions (fist pumps, high-fives, dejection) as "
            "auxiliary cues grounded by DB winner label."
        ),
        window_rule=(
            "[point_start, terminal + 4.0s] extending past clip end up to "
            "next_clip_start - 2.0s"
        ),
        sampling_mode="nonuniform",
        primary_fps=4.0,
        background_fps=1.0,
        max_frames=32,
        allow_post_clip_extension=True,
        post_terminal_reaction_sec=4.0,
        cell_size_2cam=(384, 224),
        cell_size_3cam=(384, 224),
        cell_size_4cam=(384, 224),
    ),
}


def estimate_qwen35_video_tokens(
    num_frames: int,
    composed_size: tuple[int, int],
    num_videos: int,
) -> int:
    """Estimate Qwen3.5-4B (M2) visual token count for sampled video items."""
    if num_frames < 1 or num_videos < 1:
        raise ValueError("num_frames and num_videos must be positive")
    width, height = composed_size
    if width < 1 or height < 1:
        raise ValueError(f"Invalid composed_size: {composed_size}")
    t_steps = math.ceil(num_frames / QWEN35_TEMPORAL_PATCH)
    grid_w = math.ceil(width / QWEN35_SPATIAL_STRIDE)
    grid_h = math.ceil(height / QWEN35_SPATIAL_STRIDE)
    return num_videos * t_steps * grid_w * grid_h


def _dedupe_and_cap_frames(
    frames: Sequence[int],
    *,
    anchor_frames: Sequence[int],
    max_frames: int,
) -> tuple[int, ...]:
    unique = sorted(set(frames))
    if len(unique) <= max_frames:
        return tuple(unique)
    anchors = sorted({f for f in anchor_frames if unique[0] <= f <= unique[-1]})
    if len(anchors) >= max_frames:
        indices = [
            round(i * (len(anchors) - 1) / (max_frames - 1)) for i in range(max_frames)
        ]
        return tuple(sorted({anchors[idx] for idx in indices}))
    remaining = max_frames - len(anchors)
    non_anchors = [f for f in unique if f not in set(anchors)]
    if remaining == 1:
        picked = [non_anchors[len(non_anchors) // 2]]
    else:
        picked = [
            non_anchors[round(i * (len(non_anchors) - 1) / (remaining - 1))]
            for i in range(remaining)
        ]
    return tuple(sorted(set(anchors) | set(picked)))


def sample_window_frames(
    *,
    start_frame: int,
    stop_frame: int,
    fps: float,
    design: VideoInputDesign,
    dense_intervals: Sequence[tuple[int, int]] = (),
    anchor_frames: Sequence[int] = (),
) -> tuple[int, ...]:
    """Sample clip-local frame indices uniformly or nonuniformly within max_frames."""
    if stop_frame <= start_frame:
        raise ValueError(f"Empty frame window: [{start_frame}, {stop_frame})")
    last_frame = stop_frame - 1
    candidates: list[int] = []

    if design.sampling_mode == "uniform" or not dense_intervals:
        step = max(1.0, fps / design.primary_fps)
        pos = float(start_frame)
        while pos <= last_frame + 1e-6:
            candidates.append(min(last_frame, int(round(pos))))
            pos += step
        candidates.append(last_frame)
    else:
        bg_fps = design.background_fps or max(1.0, design.primary_fps / 2.0)
        bg_step = max(1.0, fps / bg_fps)
        pos = float(start_frame)
        while pos <= last_frame + 1e-6:
            candidates.append(min(last_frame, int(round(pos))))
            pos += bg_step
        candidates.append(last_frame)

        dense_step = max(1.0, fps / design.primary_fps)
        for lo, hi in dense_intervals:
            clamped_lo = max(start_frame, lo)
            clamped_hi = min(last_frame, hi)
            if clamped_hi < clamped_lo:
                continue
            pos = float(clamped_lo)
            while pos <= clamped_hi + 1e-6:
                candidates.append(min(clamped_hi, int(round(pos))))
                pos += dense_step

    clamped_anchors = [
        max(start_frame, min(last_frame, frame)) for frame in anchor_frames
    ]
    candidates.extend(clamped_anchors)
    return _dedupe_and_cap_frames(
        candidates, anchor_frames=clamped_anchors, max_frames=design.max_frames
    )


def build_video_window_spec(
    *,
    clip_id: str,
    clip_global_start_sec: float,
    clip_num_frames: int,
    fps: float,
    desired_start_frame: int,
    desired_stop_frame: int,
    next_clip_global_start_sec: float | None,
    question_type: DbQaQuestionType,
    camera_ids: Sequence[str],
    layout: VideoLayout,
    dense_intervals: Sequence[tuple[int, int]] = (),
    anchor_frames: Sequence[int] = (),
    token_budget_max: int = DEFAULT_TOKEN_BUDGET_MAX,
) -> VideoWindowSpec:
    """Build a validated VideoWindowSpec with split-overlap and token-budget guards."""
    design = VIDEO_DESIGN_BY_QUESTION_TYPE[question_type]
    start_frame = max(0, desired_start_frame)

    guard_sec: float | None = None
    if next_clip_global_start_sec is not None:
        guard_sec = next_clip_global_start_sec - INTER_CLIP_GUARD_MARGIN_SEC

    if design.allow_post_clip_extension:
        max_stop_frame = desired_stop_frame
        if guard_sec is not None:
            guard_stop_frame = int(
                math.floor((guard_sec - clip_global_start_sec) * fps)
            )
            max_stop_frame = min(max_stop_frame, max(clip_num_frames, guard_stop_frame))
        stop_frame = max(start_frame + 1, max_stop_frame)
    else:
        stop_frame = max(start_frame + 1, min(clip_num_frames, desired_stop_frame))

    start_global_sec = clip_global_start_sec + start_frame / fps
    stop_global_sec = clip_global_start_sec + stop_frame / fps
    extends_beyond_clip_end = stop_frame > clip_num_frames

    if guard_sec is not None and stop_global_sec > guard_sec + 1e-6:
        # Never allow a post-clip extension to approach the next clip.
        stop_frame = max(
            start_frame + 1,
            min(clip_num_frames, int(math.floor((guard_sec - clip_global_start_sec) * fps))),
        )
        stop_global_sec = clip_global_start_sec + stop_frame / fps
        extends_beyond_clip_end = stop_frame > clip_num_frames

    sample_frames = sample_window_frames(
        start_frame=start_frame,
        stop_frame=stop_frame,
        fps=fps,
        design=design,
        dense_intervals=dense_intervals,
        anchor_frames=anchor_frames,
    )
    sample_relative_sec = tuple(
        round((frame - sample_frames[0]) / fps, 6) for frame in sample_frames
    )

    cell_size = design.cell_size_for(layout)
    composed_size = composed_frame_size(cell_size, layout)
    num_videos = video_item_count(len(camera_ids), layout)
    est_tokens = estimate_qwen35_video_tokens(
        len(sample_frames), composed_size, num_videos
    )
    if est_tokens + DEFAULT_TEXT_TOKEN_RESERVE > token_budget_max:
        raise ValueError(
            f"{clip_id}/{question_type} estimated {est_tokens} video tokens + "
            f"{DEFAULT_TEXT_TOKEN_RESERVE} text reserve exceeds {token_budget_max}"
        )

    return VideoWindowSpec(
        clip_id=clip_id,
        start_frame=start_frame,
        stop_frame=stop_frame,
        start_global_sec=round(start_global_sec, 6),
        stop_global_sec=round(stop_global_sec, 6),
        extends_beyond_clip_end=extends_beyond_clip_end,
        next_clip_guard_sec=round(guard_sec, 6) if guard_sec is not None else None,
        fps=fps,
        sampling_mode=design.sampling_mode,
        sample_frames=sample_frames,
        sample_relative_sec=sample_relative_sec,
        camera_ids=tuple(camera_ids),
        layout=layout,
        cell_size=cell_size,
        composed_size=composed_size,
        estimated_video_tokens=est_tokens,
    )
