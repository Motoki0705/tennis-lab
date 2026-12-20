from src.tasks.event_vlm.schema import (
    Asset,
    Candidate,
    FrameClock,
    GroundTruth,
    Split,
    TargetView,
    UpstreamPeak,
    Window,
    WindowView,
)
from src.tasks.event_vlm.sft.chat import Example, make_example


def _example(split: Split = "train", *, has_truth: bool = True) -> Example:
    clip = f"video/clip_{split}"
    candidate = Candidate(
        clip_id=clip,
        candidate_id=f"{clip}/upstream_pred/11-shot",
        split=split,
        source="upstream_pred",
        original_frame=11,
        original_fps=(20, 1),
        camera_views=(TargetView(camera_id="cam0", pts=111, time_base=(1, 20)),),
        upstream=UpstreamPeak(kind="shot", score=0.8),
        match="misclassified" if has_truth else "fp",
        ground_truth=(
            GroundTruth(
                event_id="e001",
                original_frame=11,
                kind="bounce",
                subtype="bounce",
                annotation_status="certain",
            )
            if has_truth
            else None
        ),
        score_clip_outcome="fp",
        annotation_coverage=True,
    )
    window = Window(
        candidate_id=candidate.candidate_id,
        clip_id=clip,
        split=split,
        original_fps=(20, 1),
        clip_frames=31,
        source_start=0,
        source_stop=31,
        target_frame=11,
        camera_views=(
            WindowView(
                camera_id="cam0",
                source=Asset(path=f"{clip}/cam0.mp4", sha256="e" * 64),
                video=Asset(path=f"{clip}/window.mp4", sha256="f" * 64),
                size=(80, 48),
                source_clock=FrameClock(time_base=(1, 20), first_pts=100, pts_step=1),
                window_clock=FrameClock(time_base=(1, 20), first_pts=0, pts_step=1),
            ),
        ),
    )
    return make_example(candidate, window)
