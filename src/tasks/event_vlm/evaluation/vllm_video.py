"""Carry the evaluator's already sampled frames through vLLM's video URL API."""

from __future__ import annotations

from base64 import b64encode
from collections.abc import Sequence
from io import BytesIO
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tasks.event_vlm.vlm_inputs import VideoFrames

VIDEO_LOADER = "tennis_lab_presampled"


def video_part(video: VideoFrames) -> dict[str, Any]:
    with BytesIO() as buffer:
        np.savez(buffer, frames=video.frames, indices=video.indices, fps=video.fps)
        payload = b64encode(buffer.getbuffer()).decode("ascii")
    return {
        "type": "video_url",
        "video_url": {"url": f"data:video/x-numpy;base64,{payload}"},
    }


def user_video_messages(
    question: str, videos: Sequence[VideoFrames]
) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                *(video_part(video) for video in videos),
                {"type": "text", "text": question},
            ],
        }
    ]


class PresampledVideoLoader:
    """Support the offline runner's lossless RGB and native timestamp payload."""

    @classmethod
    def load_bytes(
        cls, data: bytes, *, num_frames: int, **kwargs: Any
    ) -> tuple[NDArray[np.uint8], dict[str, Any]]:
        if num_frames != -1:
            raise ValueError("Presampled videos require num_frames=-1")
        with np.load(BytesIO(data), allow_pickle=False) as payload:
            video = VideoFrames(
                payload["frames"],
                fps=float(payload["fps"].item()),
                frame_indices=tuple(payload["indices"].tolist()),
            )
        total = video.indices[-1] + 1
        return video.frames, {
            "fps": video.fps,
            "total_num_frames": total,
            "frames_indices": list(video.indices),
            "duration": total / video.fps,
            "video_backend": VIDEO_LOADER,
            "do_sample_frames": False,
        }
