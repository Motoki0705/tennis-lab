"""Restrict window teachers to listed source frames; every other frame is masked."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from src.tasks.ball_detection.data.selection import TrainingInputs
from src.tasks.base.annotation.contracts import Document

if TYPE_CHECKING:
    from src.tasks.ball_detection.data.windows.plan import TemporalTargets


class TeacherFrames(Document):
    """The only frames of each selected clip whose annotation may be taught.

    Images keep the native frame rate. ``source`` names where the frames come from,
    for example the file and digest of an input table.
    """

    source: dict[str, str]
    clips: dict[str, list[int]]

    def check(self, inputs: TrainingInputs) -> None:
        if self.clips.keys() != inputs.clips.keys():
            raise ValueError("Teacher frames must list exactly the selected clips")
        for clip_id, frames in self.clips.items():
            count = inputs.clips[clip_id].metadata.frame_count
            if not frames or np.any(np.diff(frames) <= 0) or not 0 <= frames[0] <= frames[-1] < count:
                raise ValueError(f"{clip_id}: teacher frames must increase within the clip")

    def restrict(self, clip_id: str, targets: TemporalTargets) -> TemporalTargets:
        taught: NDArray[np.bool_] = np.zeros(len(targets.codes), dtype=np.bool_)
        taught[self.clips[clip_id]] = True
        return replace(
            targets,
            codes=np.where(taught, targets.codes, np.uint8(0)),
            uv=np.where(taught[:, None], targets.uv, np.float32(0)),
            occlusion=[
                value if keep else None
                for value, keep in zip(targets.occlusion, taught, strict=True)
            ],
        )

    def identity(self) -> dict[str, Any]:
        """What a training record keeps; the manifest copied into the run has the list."""
        return dict(
            source=self.source,
            clips=len(self.clips),
            frames=sum(map(len, self.clips.values())),
            sha256=self.sha256,
        )
