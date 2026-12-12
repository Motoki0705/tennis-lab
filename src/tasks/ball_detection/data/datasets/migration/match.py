"""One-time conversion reads the original match position file as recorded."""

from typing import Any

from src.tasks.ball_detection.data.datasets.integrity import parse_json
from src.tasks.ball_detection.generate_dataset.frame_store.sources.recording import (
    MatchInputs as RecordingInputs,
)


class MatchInputs(RecordingInputs):
    def positions(self, path: str) -> dict[str,Any]:
        return dict(parse_json(self.read(path)))
