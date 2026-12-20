from __future__ import annotations

from io import BytesIO

import av

from src.tasks.event_vlm.serving.gateway.media import encode_preview
from tests.support.tasks.event_gateway import _video


def test_preview_preserves_nonuniform_timestamps_and_rgb_order() -> None:
    with av.open(BytesIO(encode_preview(_video()))) as video:
        frames = list(video.decode(video=0))
    assert [frame.time for frame in frames] == [0, 0.1, 0.35]
    assert [
        int(frame.to_ndarray(format="rgb24").mean(axis=(0, 1)).argmax())
        for frame in frames
    ] == [0, 1, 2]
