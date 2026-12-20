from __future__ import annotations

import io

import numpy as np
import pytest

from src.tasks.event_vlm.db_qa.legacy_bundle import read_v1_jpegs
from tests.support.tasks.event_generation import inputs as inputs


def test_v1_jpeg_arrays_reject_data_after_the_canonical_frame_list() -> None:
    stream = io.BytesIO()
    frame = b"\xff\xd8example\xff\xd9"
    np.save(stream, np.array([frame], dtype=object))
    with pytest.raises(ValueError, match="Unexpected DB QA v1 JPEG array encoding"):
        read_v1_jpegs(io.BytesIO(stream.getvalue() + b"unexpected trailing bytes"), 1)
