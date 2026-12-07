"""Tests for src/tennis_scene/human_annotation/timeline.py."""

import pytest

from src.tennis_scene.human_annotation.timeline import (
    source_coverage_sec,
    source_frame_index,
    timeline_extent_sec,
)


class TestSourceFrameIndex:
    def test_identity_mapping(self) -> None:
        assert source_frame_index(1.0, offset_sec=0.0, fps=30.0, frame_count=300) == 30

    def test_offset_shifts_local_time(self) -> None:
        # local = global + offset
        assert source_frame_index(1.0, offset_sec=0.5, fps=30.0, frame_count=300) == 45
        assert source_frame_index(1.0, offset_sec=-1.0, fps=30.0, frame_count=300) == 0

    def test_rounds_to_nearest_frame(self) -> None:
        assert source_frame_index(0.016, offset_sec=0.0, fps=30.0, frame_count=10) == 0
        assert source_frame_index(0.017, offset_sec=0.0, fps=30.0, frame_count=10) == 1

    def test_out_of_range_returns_none(self) -> None:
        assert source_frame_index(-0.5, offset_sec=0.0, fps=30.0, frame_count=10) is None
        assert source_frame_index(1.0, offset_sec=0.0, fps=30.0, frame_count=10) is None

    def test_invalid_args_raise(self) -> None:
        with pytest.raises(ValueError, match="fps"):
            source_frame_index(0.0, offset_sec=0.0, fps=0.0, frame_count=10)
        with pytest.raises(ValueError, match="frame_count"):
            source_frame_index(0.0, offset_sec=0.0, fps=30.0, frame_count=-1)


class TestCoverageAndExtent:
    def test_coverage(self) -> None:
        assert source_coverage_sec(offset_sec=-1.0, duration_sec=8.0) == (1.0, 9.0)
        assert source_coverage_sec(offset_sec=2.0, duration_sec=8.0) == (-2.0, 6.0)

    def test_extent_is_union(self) -> None:
        assert timeline_extent_sec([(0.0, 10.0), (1.0, 9.0), (-2.0, 3.0)]) == (-2.0, 10.0)

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            timeline_extent_sec([])
