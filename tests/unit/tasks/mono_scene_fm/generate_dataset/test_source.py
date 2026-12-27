"""Out-of-scope clip names must fail before even resolving a scene reference."""

from pathlib import Path

import pytest

from src.tasks.mono_scene_fm.generate_dataset.source import Match
from src.tennis_scene.match_layout import MatchLayout


def test_clip_lookup_stops_before_opening_unknown_excluded_and_test_files(
    tmp_path: Path,
) -> None:
    match = Match(
        MatchLayout(tmp_path / "match_001"),
        {"clip_000": "train", "clip_002": "val"},
        {},
    )
    for name in ("clip_004", "clip_013", "clip_054", "clip_062", "../clip_000"):
        with pytest.raises(ValueError, match="Forbidden clip"):
            match.clip(name)
