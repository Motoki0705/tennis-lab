"""Pinned local evidence. No database, raw recordings or test-clip contents."""

from pathlib import Path
from typing import Any

import pytest

from src.tasks.mono_scene_fm.generate_dataset.contacts import contact_runs
from src.tasks.mono_scene_fm.generate_dataset.scene import read_scene
from src.tasks.mono_scene_fm.generate_dataset.source import Match
from src.tennis_scene.evaluation.match import read_match_splits
from src.tennis_scene.match_layout import MatchLayout
from src.utils.paths import PROJECT_ROOT


@pytest.mark.local_data
def test_frozen_split_selected_before_any_clip_read_and_serves_agree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = MatchLayout.under(PROJECT_ROOT / "data", "match_001").root.resolve()
    splits, _ = read_match_splits(MatchLayout(root))
    forbidden = set(splits.test) | {"clip_013", "clip_054", "clip_062"}
    original = Path.open

    def check_path(path: Path, *args: Any, **kwargs: Any) -> object:
        assert forbidden.isdisjoint(path.parts), path
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", check_path)
    match = Match.open(root)
    assert len(match.selected) == 55 and set(match.selected).isdisjoint(forbidden)
    for name in forbidden:
        with pytest.raises(ValueError, match="Forbidden"):
            match.clip(name)
    for name, expected in (
        ("clip_000", [(132, 326)]),
        ("clip_002", [(78, 124), (659, 1465)]),
    ):
        scene = read_scene(match.clip(name))
        assert [
            (r.first.frame, r.end) for r in contact_runs(name, scene.events)
        ] == expected
    # A retained exclusion at f480 separates e015 from the later live bounce.
    with pytest.raises(ValueError, match="f530"):
        contact_runs("clip_058", read_scene(match.clip("clip_058")).events)
