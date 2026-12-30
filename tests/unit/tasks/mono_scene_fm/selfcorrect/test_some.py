"""The fixed list of views is what the rule gives, whatever the order of the rows."""

import json
from collections import Counter, defaultdict

import pytest

from src.tasks.mono_scene_fm.selfcorrect import some


def rows():
    """The scored views as the versions have them, by their names alone."""
    files = json.loads(some.PLAN.read_text())["views"]
    clips = {file.rsplit("-", 1)[0] for file in files}
    sets = {"match_001": 4, "match_006": 3}
    former = {"video_002": "match_006"}
    found: dict[str, list[dict[str, str]]] = {part: [] for part in sets}
    for clip in sorted(clips, reverse=True):
        part = former.get(clip.split("-")[0], clip.split("-")[0])
        found[part] += [
            dict(clip=clip, camera=f"cam{i}", file=f"{clip}-cam{i}.npz")
            for i in range(sets[part])
        ]
    return found


def test_the_list_is_that_of_the_rule():
    scored = rows()
    assert {k: len(v) for k, v in scored.items()} == dict(match_001=44, match_006=111)
    views = some.planned(scored)
    assert len(views) == len(set(views)) == 59
    cameras = defaultdict(list)
    for part, file in views:
        clip, camera = file.removesuffix(".npz").rsplit("-", 1)
        cameras[part, clip].append(camera)
    assert Counter((part, len(v)) for (part, _), v in cameras.items()) == {
        ("match_001", 2): 11,
        ("match_006", 1): 37,
    }
    assert all(len({*v}) == len(v) for v in cameras.values())
    # No camera has more than its share.
    for part, count in dict(match_001=4, match_006=3).items():
        its = Counter(c for (p, _), v in cameras.items() if p == part for c in v)
        assert len(its) == count and max(its.values()) - min(its.values()) <= 1
    # The names in their order, and their cameras in turns.
    first = [file for part, file in views if part == "match_006"][:4]
    assert [f[-8:-4] for f in first] == ["cam0", "cam1", "cam2", "cam0"]
    assert first == sorted(first)
    # Any first part of the list has both matches at the same pace.
    for n in range(1, 60):
        done = Counter(part for part, _ in views[:n])
        assert abs(done["match_001"] / 22 - done["match_006"] / 37) < 0.06


def test_another_list_stops_the_job():
    scored = rows()
    views = scored["match_001"]
    scored["match_001"] = [r for r in views if r["camera"] != "cam0"]
    with pytest.raises(ValueError, match="other views than the rule"):
        some.planned(scored)
    with pytest.raises(ValueError, match="match_001, match_006"):
        some.planned({"match_001": scored["match_001"]})
