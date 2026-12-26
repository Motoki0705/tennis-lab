"""The files of the review page: a run that goes on, and the list of the sets."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from src.tasks.mono_scene_fm.multiview import inspection_files
from src.tasks.mono_scene_fm.multiview.inspection_files import (
    Earlier,
    Writer,
    compact,
    write_page,
    write_set,
)


class Source:
    def __init__(self, label: str = "v1", broken: str = "") -> None:
        self.names, self.label, self.broken = ["a", "b", "c"], label, broken

    def read(self, name: str) -> Any:
        if name == self.broken:
            raise ValueError(f"broken: {name}")
        return name


@pytest.fixture
def drawn(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The names of the clips whose movies were drawn."""
    result: list[str] = []

    def write(self: Writer, name: str, drawn: bool) -> dict[str, Any]:
        self.source.read(name)
        row = dict(
            id=name,
            frames=1,
            video=f"v/{name}.mp4",
            plain=f"v/{name}-raw.mp4" if self.plain else None,
            data=f"d/{name}.json",
            version=self.source.label,
        )
        if not drawn:
            result.append(name)
        for key in ("video", "plain", "data"):
            if row[key]:
                compact(0, self.output / str(row[key]))
        return row

    monkeypatch.setattr(Writer, "write", write)
    monkeypatch.setattr(
        inspection_files,
        "ProcessPoolExecutor",
        lambda jobs, _, start, args: ThreadPoolExecutor(jobs, "clip", start, args),
    )
    return result


def writer(output: Path, source: Source, *, plain: bool = True) -> Writer:
    return Writer(source, output, None, plain, 1, 1)


def ids(output: Path) -> list[str]:
    return [r["id"] for r in json.loads((output / "index.json").read_bytes())]


def test_a_stopped_run_goes_on(tmp_path: Path, drawn: list[str]) -> None:
    broken = writer(tmp_path, Source(broken="b"))
    with pytest.raises(ValueError, match="broken: b"):
        write_set(broken, ["c", "b"], rewrite=False, jobs=1)
    assert ids(tmp_path) == ["c"]
    whole = writer(tmp_path, Source())
    write_set(whole, whole.source.names, rewrite=False, jobs=2)
    assert ids(tmp_path) == ["a", "b", "c"] and sorted(drawn) == ["a", "b", "c"]
    write_set(whole, ["a"], rewrite=True, jobs=1)
    assert len(drawn) == 3  # the data again, but no movie


def test_a_set_has_one_version(tmp_path: Path, drawn: list[str]) -> None:
    write_set(writer(tmp_path, Source()), ["a"], rewrite=False, jobs=1)
    with pytest.raises(ValueError, match="another version"):
        write_set(writer(tmp_path, Source("v2")), ["b"], rewrite=False, jobs=1)
    assert ids(tmp_path) == ["a"] == drawn


def test_the_page_finds_every_set(tmp_path: Path) -> None:
    compact([dict(rec="video_000"), dict(rec="video_002")], tmp_path / "index.json")
    for match in ("match_007", "match_001"):
        compact([dict(rec=match)], tmp_path / match / "index.json")
    write_page(tmp_path)
    sets = json.loads((tmp_path / "sets.json").read_bytes())
    assert [(s["index"], s["reviews"]) for s in sets] == [
        ("index.json", "reviews_3cam_3d_v1"),
        ("match_001/index.json", "reviews_match_001_3d_v1"),
        ("match_007/index.json", "reviews_match_007_3d_v1"),
    ]
    assert sets[0]["renamed"]["video_002"] == "match_006" and not sets[1]["renamed"]
    assert "sets.json" in (tmp_path / "index.html").read_text()


def test_a_match_cannot_be_in_two_sets(tmp_path: Path) -> None:
    """video_000 is match_004, which the standard pipeline may also reconstruct."""
    compact([dict(rec="video_000")], tmp_path / "index.json")
    compact([dict(rec="match_004")], tmp_path / "match_004/index.json")
    with pytest.raises(ValueError, match="two sets"):
        write_page(tmp_path)


def test_the_undrawn_movie_of_an_earlier_set_is_used_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = tmp_path / "old"
    players = dict(near=dict(cover=1.0), far=dict(cover=0.5, pose=0.2))
    files = dict(plain="v/a-raw.mp4", data="d/a.json")
    row: dict[str, Any] = dict(id="a", version="v1", **files, **players)
    compact([row], old / "index.json")
    body = dict(near=[None, [0], [0]], far=[None] * 3)
    data = dict(frames=3, joints=dict(near=[], far=[]), body=body)
    compact(data, old / "d/a.json")
    (old / "v").mkdir()
    (old / "v/a-raw.mp4").write_bytes(b"pictures")
    drawn: list[Any] = []
    monkeypatch.setattr(inspection_files, "shown_views", lambda clip: [])
    monkeypatch.setattr(
        inspection_files,
        "render",
        lambda name, views, marked, plain, **_: drawn.append((marked.name, plain)),
    )
    monkeypatch.setattr(
        inspection_files, "document", lambda clip, body, before: [clip, before]
    )
    monkeypatch.setattr(
        inspection_files, "summary", lambda clip, views, before: dict(was=before)
    )
    new = tmp_path / "new"
    made = Writer(Source("v2"), new, None, True, 1, 1, Earlier(old)).write("a", False)
    assert drawn == [("a.mp4", None)]
    assert (new / "v/a-raw.mp4").read_bytes() == b"pictures"
    assert json.loads((new / "d/a.json").read_bytes()) == ["a", data]
    # A set made before the share of the poses was counted gets it from its data.
    assert made["was"] == dict(row, near=dict(cover=1.0, pose=0.667))
    assert made["version"] == "v2"
    assert Earlier(old).label == "v1"


def test_an_earlier_set_without_undrawn_movies_stops_the_run(tmp_path: Path) -> None:
    compact([dict(id="a", version="v1", plain=None)], tmp_path / "index.json")
    with pytest.raises(ValueError, match="without drawings"):
        Earlier(tmp_path).copy_plain("a", tmp_path / "new.mp4")
