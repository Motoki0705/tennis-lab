"""Importing a match from cards that are inserted one after another."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import src.tennis_scene.card_import.cards as cards_module
import src.tennis_scene.card_import.importer as importer_module
from src.tennis_scene.card_import.cards import inserted_cards
from src.tennis_scene.card_import.importer import Card, ImportSettings, MatchImporter
from src.tennis_scene.card_import.windows import WindowsDrives
from src.tennis_scene.human_annotation.capture_sync import read_capture_sync
from src.tennis_scene.human_annotation.project import ClipSource
from src.utils.video.gopro import LocalMedia, read_chapter
from tests.support.gopro_files import write_chapter

MATCH = datetime(2026, 12, 22, 10, 18, 34, tzinfo=UTC)
UTC_AT_MATCH = datetime(2026, 12, 22, 1, 18, 34, tzinfo=UTC)
# Camera body number: (mark in the video, seconds it started after MATCH).
CAMERAS = {1: (b"\x11", -9), 2: (b"\x22", -2), 3: (b"\x33", 0)}
LENGTH = 60


class ScriptedConsole:
    """Answers questions by a word in them; an unexpected question fails."""

    def __init__(self, **answers: list[str]) -> None:
        self.answers = answers
        self.lines: list[str] = []

    def say(self, text: str) -> None:
        self.lines.append(text)

    def progress(self, text: str) -> None:
        pass

    def ask(self, question: str) -> str:
        for word, replies in self.answers.items():
            if word in question and replies:
                return replies.pop(0)
        raise AssertionError(f"unexpected question: {question}")

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


@pytest.fixture(autouse=True)
def shared_hits(monkeypatch):
    """The fixture videos hold no real sound: every camera hears the same hits."""
    hits = np.random.default_rng(3).uniform(2, LENGTH - 12, 25)
    level = np.random.default_rng(4)

    def read(sound, *, sample_rate, container_time):
        data = sound.getvalue()
        source = SimpleNamespace(
            name="sound", size=len(data), read=lambda at, length: data[at : at + length]
        )
        mark = read_chapter(source).camera_mark
        start = {m.hex(): s for m, s in CAMERAS.values()}[mark]
        samples = level.normal(0, 1e-3, LENGTH * sample_rate).astype(np.float32)
        for hit in hits:
            at = round((hit - start) * sample_rate)
            samples[at : at + 80] += np.sin(np.arange(80) * 2 * np.pi * 0.25)
        return samples

    monkeypatch.setattr(importer_module, "read_audio_mono", read)


def make_card(folder: Path, number: int, *, match_offset: float = 0) -> Card:
    """One camera's card: a short test clip and a match in two files."""
    folder.mkdir()
    mark, late = CAMERAS[number]
    start = MATCH + timedelta(seconds=match_offset + late)
    gps = UTC_AT_MATCH + timedelta(seconds=match_offset + late)
    write_chapter(
        folder / "GOPR0004.MP4", camera=mark, created=MATCH - timedelta(hours=1)
    )
    half = LENGTH // 2
    for index, name in enumerate(("GOPR0005.MP4", "GP010005.MP4")):
        write_chapter(
            folder / name,
            camera=mark,
            created=start + timedelta(seconds=index * half),
            gps_start=gps + timedelta(seconds=index * half),
            seconds=half,
            seed=number * 10 + index,
        )
    return Card(
        f"card {number}", tuple(LocalMedia(p) for p in sorted(folder.iterdir()))
    )


def settings(root: Path, *extra: Path) -> ImportSettings:
    matches = root / "tennis_multiview/matches"
    return ImportSettings(
        matches_dir=matches,
        numbered_dirs=(matches, *extra),
        camera_numbers=root / "config/gopro_cameras.json",
        camera_count=3,
        min_minutes=0.5,
        free_reserve_bytes=0,
        sample_rate=8000,
        envelope_rate=100.0,
    )


def snapshot(folder: Path) -> dict[str, tuple[bytes, int]]:
    return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir()}


def test_cards_in_any_order_become_one_match(tmp_path):
    cards = [make_card(tmp_path / f"card{n}", n) for n in (3, 1, 2)]
    before = [snapshot(tmp_path / f"card{n}") for n in (3, 1, 2)]
    other = tmp_path / "other_disk"
    (other / "match_007").mkdir(parents=True)
    console = ScriptedConsole(番号=[""], 何番=["3", "1", "x", "3", "2"])

    (layout,) = MatchImporter(settings(tmp_path / "data", other), console).run(cards)

    assert layout.match_id == "match_008"  # The other disk already uses 007.
    videos = layout.discover_camera_paths()
    marks = [read_chapter(LocalMedia(path)).camera_mark for path in videos]
    assert marks == ["11", "22", "33"]  # By the number on the body, not by card.
    capture = json.loads((layout.root / "capture.json").read_text("utf-8"))
    for path, camera in zip(videos, capture["cameras"], strict=True):
        assert hashlib.md5(path.read_bytes()).hexdigest() == camera["md5"]
        assert camera["chapters"] == ["GOPR0005.MP4", "GP010005.MP4"]
        assert camera["duration_sec"] == LENGTH
    sync = read_capture_sync(
        layout.root, [ClipSource(path=p, camera_id=p.stem) for p in videos]
    )
    assert sync is not None and sync.confident and sync.method == "gps+audio"
    assert [sync.offsets_sec[p.stem] for p in videos] == pytest.approx(
        [9, 2, 0], abs=5e-3
    )
    assert sorted(p.name for p in layout.root.iterdir()) == ["capture.json", "raw"]
    # The storage rules allow nothing but matches/ in this folder.
    assert [p.name for p in layout.root.parents[1].iterdir()] == ["matches"]
    assert "0.5分より短い録画 1 本" in console.text
    assert [snapshot(tmp_path / f"card{n}") for n in (3, 1, 2)] == before


def test_interrupted_import_continues_with_the_remaining_cards(tmp_path):
    cards = {n: make_card(tmp_path / f"card{n}", n) for n in CAMERAS}
    config = settings(tmp_path / "data")
    with pytest.raises(RuntimeError, match="2/3 台"):
        MatchImporter(config, ScriptedConsole(番号=[""], 何番=["1", "2"])).run(
            [cards[1], cards[2]]
        )
    assert list(config.matches_dir.glob("match_*")) == []
    (staging,) = config.matches_dir.glob(".import_*")
    (staging / "raw" / "33.part").write_bytes(b"cut off copy")

    console = ScriptedConsole(続き=[""], 何番=["3"])
    (layout,) = MatchImporter(config, console).run([cards[2], cards[3]])
    assert len(layout.discover_camera_paths()) == 3
    assert "カメラ2は取り込み済み" in console.text
    assert not staging.exists() and layout.match_id == "match_001"


def test_stop_while_naming_the_match_loses_nothing(tmp_path, monkeypatch):
    cards = [make_card(tmp_path / f"card{n}", n) for n in CAMERAS]
    config = settings(tmp_path / "data")
    with monkeypatch.context() as patch:
        patch.setattr(MatchImporter, "_next_match_id", lambda self: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            MatchImporter(config, ScriptedConsole(番号=[""], 何番=["1", "2", "3"])).run(
                cards
            )
    (layout,) = MatchImporter(config, ScriptedConsole(続き=[""])).run([])
    marks = [
        read_chapter(LocalMedia(p)).camera_mark for p in layout.discover_camera_paths()
    ]
    assert marks == ["11", "22", "33"]


def test_wrongly_written_video_is_copied_again(tmp_path, monkeypatch):
    cards = [make_card(tmp_path / f"card{n}", n) for n in CAMERAS]
    real = importer_module._read_back
    damaged: list[Path] = []

    def read_back(path, stop):
        if path.name == "22.mp4" and not damaged:
            damaged.append(path)
            return "0" * 32, None
        return real(path, stop)

    monkeypatch.setattr(importer_module, "_read_back", read_back)
    console = ScriptedConsole(番号=[""], 何番=["1", "2", "3"])
    (layout,) = MatchImporter(settings(tmp_path / "data"), console).run(
        [*cards, cards[1]]
    )
    assert "カメラ2の動画が正しく保存されていません" in console.text
    capture = json.loads((layout.root / "capture.json").read_text("utf-8"))
    assert [c["number"] for c in capture["cameras"]] == [1, 2, 3]


def test_camera_with_a_wrong_clock_is_never_guessed(tmp_path):
    """Its recording is taken only after the person picks it from the list."""
    cards = [make_card(tmp_path / f"card{n}", n) for n in (1, 2)]
    cards.append(make_card(tmp_path / "card3", 3, match_offset=86_400))
    console = ScriptedConsole(取り込む=[""], 何番=["1", "2"], この試合=[""])
    config = settings(tmp_path / "data")
    with pytest.raises(RuntimeError, match="2/3 台"):
        MatchImporter(config, console).run(cards)
    assert "同じ時刻の録画がありません" in console.text

    console = ScriptedConsole(続き=[""], この試合=["9", "1"], 何番=["3"])
    (layout,) = MatchImporter(config, console).run([cards[2]])
    assert "一覧の番号" in console.text
    capture = json.loads((layout.root / "capture.json").read_text("utf-8"))
    # The sound still fits, but satellite time is a day off: say so.
    assert capture["sync"]["ok"] is False


def test_imported_match_is_marked_and_not_offered_again(tmp_path):
    cards = [make_card(tmp_path / f"card{n}", n) for n in CAMERAS]
    config = settings(tmp_path / "data")
    MatchImporter(config, ScriptedConsole(番号=[""], 何番=["1", "2", "3"])).run(cards)
    console = ScriptedConsole(番号=[""])
    with pytest.raises(RuntimeError, match="取り込む録画がありません"):
        MatchImporter(config, console).run(cards[:1])
    assert "取り込み済み match_001" in console.text


class LooseContact(LocalMedia):
    """The index can be read, but reading the pictures fails."""

    def stream(self, offset, length):
        if offset == read_chapter(LocalMedia(self.path)).media_offset:
            raise OSError("device not ready")
        return super().stream(offset, length)


def test_failing_card_can_be_inserted_again(tmp_path):
    cards = [make_card(tmp_path / f"card{n}", n) for n in CAMERAS]
    failing = Card(
        "card 1", tuple(LooseContact(p) for p in sorted((tmp_path / "card1").iterdir()))
    )
    console = ScriptedConsole(番号=[""], 何番=["1", "2", "3"])
    importer = MatchImporter(settings(tmp_path / "data"), console)
    (layout,) = importer.run([failing, *cards])
    assert "カードを差し直してください" in console.text
    assert len(layout.discover_camera_paths()) == 3


# ---- card readers of the Windows host --------------------------------------------


class FakeDrives:
    """Successive looks at the drives: each a mapping of root to file sizes."""

    def __init__(self, *looks):
        self.looks = list(looks)
        self.now = {}

    def cards(self):
        if not self.looks:
            raise KeyboardInterrupt
        self.now = self.looks.pop(0)
        return list(self.now)

    def folders(self, folder):
        if self.now[folder[:3]] is None:
            raise OSError("device not ready")
        return [folder + "\\100GOPRO"]

    def videos(self, folder):
        found = self.now[folder[:3]].items()
        return [SimpleNamespace(path=name, size=size) for name, size in found]


def test_each_inserted_card_is_read_once(monkeypatch):
    monkeypatch.setattr(cards_module.time, "sleep", lambda seconds: None)
    a, b = {"GOPR0001.MP4": 5}, {"GOPR0001.MP4": 6}
    drives = FakeDrives(
        {}, {"F:\\": None}, {"F:\\": a}, {"F:\\": a}, {"F:\\": b}, {}, {"F:\\": b}
    )
    seen = []
    with pytest.raises(KeyboardInterrupt):
        for card in inserted_cards(drives):  # type: ignore[arg-type]
            seen.append(card.files[0].size)
    assert seen == [5, 6, 6]  # Not ready, a, b swapped in, and b inserted again.


SERVER = """#!{python}
import sys
out = sys.stdout.buffer
for line in sys.stdin:
    kind, *rest = line.rstrip("\\n").split("\\t")
    if kind == "read":
        path, offset, length = rest
        out.write(b"ok %d\\n" % int(length))
        data = open(path, "rb").read()[int(offset):][:int(length)]
        out.write(data); out.flush()
        if len(data) < int(length):
            sys.exit(1)
    else:
        out.write(b"error 9\\nnot ready"); out.flush()
"""


def test_abandoned_or_failed_reads_do_not_corrupt_the_next_answer(
    tmp_path, monkeypatch
):
    server = tmp_path / "powershell.exe"
    server.write_text(SERVER.format(python=sys.executable))
    server.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    data = bytes(range(256)) * 20_000
    video = tmp_path / "video"
    video.write_bytes(data)
    with WindowsDrives() as drives:
        assert (
            b"".join(drives.stream(str(video), 1000, 3_000_000)) == data[1000:3_001_000]
        )
        with pytest.raises(ZeroDivisionError):
            for _ in drives.stream(str(video), 0, len(data)):
                raise ZeroDivisionError
        assert b"".join(drives.stream(str(video), 7, 9)) == data[7:16]
        with pytest.raises(OSError, match="not ready"):
            drives.cards()
        with pytest.raises(OSError, match="途中で止まりました"):
            list(drives.stream(str(video), 0, len(data) + 1))
        assert b"".join(drives.stream(str(video), 7, 9)) == data[7:16]
