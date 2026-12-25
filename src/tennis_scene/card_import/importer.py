"""Collect the recordings of one match from several cards and store the match.

Cards are read one after another in any order. Every camera's chapters are
joined into one video next to the other matches, read back and compared, and
the match appears under its number only when all cameras are complete. Nothing
is ever written to a card.
"""

from __future__ import annotations

import errno
import hashlib
import io
import json
import os
import re
import shutil
import threading
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Protocol, cast

from src.tennis_scene.card_import.recordings import (
    Recording,
    find_recordings,
    same_match,
)
from src.tennis_scene.card_import.sync import CameraClock, decide_sync, fit_clock
from src.tennis_scene.human_annotation.audio_sync import SoundTrack, build_sound_track
from src.tennis_scene.human_annotation.capture_sync import (
    CAPTURE_FILENAME,
    IMPORT_AUTHOR,
)
from src.tennis_scene.match_layout import MatchLayout
from src.utils.video.audio import read_audio_mono
from src.utils.video.gopro import (
    LocalMedia,
    MediaSource,
    SideTracks,
    join_chapters,
    read_chapter,
)

_STAGING = re.compile(r"\.import_\d{8}_\d{6}")
_READ_BYTES = 1 << 24


class Console(Protocol):
    """How the tool talks to the person who changes the cards."""

    def say(self, text: str) -> None: ...

    def ask(self, question: str) -> str: ...

    def progress(self, text: str) -> None: ...


@dataclass(frozen=True)
class Card:
    label: str
    files: tuple[MediaSource, ...]


@dataclass(frozen=True)
class ImportSettings:
    matches_dir: Path
    # A number is free only if no copy of the data root uses it.
    numbered_dirs: tuple[Path, ...]
    camera_numbers: Path  # Belongs to the PC and its cameras, not to the data.
    camera_count: int
    min_minutes: float
    free_reserve_bytes: int
    sample_rate: int
    envelope_rate: float


@dataclass(frozen=True)
class Analysis:
    md5: str
    clock: CameraClock | None
    sound: SoundTrack | None
    sound_problem: str | None


@dataclass
class PendingMatch:
    """A match whose cameras are still being collected."""

    folder: Path
    started: datetime
    duration_sec: float
    cameras: dict[str, dict[str, object]] = field(default_factory=dict)
    analyses: dict[str, Future[Analysis]] = field(default_factory=dict)

    @property
    def notes(self) -> Path:
        """What is needed to continue later; removed from the finished match."""
        return self.folder / ".import"

    @property
    def header(self) -> Path:
        return self.notes / "match.json"

    def video(self, mark: str) -> Path:
        return self.folder / "raw" / f"{mark}.mp4"

    def record(self, mark: str) -> Path:
        return self.notes / f"camera_{mark}.json"

    def ordered_cameras(self) -> list[dict[str, object]]:
        """Cameras by the number on the body: this order becomes cam0, cam1, ..."""
        return sorted(
            self.cameras.values(), key=lambda camera: cast(int, camera["number"])
        )

    def final_videos(self) -> list[tuple[Path, Path]]:
        """Each video under its working name and under its name in the match."""
        return [
            (
                self.video(str(camera["camera_mark"])),
                self.folder / f"raw/cam{index}.mp4",
            )
            for index, camera in enumerate(self.ordered_cameras())
        ]


def _write_json(path: Path, document: object) -> None:
    partial = path.with_name(path.name + ".part")
    text = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
    partial.write_text(text, encoding="utf-8")
    partial.replace(path)


class _Stopped(Exception):
    """The command ended while a finished video was still being read."""


def _read_back(path: Path, stop: threading.Event) -> tuple[str, SideTracks]:
    """Read once what the disk holds, not what the page cache remembers."""
    side = SideTracks(read_chapter(LocalMedia(path)))
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb", buffering=0) as stream:
        os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        while block := stream.read(_READ_BYTES):
            if stop.is_set():
                raise _Stopped
            digest.update(block)
            side.feed(block)
    return digest.hexdigest(), side


class MatchImporter:
    """State of one run of the import command."""

    def __init__(self, settings: ImportSettings, console: Console) -> None:
        self._settings = settings
        self._console = console
        self._pending: list[PendingMatch] = []
        # One worker: reading back must not compete with itself for the disk.
        self._worker = ThreadPoolExecutor(max_workers=1)
        self._stop = threading.Event()

    # ---- the whole run -------------------------------------------------------

    def run(self, cards: Iterable[Card]) -> list[MatchLayout]:
        """Take cards until every chosen match is complete."""
        try:
            self._resume()
            stored = self._store_complete()
            if self._pending or not stored:
                for card in cards:
                    self._take(card)
                    stored += self._store_complete()
                    if stored and not self._pending:
                        break
            if self._pending or not stored:
                raise RuntimeError(self._missing() or "取り込む録画がありませんでした")
            return stored
        finally:
            self._stop.set()
            self._worker.shutdown(wait=True, cancel_futures=True)

    def _missing(self) -> str:
        return "\n".join(
            f"{match.started:%m/%d %H:%M} の試合は {len(match.cameras)}/"
            f"{self._settings.camera_count} 台分だけ取り込みました。"
            "同じコマンドで続きから再開できます"
            for match in self._pending
        )

    def _resume(self) -> None:
        root = self._settings.matches_dir
        for folder in sorted(root.iterdir()) if root.is_dir() else []:
            if not _STAGING.fullmatch(folder.name):
                continue
            header = json.loads((folder / ".import/match.json").read_text("utf-8"))
            match = PendingMatch(
                folder,
                datetime.fromisoformat(header["started"]),
                float(header["duration_sec"]),
            )
            self._console.say(f"途中の取り込みがあります: {match.started:%m/%d %H:%M}")
            if (
                self._console.ask("続きから取り込みますか？ [Enter=はい / n=いいえ] ")
                == "n"
            ):
                self._console.say(f"そのまま残します: {folder}")
                continue
            for record in match.notes.glob("camera_*.json"):
                camera = json.loads(record.read_text("utf-8"))
                match.cameras[camera["camera_mark"]] = camera
            for working, final in match.final_videos():
                if final.exists():  # Stopped while the match was being named.
                    final.rename(working)
            for mark in match.cameras:
                self._analyse(match, mark)
            self._pending.append(match)

    # ---- one card ------------------------------------------------------------

    def _take(self, card: Card) -> None:
        say = self._console.say
        say(f"\n{card.label} を読んでいます…")
        try:
            contents = find_recordings(card.files)
            for problem in contents.problems:
                say(f"  使えないファイル: {problem}")
            if not self._pending:
                self._choose(contents.recordings)
            copied = False
            for match in self._pending:
                copied |= self._copy_from(match, contents.recordings)
        except OSError as error:
            if error.errno == errno.ENOSPC:
                raise
            say(f"読み取りに失敗しました（{error}）。カードを差し直してください")
            return
        if copied:
            say("このカードは終わりました。抜いて大丈夫です")
        if self._pending:
            done = min(len(match.cameras) for match in self._pending)
            if done < self._settings.camera_count:
                say(
                    f"{done}/{self._settings.camera_count} 台。次のカードを差してください"
                )

    def _list(self, recordings: Sequence[Recording]) -> None:
        imported = self._imported()
        for index, recording in enumerate(recordings, start=1):
            match_id = imported.get((recording.camera_mark, recording.started))
            note = f" 取り込み済み {match_id}" if match_id else ""
            self._console.say(f"  {index}. {recording.describe()}{note}")

    def _pick(self, recordings: Sequence[Recording], answer: str) -> list[Recording]:
        try:
            indexes = sorted({int(part) for part in answer.split(",")})
            if not indexes or indexes[0] < 1:
                raise IndexError(answer)
            return [recordings[index - 1] for index in indexes]
        except (ValueError, IndexError) as error:
            raise ValueError(
                "一覧の番号を入力してください（例: 1 または 1,2）"
            ) from error

    def _ask_which(
        self,
        recordings: Sequence[Recording],
        question: str,
        default: Sequence[Recording],
    ) -> list[Recording]:
        while True:
            answer = self._console.ask(question).strip()
            if not answer:
                return list(default)
            try:
                return self._pick(recordings, answer)
            except ValueError as error:
                self._console.say(str(error))

    def _choose(self, found: Sequence[Recording]) -> None:
        """Let the person choose the matches once, on the first card."""
        limit = self._settings.min_minutes * 60
        recordings = [r for r in found if r.duration_sec >= limit]
        if short := len(found) - len(recordings):
            self._console.say(
                f"  {self._settings.min_minutes:g}分より短い録画 {short} 本は一覧から除きました"
            )
        if not recordings:
            self._console.say("  試合の録画がありません")
            return
        self._list(recordings)
        imported = self._imported()
        fresh = [r for r in recordings if (r.camera_mark, r.started) not in imported]
        default = fresh[:1]
        hint = (
            f"Enter={recordings.index(default[0]) + 1}番" if default else "Enter=なし"
        )
        for recording in self._ask_which(
            recordings, f"取り込む試合の番号（{hint}、複数は 1,2 のように）: ", default
        ):
            folder = (
                self._settings.matches_dir
                / f".import_{recording.started:%Y%m%d_%H%M%S}"
            )
            if folder.exists():
                raise RuntimeError(f"この試合の途中の取り込みが残っています: {folder}")
            (folder / "raw").mkdir(parents=True)
            (folder / ".import").mkdir()
            header = {
                "started": recording.started.isoformat(),
                "duration_sec": recording.duration_sec,
            }
            match = PendingMatch(folder, recording.started, recording.duration_sec)
            _write_json(match.header, header)
            self._pending.append(match)

    def _copy_from(self, match: PendingMatch, recordings: Sequence[Recording]) -> bool:
        say = self._console.say
        found = same_match(recordings, match.started, match.duration_sec)
        if not found:
            say(f"  {match.started:%m/%d %H:%M} の試合と同じ時刻の録画がありません")
            self._list(recordings)
            found = self._ask_which(
                recordings, "この試合の録画の番号（Enter=このカードにはない）: ", []
            )
        by_camera: dict[str, list[Recording]] = {}
        for recording in found:
            by_camera.setdefault(recording.camera_mark, []).append(recording)
        copied = False
        for mark, candidates in by_camera.items():
            if mark in match.cameras:
                say(f"  カメラ{match.cameras[mark]['number']}は取り込み済みです")
                continue
            if len(match.cameras) == self._settings.camera_count:
                raise ValueError("この試合には、もう全カメラの動画があります")
            if len(candidates) > 1:
                say("  同じ試合の時間に、1台のカメラの録画が複数あります")
                self._list(candidates)
                candidates = self._ask_which(candidates, "使う録画の番号（1つ）: ", [])
            if len(candidates) != 1:
                say("  1つに決まらないため、このカメラは取り込みませんでした")
                continue
            self._copy(match, candidates[0])
            copied = True
        return copied

    def _copy(self, match: PendingMatch, recording: Recording) -> None:
        mark = recording.camera_mark
        number = self._camera_number(mark)
        joined = join_chapters(recording.chapters)
        waiting = self._settings.camera_count - len(match.cameras)
        needed = joined.size * waiting + self._settings.free_reserve_bytes
        free = shutil.disk_usage(match.folder).free
        if free < needed:
            raise RuntimeError(
                f"空きが足りません: {match.folder} の空き {free / 1e9:.0f}GB、"
                f"必要 {needed / 1e9:.0f}GB"
            )
        self._console.say(f"  カメラ{number}: {recording.describe()}")
        partial = match.video(mark).with_suffix(".part")
        partial.unlink(missing_ok=True)  # Left behind by an interrupted copy.
        written = 0
        shown = -1

        def report(count: int) -> None:
            nonlocal written, shown
            written += count
            if (percent := written * 100 // joined.size) != shown:
                shown = percent
                self._console.progress(f"  カメラ{number} をコピー中 {percent}%")

        try:
            md5 = joined.write(partial, report)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        partial.replace(match.video(mark))
        match.cameras[mark] = {
            "camera_mark": mark,
            "number": number,
            "started_at": recording.started.isoformat(),
            "duration_sec": joined.video_sec,
            "size": joined.size,
            "md5": md5,
            "chapters": [chapter.source.name for chapter in recording.chapters],
            "continued": recording.continued,
        }
        _write_json(match.record(mark), match.cameras[mark])
        self._analyse(match, mark)

    # ---- which camera --------------------------------------------------------

    def _camera_number(self, mark: str) -> int:
        """The number on the camera body, asked once per body and remembered."""
        path = self._settings.camera_numbers
        known: dict[str, int] = {}
        if path.exists():
            document = json.loads(path.read_text("utf-8"))
            if document.get("schema_version") != 1:
                raise ValueError(f"{path}: 対応していないカメラ一覧です")
            known = document["cameras"]
        if mark in known:
            return known[mark]
        while True:
            answer = self._console.ask("  初めて見るカメラです。何番のカメラですか？ ")
            if answer.strip().isdecimal() and int(answer) > 0:
                number = int(answer)
                if number not in known.values():
                    break
                self._console.say(f"  {number}番は別のカメラとして登録済みです")
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(path, {"schema_version": 1, "cameras": known | {mark: number}})
        return number

    # ---- finished videos -----------------------------------------------------

    def _analyse(self, match: PendingMatch, mark: str) -> None:
        path = match.video(mark)
        settings = self._settings

        def work() -> Analysis:
            md5, side = _read_back(path, self._stop)
            if md5 != match.cameras[mark]["md5"]:
                return Analysis(md5, None, None, None)
            clock = fit_clock(side.gps_times())
            sound_file = side.sound_file()
            if sound_file is None:
                return Analysis(md5, clock, None, "音声が記録されていません")
            try:
                samples = read_audio_mono(
                    io.BytesIO(sound_file),
                    sample_rate=settings.sample_rate,
                    container_time=True,
                )
                sound = build_sound_track(
                    samples,
                    sample_rate=settings.sample_rate,
                    envelope_rate=settings.envelope_rate,
                )
            except ValueError as error:  # No sound track, or only silence.
                return Analysis(md5, clock, None, str(error))
            return Analysis(md5, clock, sound, None)

        match.analyses[mark] = self._worker.submit(work)

    def _store_complete(self) -> list[MatchLayout]:
        stored = []
        for match in list(self._pending):
            if len(match.cameras) < self._settings.camera_count:
                continue
            self._console.say("\n書き込んだ動画の読み直しと、時刻合わせをしています…")
            broken = []
            for checked, (mark, camera) in enumerate(match.cameras.items()):
                self._console.progress(
                    f"  {checked}/{len(match.cameras)} 台を確認しました"
                )
                if match.analyses[mark].result().md5 != camera["md5"]:
                    broken.append(mark)
            for mark in broken:
                self._console.say(
                    f"カメラ{match.cameras[mark]['number']}の動画が正しく保存されていません。"
                    "もう一度カードを差してください"
                )
                match.record(mark).unlink()
                match.video(mark).unlink()
                del match.cameras[mark], match.analyses[mark]
            if not broken:
                stored.append(self._store(match))
                self._pending.remove(match)
        return stored

    def _store(self, match: PendingMatch) -> MatchLayout:
        ordered = match.ordered_cameras()
        analyses = [match.analyses[str(c["camera_mark"])].result() for c in ordered]
        for camera, analysis in zip(ordered, analyses, strict=True):
            if analysis.sound_problem:
                self._console.say(
                    f"  カメラ{camera['number']}の音は使えません: {analysis.sound_problem}"
                )
        sync = decide_sync(
            [analysis.sound for analysis in analyses],
            [analysis.clock for analysis in analyses],
            [cast(float, camera["duration_sec"]) for camera in ordered],
        )
        cameras = []
        for index, camera in enumerate(ordered):
            entry: dict[str, object] = {
                "camera_id": f"cam{index}",
                "file": f"raw/cam{index}.mp4",
                "offset_sec": sync.offsets_sec[index],
                "clock_drift_ppm": sync.drift_ppm[index] if sync.drift_ppm else None,
            }
            cameras.append(entry | camera)
        capture = {
            "schema_version": 1,
            "created_by": IMPORT_AUTHOR,
            "started_at": match.started.isoformat(),
            "sync": {"method": sync.method, "ok": sync.ok, "note": sync.note},
            "cameras": cameras,
        }
        for working, final in match.final_videos():
            working.rename(final)
        _write_json(match.folder / CAPTURE_FILENAME, capture)
        layout = MatchLayout(self._settings.matches_dir / self._next_match_id())
        match.folder.rename(layout.root)
        shutil.rmtree(layout.root / ".import")
        self._console.say(f"\n{layout.match_id} に保存しました: {layout.root}")
        for entry in cameras:
            self._console.say(
                f"  {entry['camera_id']} = カメラ{entry['number']}"
                f"（時差 {entry['offset_sec']:.3f}秒）"
            )
        state = (
            "合いました"
            if sync.ok
            else "確かめられませんでした。注釈画面で合わせてください"
        )
        self._console.say(f"  カメラどうしの時刻は{state}（{sync.note}）")
        return layout

    def _matches(self) -> list[Path]:
        return [
            path
            for folder in self._settings.numbered_dirs
            if folder.is_dir()
            for path in MatchLayout.match_directories(folder)
        ]

    def _next_match_id(self) -> str:
        used = [int(path.name[6:]) for path in self._matches()]
        return f"match_{max(used, default=0) + 1:03d}"

    def _imported(self) -> Mapping[tuple[str, datetime], str]:
        """Recordings that an earlier import already stored."""
        found = {}
        for match in self._matches():
            capture = match / CAPTURE_FILENAME
            if not capture.exists():
                continue
            document = json.loads(capture.read_text("utf-8"))
            if document["created_by"] != IMPORT_AUTHOR:
                continue
            for camera in document["cameras"]:
                key = (
                    camera["camera_mark"],
                    datetime.fromisoformat(camera["started_at"]),
                )
                found[key] = match.name
        return found


__all__ = [
    "Card",
    "Console",
    "ImportSettings",
    "MatchImporter",
]
