"""Verified, lazy, presentation-ordered access to original video frames."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import tempfile
from bisect import bisect_left
from collections import OrderedDict
from fractions import Fraction
from pathlib import Path
from threading import Event, Lock
from typing import Any

import av
import cv2


def fingerprint(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("元動画の SHA-256 が記録と異なります。座標は移しません。")


class Movie:
    """One video packet per frame (MP4/H.264). Never estimate PTS from fps."""

    def __init__(self, path: Path, expected: str) -> None:
        self.path = path
        self.signature = fingerprint(path)
        verify(path, expected)
        with av.open(str(path)) as container:
            video = container.streams.video[0]
            self.size = (video.width, video.height)
            self.preview = (
                (1280, round(1280 * video.height / video.width))
                if video.width > 1280
                else self.size
            )
            if not video.time_base:
                raise ValueError("元動画の時刻情報がありません")
            self.time_base = Fraction(video.time_base)
            self.pts = sorted(
                p.pts for p in container.demux(video) if p.pts is not None
            )
            if (
                len(self.pts) < 2
                or len(self.pts) != len(set(self.pts))
                or (video.frames and len(self.pts) != video.frames)
            ):
                raise ValueError("元動画のフレームと時刻が一対一になっていません")
        self._lock = Lock()
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._reader: Any = None
        self._frames: Any = None
        self._last = -1
        self.check()

    def check(self) -> None:
        if fingerprint(self.path) != self.signature:
            raise ValueError("照合後に元動画が変わりました。もう一度開いてください。")

    def _seek(self, pts: int) -> None:
        if self._reader is None:
            self._reader = av.open(str(self.path))
        video = self._reader.streams.video[0]
        if not video.codec_context.is_open:
            video.thread_count = 4
            video.thread_type = "AUTO"
        self._reader.seek(pts, stream=video, backward=True)
        self._frames = self._reader.decode(video=0)

    def encode(self, image: av.VideoFrame) -> bytes:
        bgr = image.reformat(
            width=self.preview[0], height=self.preview[1], format="bgr24"
        ).to_ndarray()
        ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 91])
        if not ok:
            raise ValueError("フレームを JPEG に変換できません")
        jpeg: bytes = encoded.tobytes()
        return jpeg

    def jpeg(self, frame: int, cancelled: Event | None = None) -> bytes:
        if not 0 <= frame < len(self.pts):
            raise ValueError("元動画の範囲外です")
        with self._lock:
            if cancelled and cancelled.is_set():
                raise InterruptedError("シークを取り消しました")
            self.check()
            if frame in self._cache:
                return self._cache[frame]
            pts = self.pts[frame]
            if not self._frames or not self._last < frame <= self._last + 16:
                self._seek(pts)
            self._last = -1
            for image in self._frames:
                if cancelled and cancelled.is_set():
                    self._frames = None
                    raise InterruptedError("シークを取り消しました")
                if image.pts is None or image.pts > pts:
                    break
                # Slightly out-of-order HTTP requests must not repeatedly seek a GOP.
                # Cache a few trailing decoded frames, also used for backward stepping.
                if image.pts < self.pts[max(frame - 4, 0)]:
                    continue
                i = bisect_left(self.pts, image.pts)
                if i >= len(self.pts) or self.pts[i] != image.pts:
                    raise ValueError("元動画のフレーム時刻を照合できません")
                if i not in self._cache:
                    self._cache[i] = self.encode(image)
                    if len(self._cache) > 64:
                        self._cache.popitem(last=False)
                if i == frame:
                    self._last = frame
                    return self._cache[frame]
            self._frames = None
            raise ValueError(f"元動画に指定時刻の画像がありません (f{frame})")


def download(
    video_id: str, folder: Path, expected: str, size: tuple[int, int], fps: float
) -> None:
    """One explicit, video-only request. Never publish a mismatching download."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("YouTube の動画IDではありません")
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / f"{video_id}.mp4"
    if dest.exists():
        verify(dest, expected)
        return
    with tempfile.TemporaryDirectory(dir=folder) as directory:
        path = Path(directory) / "original.mp4"
        fmt = f"bv[acodec=none][ext=mp4][vcodec^=avc1][height={size[1]}]"
        if fps > 40:
            fmt += "[fps>40]"
        elif fps > 0:
            fmt += "[fps<=40]"
        command = [
            sys.executable,
            "-m",
            "yt_dlp",
            "--ignore-config",
            "--no-update",
            "--no-playlist",
            "--no-progress",
            "--no-cache-dir",
            "--socket-timeout",
            "12",
            "--retries",
            "1",
            "--extractor-retries",
            "1",
            "--max-filesize",
            "2G",
            "-f",
            fmt,
            "-o",
            str(path),
            "--",
            f"https://www.youtube.com/watch?v={video_id}",
        ]
        try:
            result = subprocess.run(
                command, timeout=600, capture_output=True, check=False
            )
        except subprocess.TimeoutExpired as error:
            raise ValueError("元動画の取得が時間切れになりました。") from error
        if result.returncode or not path.is_file():
            raise ValueError(
                "取得できませんでした。配信の可否と形式を確認し、手元の元動画を指定するか保留してください。"
            )
        verify(path, expected)
        os.link(path, dest)
