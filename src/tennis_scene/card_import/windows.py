"""Read files on Windows drives, such as an SD card, without mounting them.

WSL mounts only fixed drives, and mounting a card needs administrator rights
each time one is inserted. One PowerShell process instead answers requests over
its pipes. It opens files for reading only.
"""

from __future__ import annotations

import base64
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from types import TracebackType

_BLOCK_BYTES = 1 << 20
# Every answer is one line, "ok <bytes>" or "error <bytes>", and that many bytes.
_SERVER = r"""
$ErrorActionPreference = 'Stop'
$out = [Console]::OpenStandardOutput()
function Send($state, $text) {
  $body = [Text.Encoding]::UTF8.GetBytes($text)
  $head = [Text.Encoding]::ASCII.GetBytes("$state $($body.Length)`n")
  $out.Write($head, 0, $head.Length); $out.Write($body, 0, $body.Length); $out.Flush()
}
$block = New-Object byte[] 1048576
while ($null -ne ($line = [Console]::In.ReadLine())) {
  $a = $line.Split("`t")
  $started = $false
  try {
    if ($a[0] -eq 'cards') {
      $drives = [IO.DriveInfo]::GetDrives() | Where-Object { $_.IsReady -and [IO.Directory]::Exists("$($_.Name)DCIM") }
      Send 'ok' (@($drives | ForEach-Object { $_.Name }) -join "`n")
    } elseif ($a[0] -eq 'files') {
      $found = @(Get-ChildItem -LiteralPath $a[1] -File -Filter '*.MP4' | ForEach-Object { "$($_.FullName)`t$($_.Length)" })
      Send 'ok' ($found -join "`n")
    } elseif ($a[0] -eq 'folders') {
      Send 'ok' (@(Get-ChildItem -LiteralPath $a[1] -Directory | ForEach-Object { $_.FullName }) -join "`n")
    } elseif ($a[0] -eq 'read') {
      $left = [long]$a[3]
      $in = New-Object IO.FileStream($a[1], [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::Read, 1048576)
      try {
        if ([long]$a[2] + $left -gt $in.Length) { throw 'the file is shorter than expected' }
        [void]$in.Seek([long]$a[2], [IO.SeekOrigin]::Begin)
        $head = [Text.Encoding]::ASCII.GetBytes("ok $left`n")
        $out.Write($head, 0, $head.Length); $started = $true
        while ($left -gt 0) {
          $n = $in.Read($block, 0, [int][Math]::Min($block.Length, $left))
          if ($n -le 0) { throw 'the file ended early' }
          $out.Write($block, 0, $n); $left -= $n
        }
        $out.Flush()
      } finally { $in.Close() }
    } else { throw 'unknown request' }
  } catch {
    if ($started) { exit 1 }
    Send 'error' $_.Exception.Message
  }
}
"""


class WindowsDrives:
    """One helper process; requests are answered one after another."""

    def __init__(self) -> None:
        self._process: subprocess.Popen[bytes] | None = None

    def _request(self, *fields: str) -> tuple[subprocess.Popen[bytes], int]:
        if any("\t" in field or "\n" in field for field in fields):
            raise ValueError(f"unsupported characters in {fields!r}")
        if self._process is None or self._process.poll() is not None:
            encoded = base64.b64encode(_SERVER.encode("utf-16-le")).decode("ascii")
            self._process = subprocess.Popen(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-NonInteractive",
                    "-EncodedCommand",
                    encoded,
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        process = self._process
        assert process.stdin is not None and process.stdout is not None
        process.stdin.write(("\t".join(fields) + "\n").encode())
        process.stdin.flush()
        state, _, length = process.stdout.readline().decode("ascii").partition(" ")
        if state == "error":
            message = process.stdout.read(int(length)).decode("utf-8", "replace")
            raise OSError(
                f"{fields[-1] if len(fields) == 2 else fields[1:2]}: {message}"
            )
        if state != "ok":
            self.close()
            raise OSError("Windowsのドライブを読む処理が止まりました")
        return process, int(length)

    def _lines(self, *fields: str) -> list[str]:
        process, length = self._request(*fields)
        assert process.stdout is not None
        body: bytes = process.stdout.read(length)
        return body.decode("utf-8").splitlines()

    def cards(self) -> list[str]:
        """Roots of the drives that contain a camera's DCIM folder."""
        return self._lines("cards")

    def folders(self, folder: str) -> list[str]:
        return self._lines("folders", folder)

    def videos(self, folder: str) -> list[WindowsMedia]:
        found = []
        for line in self._lines("files", folder):
            path, size = line.split("\t")
            found.append(WindowsMedia(self, path, int(size)))
        return found

    def stream(self, path: str, offset: int, length: int) -> Iterator[bytes]:
        process, left = self._request("read", path, str(offset), str(length))
        assert process.stdout is not None
        try:
            while left:
                block = process.stdout.read(min(_BLOCK_BYTES, left))
                if not block:
                    raise OSError(f"{path}: 読み取りが途中で止まりました")
                left -= len(block)
                yield block
        finally:
            if left:  # The rest of this answer would be taken for the next one.
                self.close()

    def close(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        assert process.stdin is not None and process.stdout is not None
        process.stdin.close()
        process.stdout.close()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    def __enter__(self) -> WindowsDrives:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self.close()


@dataclass(frozen=True)
class WindowsMedia:
    """A video on a Windows drive."""

    drives: WindowsDrives
    path: str
    size: int

    @property
    def name(self) -> str:
        return self.path.rsplit("\\", 1)[-1]

    def read(self, offset: int, length: int) -> bytes:
        return b"".join(self.stream(offset, length))

    def stream(self, offset: int, length: int) -> Iterator[bytes]:
        return self.drives.stream(self.path, offset, length)


__all__ = ["WindowsDrives", "WindowsMedia"]
