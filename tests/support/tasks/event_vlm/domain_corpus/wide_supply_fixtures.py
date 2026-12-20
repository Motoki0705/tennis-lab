from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

from src.tasks.event_vlm.domain_corpus.collector import Response


@dataclass
class Host:
    mode: str
    now: float = 10

    def wait(self, interval: float) -> None:
        self.now += interval

    def robots(self, url: str, limit: int) -> Response:
        rule = "Disallow: /dump" if self.mode == "robots-denied" else "Allow: /"
        body = f"User-agent: CorpusCollector/1.0\n{rule}\n".encode()
        return Response(200, {"content-type": "text/plain"}, body)


class Stream(BytesIO):
    def __init__(self, status: int, headers: dict[str, str]) -> None:
        super().__init__(b"123")
        self.status = status
        self.headers = headers
        self.reads = 0

    def read(self, size: int | None = -1) -> bytes:
        self.reads += 1
        return super().read(size)

    def getcode(self) -> int:
        return self.status
