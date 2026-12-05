"""Shared receipts for event comments and the period's closing notice."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, Self

from lib.state_files import read_state_text
from worker_logs.journal import atomic, decode

from .policy import nonempty, number, object_value


@dataclass(frozen=True)
class PendingComment:
    nonce: str
    marker_digest: str


@dataclass
class CommentReceipt:
    path: Path
    ids: set[int] = field(default_factory=set)
    pending: PendingComment | None = None
    notice: Literal["unposted", "pending", "posted"] = "unposted"

    @classmethod
    def read(cls, path: Path) -> Self:
        try:
            value = decode(read_state_text(path))
        except FileNotFoundError:
            return cls(path)
        ids = value.get("comment_ids")
        notice = value.get("closing_notice", "unposted")
        if not isinstance(ids, list) or notice not in ("unposted", "pending", "posted"):
            raise ValueError("invalid feedback comment receipt")
        pending = None
        if value.get("pending_event") is not None:
            event = object_value(value["pending_event"])
            pending = PendingComment(
                nonempty(event.get("nonce"), "feedback comment nonce"),
                nonempty(event.get("marker_digest"), "feedback comment marker digest"),
            )
        return cls(path, {number(cid) for cid in ids}, pending, notice)

    def save(self) -> None:
        atomic(
            self.path,
            {
                "comment_ids": sorted(self.ids),
                "pending_event": asdict(self.pending)
                if self.pending is not None
                else None,
                "closing_notice": self.notice,
            },
        )

    def confirm(self, cid: int) -> None:
        self.ids.add(cid)
        self.pending = None
        self.save()
