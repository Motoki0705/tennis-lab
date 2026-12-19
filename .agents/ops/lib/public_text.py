"""Validate reading material before publication."""

from __future__ import annotations

import ipaddress
import re
import unicodedata
from collections.abc import Iterable, Mapping
from typing import Any
from urllib.parse import unquote, urlsplit

from .publication import PublicationError, require

TOKEN = re.compile(
    r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]+|sk-[A-Za-z0-9_-]{20,})\b"
    r"|\b(?:token|password|secret|api[_-]?key)\s*[:=]",
    re.IGNORECASE,
)
URL = re.compile(r"https?://[^\s<>\"'`\)\]]+", re.IGNORECASE)
ATTACHED_OPTION_PATH = re.compile(
    r"""(?:^|[\s"'`;&|()<>])-[^\s"'`;&|()<>/\\]*?[A-Za-z0-9]"""
    r"(?P<path>[a-zA-Z]:[/\\]|~[/\\]|[/\\])"
)
# Only letters can precede a Japanese word separator. Punctuation, including
# fullwidth punctuation, must still introduce Japanese-named absolute paths.
_JAPANESE_LETTERS = (
    r"\u3005-\u3007\u303b\u3041-\u3096\u3099-\u309a\u309d-\u309f"
    r"\u30a1-\u30fa\u30fc-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    r"\uff10-\uff19\uff21-\uff3a\uff41-\uff5a\uff66-\uff9f"
    r"\U0001b000-\U0001b16f\U00020000-\U0003ffff"
)
ABSOLUTE_PATH = re.compile(
    r"(?<![a-zA-Z0-9_./])(?:"
    r"(?<!https:)(?<!http:)"
    rf"(?!(?<=[{_JAPANESE_LETTERS}])/[{_JAPANESE_LETTERS}])/(?=\S)"
    r"|~[/\\]|[a-zA-Z]:[/\\]|\\\\)",
    re.IGNORECASE,
)
SESSION_TOKEN = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"
    r"|\b(?:session|thread)[_-]?id\s*[:=]"
    r"|board-session-[0-9a-f]{64}",
    re.IGNORECASE,
)


def decoded_text(value: str) -> str:
    """Bound percent decoding consistently before checking for private information."""
    for _ in range(4):
        new = unquote(value)
        if new == value:
            return value
        value = new
    if unquote(value) != value:
        raise ValueError("ambiguous_encoding")
    return value


def decoded(value: str) -> str:
    try:
        return decoded_text(value)
    except ValueError:
        raise PublicationError("ambiguous_encoding") from None


class Guard:
    def __init__(self, private: Iterable[str] = ()) -> None:
        self.private = {v for v in private if v}

    def check(self, value: Any) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                self.check(key)
                self.check(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                self.check(item)
        elif isinstance(value, str):
            text = unicodedata.normalize("NFKC", decoded(value))
            require(not any(p in text for p in self.private), "private_value")
            require(not TOKEN.search(text), "credential")
            require(not SESSION_TOKEN.search(text), "private_identifier")
            # Python tests printability in C. Inspect Unicode categories for
            # non-printable text because some separators are allowed here.
            characters = text.replace("\n", "").replace("\r", "").replace("\t", "")
            require(
                characters.isprintable()
                or not any(unicodedata.category(c).startswith("C") for c in characters),
                "control_character",
            )
            # Inspect raw URLs too: decoding an encoded quote/bracket before
            # finding URLs can otherwise move a private query path outside one.
            urls = dict.fromkeys(
                match[0]
                for representation in (value, text)
                for match in URL.finditer(representation)
            )
            for raw_url in urls:
                try:
                    url = urlsplit(raw_url)
                    host = url.hostname
                    require(
                        bool(host) and not url.username and not url.password,
                        "unsafe_url",
                    )
                    require(
                        host not in {"localhost", "localhost.localdomain"}, "unsafe_url"
                    )
                    require(
                        not str(host).endswith((".local", ".internal", ".localhost")),
                        "unsafe_url",
                    )
                    require(
                        not ABSOLUTE_PATH.search(
                            unicodedata.normalize("NFKC", decoded(url.query))
                        )
                        and not ABSOLUTE_PATH.search(
                            unicodedata.normalize("NFKC", decoded(url.fragment))
                        ),
                        "unsafe_url",
                    )
                    try:
                        address = ipaddress.ip_address(str(host))
                    except ValueError:
                        pass
                    else:
                        require(address.is_global, "unsafe_url")
                except ValueError:
                    raise PublicationError("unsafe_url") from None
            paths = URL.sub("", text)
            require(
                not ABSOLUTE_PATH.search(paths) and paths.strip().strip("\"'`") != "/",
                "absolute_path",
            )
            require(not ATTACHED_OPTION_PATH.search(paths), "absolute_path")
