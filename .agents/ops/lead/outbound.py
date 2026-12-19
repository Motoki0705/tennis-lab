"""Additional checks for new lead messages, independent of archived log formats."""

import re
import unicodedata

from worker_logs.journal import require
from worker_logs.safety import decoded

_CREDENTIAL = re.compile(
    r"""(?:password|passwd|token|secret|api[_-]?key|access[_-]?key|private[_-]?key)["']?\s*[:=]"""
    r"|--[\w-]*(?:pass(?:word|wd)?|token|secret|api[-_]?key|access[-_]?key)\s+\S"
    r"|(?:basic|bearer)\s+[a-z0-9+._~/-]+=*"
    r"|(?:authorization|cookie|x-api-key)\s*:\s*\S"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]+|(?<![a-z0-9])sk-[A-Za-z0-9_-]{20,}",
    re.IGNORECASE,
)
_SESSION = re.compile(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", re.I)


def check_outgoing(text: str) -> None:
    """Inspect before any substitutions, including wrapped or encoded values."""
    normalized = unicodedata.normalize("NFKC", decoded(text))
    require(not _CREDENTIAL.search(normalized), "credential")
    require(not _SESSION.search(normalized), "private_identifier")
