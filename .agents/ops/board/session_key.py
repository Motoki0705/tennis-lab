"""Private persisted key for a root board session."""

from lib.json_values import digest

PREFIX = "board-session-"


def session_key(identity: str) -> str:
    return f"{PREFIX}{digest(identity)}"
