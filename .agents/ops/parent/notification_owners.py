"""Source owners whose pending notices follow a parent through handoff."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

FIELD = "notification_owners"


def assignment(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return tuple(row.get(key) for key in ("session", "generation", "status"))


def sources(row: Mapping[str, Any]) -> dict[str, str]:
    from herdr_labels.coordination import owner_token

    generation = row["generation"]
    current = {str(generation): owner_token(row["session"])}
    saved = row.get(FIELD)
    if (
        not isinstance(saved, dict)
        or saved.get(str(generation)) != current[str(generation)]
    ):
        # Compatibility versions saved the immediately preceding session for
        # display repair. Use it only with a bound handoff of this generation.
        from .state import assignment_matches

        predecessor = row.get("handoff_display_predecessor")
        if (
            generation > 1
            and row.get("assignment_origin") == "handoff"
            and isinstance(predecessor, str)
            and predecessor
            and assignment_matches(row)
        ):
            current[str(generation - 1)] = owner_token(predecessor)
        return current
    return {
        serial: token
        for serial, token in saved.items()
        if isinstance(serial, str)
        and re.fullmatch(r"[1-9][0-9]*", serial)
        and isinstance(token, str)
        and re.fullmatch(r"[0-9a-f]{64}", token)
        and 0 < int(serial) <= generation
    }


def transfer(row: dict[str, Any], identity: str, generation: int) -> None:
    from herdr_labels.coordination import owner_token

    # Saved in the same parent record as the new ownership. The original
    # recipients remain the keys for pinned writers and existing receipts.
    row[FIELD] = {**sources(row), str(generation): owner_token(identity)}


def matches(owners: Mapping[str, str], notice: Mapping[str, Any]) -> bool:
    generation = notice.get("generation")
    return (
        type(generation) is int
        and (token := owners.get(str(generation))) is not None
        and notice.get("owner") == token
    )
