from __future__ import annotations

from typing import Any


def forbidden(*args: Any, **kwargs: Any) -> None:
    raise AssertionError(
        "saved video preview must not infer, load a model or open a ledger"
    )
