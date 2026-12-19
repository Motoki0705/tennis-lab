"""Refuse an entry launch that neither tl nor an explicit dev launch prepared."""

from __future__ import annotations

import importlib
import json
import sys
from typing import NoReturn

from .context import RuntimeContext, RuntimeContextError, current, require_own_launch

REFUSED = 78  # EX_CONFIG, shared with the launcher's own refusals.


def require() -> RuntimeContext:
    """Validate the launch environment before any operational import."""
    try:
        context = current()
        require_own_launch(context)
        return context
    except RuntimeContextError as exc:
        print(
            json.dumps(
                {
                    "error": "runtime_launch_refused",
                    "code": exc.code,
                    "detail": str(exc),
                }
            ),
            file=sys.stderr,
        )
        raise SystemExit(REFUSED) from exc


def run(module: str) -> NoReturn:
    """Thin entries import their implementation only after the guard."""
    require()
    raise SystemExit(importlib.import_module(module).main())
