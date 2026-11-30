"""Request a runtime update right after a merge, without waiting for it."""

from __future__ import annotations

import subprocess
from typing import Any

from .context import RuntimeContextError, current

UNIT = "tennis-lab-runtime-update.service"


def kick() -> dict[str, Any]:
    """Queue the update unit; the caller records the result, never fails on it.

    The 60 second timer still adopts the merge when this request fails.
    A development launch is unrelated to the host's generations.
    """
    try:
        if current().generation is None:
            return {"status": "skipped", "reason": "dev_launch"}
        result = subprocess.run(
            ["systemctl", "--user", "start", "--no-block", UNIT],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError, RuntimeContextError) as exc:
        return {"status": "failed", "detail": str(exc)[:300]}
    if result.returncode:
        detail = f"exit {result.returncode}: {result.stderr.strip()[:300]}"
        return {"status": "failed", "detail": detail}
    return {"status": "requested", "unit": UNIT}
