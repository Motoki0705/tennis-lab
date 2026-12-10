"""Render the gateway's embedded forms with the shared generation controls."""

import json
from pathlib import Path
from typing import Any

from ..generation import Preset, generation_controls

_DIRECTORY = Path(__file__).parent


def settings_page(template: str, default: Preset, data: dict[str, Any]) -> str:
    config = json.dumps(
        {**data, "generation": generation_controls(default)},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return (
        (_DIRECTORY / template)
        .read_text("utf-8")
        .replace("<!-- config -->", config.replace("<", "\\u003c"))
        .replace(
            "/* generation controls */",
            (_DIRECTORY / "generation_controls.js").read_text("utf-8"),
        )
    )
