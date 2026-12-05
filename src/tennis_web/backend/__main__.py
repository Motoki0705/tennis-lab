"""Regenerate the committed OpenAPI document from the Web API models."""

import json
from pathlib import Path

from src.tennis_web.backend.app import app

if __name__ == "__main__":
    Path(__file__).with_name("openapi.json").write_text(
        json.dumps(app.openapi(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
