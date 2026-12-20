from __future__ import annotations

from typing import Any

from src.tasks.ball_detection.visualization.review.players import PlayerCatalog
from tests.support.tasks.ball_detection.player_catalog import assets as assets


def preview(
    a: dict[str, Any], clip: str = "approved", mode: str = "reviewed"
) -> dict[str, Any]:
    catalog: PlayerCatalog = a["catalog"]
    result: dict[str, Any] = catalog.preview(
        a["identity"], a["public"], "chat_annotation/video__" + clip, 0, 6, mode
    )
    return result
