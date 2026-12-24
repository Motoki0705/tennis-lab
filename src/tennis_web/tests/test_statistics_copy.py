"""Keep the frontend copy in step with the saved analytics."""

import json
import re

from src.tennis_scene.analytics.metrics import METRIC_DEFINITIONS
from src.utils.paths import PROJECT_ROOT

COPY = PROJECT_ROOT / "src/tennis_web/frontend/src/lib/contract/statistics-ja.json"
JAPANESE = re.compile(r"[ぁ-んァ-ン一-龯]")


def test_every_analytics_metric_has_distinct_japanese_copy() -> None:
    metrics = json.loads(COPY.read_text(encoding="utf-8"))["metrics"]
    assert set(metrics) == METRIC_DEFINITIONS.keys()
    assert len({item["label"] for item in metrics.values()}) == len(metrics)
    assert all(
        JAPANESE.search(item[key])
        for item in metrics.values()
        for key in ("label", "description")
    )
