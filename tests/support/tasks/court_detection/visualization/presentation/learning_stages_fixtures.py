from __future__ import annotations

from collections.abc import Mapping

import pytest

from src.tasks.court_detection.visualization.presentation.learning_stages import (
    CourtRunLog,
    load_court_run,
)
from tests.support.tasks.court_learning import BUNDLE
from tests.support.tasks.court_learning import config as config


@pytest.fixture(scope="module")
def run() -> CourtRunLog:
    return load_court_run(BUNDLE)


def _seconds() -> Mapping[str, float]:
    return {"intro": 4, "warmup": 8, "train": 26, "select": 4, "handoff": 3}
