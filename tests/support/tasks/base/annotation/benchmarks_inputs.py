from __future__ import annotations

from pathlib import Path

import pytest

from src.tasks.base.annotation.artifacts import (
    read_document,
)
from src.tasks.base.annotation.benchmarks.contracts import (
    ComparisonReport,
)
from src.tasks.base.annotation.benchmarks.report import (
    build_report,
)
from tests.support.annotation_benchmarks import Fixture


@pytest.fixture
def fixture(tmp_path: Path) -> Fixture:
    return Fixture(tmp_path / "annotation")


def report(fixture: Fixture) -> ComparisonReport:
    result: ComparisonReport = read_document(
        fixture.layout,
        build_report(fixture.layout, fixture.comparison),
        ComparisonReport,
    )
    return result
