from __future__ import annotations

from pathlib import Path
from typing import Literal

import pytest

from tests.support.tasks.court_detection.data.inputs.synthetic_court_fixtures import (
    _input,
    _write_v3_dataset,
)


@pytest.mark.parametrize(
    ("artifact_schema", "selected_schema"),
    [("v2", "v3")],
)
def test_v3_v3_artifacts_are_never_cross_accepted(
    tmp_path: Path,
    artifact_schema: Literal["v2", "v3"],
    selected_schema: Literal["v2", "v3"],
) -> None:
    _write_v3_dataset(tmp_path, schema=artifact_schema)

    with pytest.raises(ValueError, match="selected schema"):
        _input(tmp_path, schema=selected_schema)
