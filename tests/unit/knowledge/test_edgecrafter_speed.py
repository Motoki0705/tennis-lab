"""Check the EdgeCrafter speed adapter's inputs and receipt on CPU."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from tests.support.knowledge.edgecrafter import script as script


def test_speed_refuses_a_changed_harness(
    script: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    check = script["_require_harness_revision"]

    def dirty_diff(command: list[str], *, check: bool) -> SimpleNamespace:
        assert command[:5] == ["git", "diff", "--quiet", "--no-ext-diff", "a" * 40]
        assert command[-2:] == [
            "src/utils/inference_benchmark.py",
            "src/utils/inference_benchmark_inputs.py",
        ]
        return SimpleNamespace(returncode=1)

    monkeypatch.setitem(
        check.__globals__, "subprocess", SimpleNamespace(run=dirty_diff)
    )

    with pytest.raises(ValueError, match="The benchmark harness differs"):
        check("a" * 40)
