from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.tennis_scene.analytics.point_outcome.sequence import memory


@pytest.mark.parametrize(("native_result", "released"), [(0, False), (1, True)])
def test_release_unused_heap_calls_malloc_trim_with_no_padding(
    monkeypatch: pytest.MonkeyPatch, native_result: int, released: bool
) -> None:
    malloc_trim = Mock(return_value=native_result)
    monkeypatch.setattr(
        memory.ctypes, "CDLL", lambda _: SimpleNamespace(malloc_trim=malloc_trim)
    )
    assert memory.release_unused_heap() is released
    malloc_trim.assert_called_once_with(0)


def test_release_unused_heap_requires_malloc_trim(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(memory.ctypes, "CDLL", lambda _: SimpleNamespace())

    with pytest.raises(RuntimeError, match="requires glibc malloc_trim"):
        memory.release_unused_heap()
