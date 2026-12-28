import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from src.tasks.mono_scene_fm.redraw.bench import run_items


def test_a_failed_item_leaves_the_others(tmp_path: Path) -> None:
    def broken() -> dict[str, Any]:
        raise RuntimeError("no GPU here")

    items: dict[str, Callable[[], dict[str, Any]]] = dict(
        first=lambda: dict(seconds=1),
        broken=broken,
        wrong=lambda: dict(problems=["shifted"], share=0.5),
        last=lambda: dict(problems=[]),
    )
    assert run_items(items, tmp_path) == ["broken", "wrong"]
    found = {n: json.loads((tmp_path / f"{n}.json").read_text()) for n in items}
    assert [found[n]["ok"] for n in items] == [True, False, False, True]
    assert "no GPU here" in found["broken"]["error"]
    assert found["wrong"]["result"]["share"] == 0.5
    with pytest.raises(FileExistsError):
        run_items(items, tmp_path)
