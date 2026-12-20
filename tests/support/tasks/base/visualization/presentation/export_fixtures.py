from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


def _frame(index: int) -> NDArray[np.uint8]:
    return np.full((24, 32, 3), index * 60, dtype=np.uint8)


def _arguments(output_dir: Path) -> dict[str, Any]:
    return dict(
        frame_count=3,
        fps=3.0,
        output_dir=output_dir,
        name="smoke",
        gif_width=16,
        gif_fps=3.0,
        stills={"first": 0, "last": 2},
        manifest={"provenance": {"kind": "schematic"}, "config": {"fps": 3}},
    )
