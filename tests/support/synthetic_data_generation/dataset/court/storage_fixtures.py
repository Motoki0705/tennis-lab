from pathlib import Path

import numpy as np

from src.utils.io import save_json_atomic


def source_owner(tmp_path: Path) -> Path:
    root = tmp_path / "source" / "B00" / "datasets" / "court"
    root.mkdir(parents=True)
    sample = {}
    for field in ("rgb", "alpha", "depth"):
        path = root / f"{field}.npy"
        np.save(path, np.ones((3, 4, 3 if field == "rgb" else 1), dtype=np.float32))
        sample[field] = path.name
    save_json_atomic({"samples": [sample]}, root / "dataset.json")
    save_json_atomic(
        {"metrics": {"published_bytes": 1}}, root / "diagnostics/performance.json"
    )
    return root
