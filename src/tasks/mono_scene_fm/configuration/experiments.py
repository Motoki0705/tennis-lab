"""Expand the shared, versioned experiment matrix into strict checkpoint configs."""

import re
from pathlib import Path

from src.tennis_scene.analytics.ingest.input_files import json_object

from .flow import FeatureSpec, FlowConfig

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def experiments(path: Path = CONFIGS / "experiments.json") -> dict[str, FlowConfig]:
    doc = json_object(path.read_bytes(), "experiments")
    if doc.keys() != {"common", "sources", "recipes", "runs"}:
        raise ValueError("Unknown experiment sections")
    sources = {key: FeatureSpec(**v) for key, v in doc["sources"].items()}
    result = {}
    for name, (recipe, keys, seed) in doc["runs"].items():
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) or not keys:
            raise ValueError("Invalid experiment name or empty features")
        result[name] = FlowConfig(
            **doc["common"],
            **doc["recipes"][recipe],
            features=tuple(sources[key] for key in keys),
            seed=seed,
        )
    return result
