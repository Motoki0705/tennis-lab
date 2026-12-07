"""Dataset-owned evaluation labels; no repository fixtures or legacy fallback."""

from pathlib import Path

from src.tasks.player_association.evaluation.labels import ClipLabels
from src.tennis_scene.match_layout import MatchLayout, split_match_clip_id


def label_path(dataset: Path, clip_id: str) -> Path:
    layout = MatchLayout(dataset)
    match_id, name = split_match_clip_id(clip_id)
    if match_id != layout.match_id:
        raise ValueError(f"Label clip ID {clip_id!r} belongs to another match")
    return layout.clip_dir(name) / "annotations/player_association/labels.json"


def discover_labels(dataset: Path) -> tuple[Path, ...]:
    """Reject empty inputs and misplaced clip IDs before evaluating/calibrating."""
    layout = MatchLayout(dataset)
    candidates = (label_path(dataset, layout.clip_id(name)) for name in layout.clip_names())
    paths = tuple(path for path in candidates if path.is_file())
    if not paths:
        raise ValueError(f"No player association labels under {dataset}")
    for path in paths:
        labels = ClipLabels.load(path)
        if label_path(dataset, labels.clip_id) != path:
            raise ValueError(f"Label clip ID {labels.clip_id!r} disagrees with {path}")
    return paths
