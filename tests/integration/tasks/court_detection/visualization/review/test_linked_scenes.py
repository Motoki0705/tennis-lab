"""The review screen reads scenes that ``data/`` only links to, as on the PC that stores them on E:."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from src.utils.configuration import local_storage
from tests.support.tasks.court_detection.visualization.review.dataset_review_fixtures import (
    _service,
)
from tests.unit.tasks.court_detection.visualization.conftest import (
    review_project as review_project,
)

SCENES = "data/synthetic_data_generation"


@pytest.fixture
def move_scenes(review_project: Path, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Callable[[list[str]], Path]:
    """Move the scenes to another disk and leave a link, with the given links declared."""
    def move(declared: list[str]) -> Path:
        mount = tmp_path_factory.mktemp("E")
        target = mount / review_project.relative_to("/") / SCENES
        target.parent.mkdir(parents=True)
        (review_project / SCENES).rename(target)
        (review_project / SCENES).symlink_to(target, target_is_directory=True)
        policy = review_project / "storage_tier.toml"
        policy.write_text(f"mirror_mount = {json.dumps(str(mount))}\nunmanaged_data_links = {json.dumps(declared)}\n")
        is_mount = os.path.ismount
        monkeypatch.setattr(os.path, "ismount", lambda path: Path(path) == mount or is_mount(path))
        monkeypatch.setattr(local_storage, "POLICY_CONFIG", policy)
        monkeypatch.setattr(local_storage, "_standard_repository", lambda _checkout: review_project)
        return review_project

    return move


def test_scenes_behind_a_declared_link_look_the_same(review_project: Path, move_scenes: Callable[[list[str]], Path]) -> None:
    def shown(project: Path) -> dict[str, object]:
        service = _service(project)
        result: dict[str, object] = {}
        for split in ("train", "val", "test"):
            dataset = f"synthetic_court/B00/{split}"
            assert service.datasets.count(dataset) == service.datasets.entry(dataset).count == 1
            scene = service.scenes(dataset, limit=1)["items"][0]["id"]
            preview = service.preview(scene)
            result[split] = preview["warnings"], preview["items"][0]["gt"], service.image(scene, 0)
        return result

    stored_directly = shown(review_project)

    assert shown(move_scenes([SCENES])) == stored_directly


def test_scenes_behind_an_undeclared_link_are_refused(move_scenes: Callable[[list[str]], Path]) -> None:
    service = _service(move_scenes([]))

    with pytest.raises(ValueError, match="PathContractError: .* escapes its declared"):
        service.datasets.count("synthetic_court/B00/val")
