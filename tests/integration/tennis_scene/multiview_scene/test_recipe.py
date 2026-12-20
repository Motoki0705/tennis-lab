import pytest

from src.tennis_scene.multiview_scene.publication import require_known_pointers


def test_publication_resume_accepts_half_switch_and_rejects_concurrent_update() -> None:
    before = {"scene.json": "base scene", "annotation.json": "base annotation"}
    after = {"scene.json": "new scene", "annotation.json": "new annotation"}
    half = {**before, "scene.json": after["scene.json"]}
    require_known_pointers(half, before, after)
    with pytest.raises(ValueError, match="changed independently"):
        require_known_pointers(
            {**half, "annotation.json": "unrelated change"}, before, after
        )
