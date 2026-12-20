"""Keep the checksum list confined to one match even without an exported scene."""

import pytest

from src.tennis_scene.match_manifest import _read_checksums


@pytest.mark.parametrize("path", ["../other/scene.json", "/outside", "clip/../file", "clip\\file"])
def test_checksum_entry_cannot_escape_match(path: str) -> None:
    line = f"{'a' * 64}  {path}\n"
    with pytest.raises(ValueError, match="Invalid"):
        _read_checksums(line.encode())


def test_checksum_entries_cannot_replace_an_earlier_digest() -> None:
    name = "clips/clip_012/scene/scene.json"
    line = f"{'a' * 64}  {name}\n"
    assert _read_checksums(line.encode()) == {name: "a" * 64}
    with pytest.raises(ValueError, match="duplicate"):
        _read_checksums((line + line.replace("a" * 64, "b" * 64)).encode())
