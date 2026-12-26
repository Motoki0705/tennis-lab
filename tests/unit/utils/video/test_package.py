import pytest

import src.utils.video as video


def test_every_public_name_can_be_imported() -> None:
    # Some of them are only imported when they are asked for.
    assert [name for name in video.__all__ if getattr(video, name, None) is None] == []
    with pytest.raises(AttributeError, match="no_such_name"):
        _ = video.no_such_name
