from pathlib import Path

import pytest

from src.tasks.base.annotation.media import check_clip, decode_clip
from tests.support.tasks.annotation_predictions import example


def test_wrong_dimensions_and_payload_corruption_fail_before_use(
    tmp_path: Path,
) -> None:
    fixture = example(tmp_path, jpeg=True)
    path = fixture.layout.artifact_path(fixture.manifest.media)
    wrong_size = fixture.manifest.model_copy(update={"width": 128})
    with pytest.raises(ValueError, match="dimensions"):
        check_clip(path, wrong_size)
    with path.open("r+b") as handle:
        handle.seek(10)
        old = handle.read(1)
        handle.seek(10)
        handle.write(bytes([old[0] ^ 1]))
    with pytest.raises(ValueError, match="hash"):
        check_clip(path, fixture.manifest)
    with pytest.raises(ValueError, match="frame bytes"):
        list(decode_clip(path, fixture.manifest, 0, 1))
