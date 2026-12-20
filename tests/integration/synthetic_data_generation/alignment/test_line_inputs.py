from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np

from src.synthetic_data_generation.alignment.line_inputs import (
    CourtLineInputSource,
    NHTRenderedAlignmentLineInputSource,
)
from tests.support.synthetic_data_generation.alignment_cases.line_inputs_fixtures import (
    _executable,
    _RenderClient,
    _scene,
)


def test_nht_rendered_inputs_use_observed_cameras_and_public_rgb(
    tmp_path: Path,
) -> None:
    scene = _scene(tmp_path)
    client = _RenderClient()
    source = NHTRenderedAlignmentLineInputSource(
        client=cast(Any, client),
        executable=_executable(tmp_path),
        environment={"CUDA_VISIBLE_DEVICES": "0"},
        timeout_seconds=19.0,
    )

    batch = source.load(scene, scene.cameras)

    assert batch.source is CourtLineInputSource.NHT_RENDERED_RGB
    assert batch.camera_ids == ("camera-0", "camera-1")
    assert all(np.all(view.image_rgb == 173) for view in batch.views)
    assert all(not view.image_rgb.flags.writeable for view in batch.views)
    assert client.request is not None
    assert client.request.observed_camera_ids == batch.camera_ids
    assert client.request.arbitrary_cameras is None
    assert client.environment == {"CUDA_VISIBLE_DEVICES": "0"}
    assert client.timeout_seconds == 19.0
    identity = batch.cache_identity()
    assert identity["source"] == "nht_rendered_rgb"
    provenance = cast(dict[str, Any], identity["provenance"])
    assert provenance["camera_ids"] == ["camera-0", "camera-1"]
    assert cast(dict[str, Any], provenance["checkpoint"])["sha256"]
    assert cast(dict[str, Any], provenance["renderer"])["request_source"] == (
        "observed"
    )
