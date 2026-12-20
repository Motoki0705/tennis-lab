from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from src.synthetic_data_generation.reconstruction.scene_export import (
    StandardSceneExport,
)
from src.synthetic_data_generation.rendering.nht import client
from tests.support.synthetic_data_generation.rendering.nht.client_fixtures import (
    _command,
    _scene,
    _write_result,
)


def test_client_uses_file_boundary_and_validates_all_result_arrays(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    command = _command(tmp_path)
    recorded: dict[str, object] = {}
    monkeypatch.setattr(
        client, "validate_standard_scene_export", lambda path: _scene(path)
    )

    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        recorded["argv"] = argv
        recorded.update(kwargs)
        assert command.arbitrary_request_path is not None
        assert json.loads(command.arbitrary_request_path.read_text(encoding="utf-8"))[
            "schema"
        ] == ("nht_render_request_v1")
        _write_result(command.output_directory)
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(client.subprocess, "run", fake_run)

    result = client.NHTRenderClient().render(command)

    assert result.scene_id == "B00"
    record = result.record("novel")
    assert record.rgb_path.is_file()
    assert tuple(item.path.name for item in record.array_metadata) == (
        "rgb.npy",
        "alpha.npy",
        "depth.npy",
    )
    assert tuple(item.shape for item in record.array_metadata) == (
        (6, 8, 3),
        (6, 8, 1),
        (6, 8, 1),
    )
    assert all(item.dtype == "float32" for item in record.array_metadata)
    arrays = record.load_arrays()
    assert arrays.rgb.shape == (6, 8, 3)
    assert not arrays.rgb.flags.writeable
    assert np.array_equal(
        arrays.metric_depth(nht_scene_units_per_metre=2.0),
        np.full((6, 8, 1), 0.5, dtype=np.float32),
    )
    assert result.evidence.invocation_index == 1
    assert result.evidence.scene_validation_count == 1
    assert result.evidence.scene_cache_hit is False
    assert result.evidence.complete_payload_scan_count == 1
    assert result.evidence.array_file_load_count == 3
    assert result.evidence.preview_validation_count == 2
    assert result.evidence.loaded_array_bytes == 6 * 8 * 5 * 4
    assert result.evidence.maximum_live_array_bytes == 6 * 8 * 5 * 4
    assert result.evidence.retained_array_bytes == 0
    assert recorded["argv"] == list(command.argv())
    assert recorded["shell"] is False


def test_client_reuses_unchanged_scene_validation_and_scans_each_result_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _command(tmp_path, output_name="render-0")
    second = _command(tmp_path, output_name="render-1")
    validation_count = 0
    array_load_count = 0
    original_load = np.load

    def validate(path: Path) -> StandardSceneExport:
        nonlocal validation_count
        validation_count += 1
        return _scene(path)

    def load(file: Path, *, allow_pickle: bool = False) -> NDArray[np.generic]:
        nonlocal array_load_count
        array_load_count += 1
        loaded = original_load(file, allow_pickle=allow_pickle)
        if not isinstance(loaded, np.ndarray):
            raise TypeError("NHT render arrays must be stored in .npy files.")
        return loaded

    def fake_run(
        argv: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        output = Path(argv[argv.index("--output") + 1])
        _write_result(output)
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(client, "validate_standard_scene_export", validate)
    monkeypatch.setattr(client.np, "load", load)
    monkeypatch.setattr(client.subprocess, "run", fake_run)
    render_client = client.NHTRenderClient()

    scene = render_client.validate_scene(first.scene_path)
    first_result = render_client.render(first)
    second_result = render_client.render(second)

    assert scene.scene_id == "B00"
    assert validation_count == 1
    assert array_load_count == 6
    assert first_result.evidence.scene_cache_hit is True
    assert first_result.evidence.scene_validation_count == 0
    assert second_result.evidence.scene_cache_hit is True
    assert second_result.evidence.scene_validation_count == 0
    assert second_result.evidence.invocation_index == 2
    assert first_result.record("novel").retained_array_byte_count == 0
