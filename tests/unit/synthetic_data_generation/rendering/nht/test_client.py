from __future__ import annotations

import gc
import json
import subprocess
import weakref
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from src.synthetic_data_generation.reconstruction.scene_export import (
    StandardSceneExport,
)
from src.synthetic_data_generation.rendering.nht import client
from src.synthetic_data_generation.rendering.nht.contracts import (
    NHTAppearanceControls,
    NHTAppearancePolicy,
    NHTRenderCamera,
    NHTRenderCommandRequest,
    NHTRenderRequest,
)
from src.synthetic_data_generation.scene_contract import RigidTransform
from tests.support.synthetic_data_generation.rendering.nht.client_fixtures import (
    _command,
    _scene,
    _write_result,
)


def test_image_free_scene_cache_cannot_satisfy_full_validation(tmp_path, monkeypatch) -> None:
    scene_path = tmp_path / "scene.json"
    scene_path.write_text("{}")
    modes = []

    def validate(path, *, without_source_images=False):
        modes.append(without_source_images)
        return _scene(path)

    monkeypatch.setattr(client, "validate_standard_scene_export", validate)
    renderer = client.NHTRenderClient()
    renderer.validate_scene(scene_path, without_source_images=True)
    renderer.validate_scene(scene_path, without_source_images=True)
    renderer.validate_scene(scene_path)
    assert modes == [True, False]


def test_client_releases_dense_payloads_between_render_invocations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _command(tmp_path, output_name="shard-0")
    second = _command(tmp_path, output_name="shard-1")
    references: list[weakref.ReferenceType[NDArray[np.generic]]] = []
    original_load = np.load

    def tracked_load(
        file: Path,
        *,
        allow_pickle: bool = False,
    ) -> NDArray[np.generic]:
        loaded = original_load(file, allow_pickle=allow_pickle)
        if not isinstance(loaded, np.ndarray):
            raise TypeError("NHT render arrays must be stored in .npy files.")
        references.append(weakref.ref(loaded))
        return loaded

    def fake_run(
        argv: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        output = Path(argv[argv.index("--output") + 1])
        _write_result(output)
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(
        client, "validate_standard_scene_export", lambda path: _scene(path)
    )
    monkeypatch.setattr(client.np, "load", tracked_load)
    monkeypatch.setattr(client.subprocess, "run", fake_run)
    render_client = client.NHTRenderClient()

    first_result = render_client.render(first)
    gc.collect()
    assert len(references) == 3
    assert all(reference() is None for reference in references)

    second_result = render_client.render(second)
    gc.collect()
    assert len(references) == 6
    assert all(reference() is None for reference in references)
    assert first_result.evidence.retained_array_bytes == 0
    assert second_result.evidence.retained_array_bytes == 0


def test_client_bounds_live_payload_to_one_record_and_retains_exact_inventory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    camera_ids = tuple(f"camera-{index}" for index in range(5))
    command = _command(tmp_path, camera_ids=camera_ids)
    references: list[weakref.ReferenceType[NDArray[np.generic]]] = []
    maximum_live_loads = 0
    original_load = np.load

    def tracked_load(
        file: Path,
        *,
        allow_pickle: bool = False,
    ) -> NDArray[np.generic]:
        nonlocal maximum_live_loads
        loaded = original_load(file, allow_pickle=allow_pickle)
        if not isinstance(loaded, np.ndarray):
            raise TypeError("NHT render arrays must be stored in .npy files.")
        references.append(weakref.ref(loaded))
        maximum_live_loads = max(
            maximum_live_loads,
            sum(reference() is not None for reference in references),
        )
        return loaded

    monkeypatch.setattr(
        client, "validate_standard_scene_export", lambda path: _scene(path)
    )
    monkeypatch.setattr(client.np, "load", tracked_load)

    def fake_run(
        argv: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        _write_result(command.output_directory, camera_ids=camera_ids)
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(client.subprocess, "run", fake_run)

    result = client.NHTRenderClient().render(command)

    bytes_per_record = 6 * 8 * 5 * np.dtype(np.float32).itemsize
    assert tuple(record.camera_id for record in result.records) == camera_ids
    assert result.evidence.camera_count == len(camera_ids)
    assert result.evidence.loaded_array_bytes == len(camera_ids) * bytes_per_record
    assert result.evidence.maximum_live_array_bytes == bytes_per_record
    assert result.evidence.retained_array_bytes == 0
    assert maximum_live_loads == 3
    assert sum(record.retained_array_byte_count for record in result.records) == 0
    assert all(
        record.validated_array_byte_count == bytes_per_record
        for record in result.records
    )


def test_client_invalidates_cached_scene_when_a_validated_dependency_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _command(tmp_path, output_name="render-0")
    second = _command(tmp_path, output_name="render-1")
    validation_count = 0

    def validate(path: Path) -> StandardSceneExport:
        nonlocal validation_count
        validation_count += 1
        return _scene(path)

    def fake_run(
        argv: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        output = Path(argv[argv.index("--output") + 1])
        _write_result(output)
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(client, "validate_standard_scene_export", validate)
    monkeypatch.setattr(client.subprocess, "run", fake_run)
    render_client = client.NHTRenderClient()
    render_client.render(first)
    runtime_config = first.scene_path.parent / "model/runtime.json"
    runtime_config.write_text('{"changed": true}', encoding="utf-8")

    result = render_client.render(second)

    assert validation_count == 2
    assert result.evidence.scene_cache_hit is False
    assert result.evidence.scene_validation_count == 1


def test_client_fails_closed_when_changed_scene_dependency_no_longer_validates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _command(tmp_path, output_name="render-0")
    second = _command(tmp_path, output_name="render-1")
    validation_count = 0
    invocation_count = 0

    def validate(path: Path) -> StandardSceneExport:
        nonlocal validation_count
        validation_count += 1
        if validation_count > 1:
            raise ValueError("changed scene dependency is invalid")
        return _scene(path)

    def fake_run(
        argv: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        nonlocal invocation_count
        invocation_count += 1
        output = Path(argv[argv.index("--output") + 1])
        _write_result(output)
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(client, "validate_standard_scene_export", validate)
    monkeypatch.setattr(client.subprocess, "run", fake_run)
    render_client = client.NHTRenderClient()
    render_client.render(first)
    (first.scene_path.parent / "model/model.pt").write_bytes(b"changed model")

    with pytest.raises(ValueError, match="changed scene dependency is invalid"):
        render_client.render(second)

    assert validation_count == 2
    assert invocation_count == 1
    assert not second.output_directory.exists()


def test_client_rejects_non_float32_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    command = _command(tmp_path)
    monkeypatch.setattr(
        client, "validate_standard_scene_export", lambda path: _scene(path)
    )

    def fake_run(
        argv: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        _write_result(command.output_directory, dtype=np.float64)
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(client.subprocess, "run", fake_run)

    with pytest.raises(TypeError, match="dtype float32"):
        client.NHTRenderClient().render(command)


_POLICY = NHTAppearancePolicy(
    point_radius=0.01, splat_order="largest_first", splat_stagger=0.25
)
_CONTROLS = NHTAppearanceControls(
    splat_progress=0.5, view_dependence=0.0
)


def _staged_command(tmp_path: Path) -> NHTRenderCommandRequest:
    scene_path = tmp_path / "B00/reconstruction/export/scene.json"
    scene_path.parent.mkdir(parents=True, exist_ok=True)
    scene_path.write_text("{}", encoding="utf-8")
    staged = NHTRenderCamera(
        camera_id="novel",
        width=8,
        height=6,
        intrinsics=(5.0, 0.0, 4.0, 0.0, 5.0, 3.0, 0.0, 0.0, 1.0),
        camera_to_scene=RigidTransform.from_matrix(np.eye(4)),
        appearance=_CONTROLS,
    )
    return NHTRenderCommandRequest(
        scene_path=scene_path,
        output_directory=tmp_path / "reveal/render",
        arbitrary_cameras=NHTRenderRequest((staged,), appearance_policy=_POLICY),
        arbitrary_request_path=tmp_path / "reveal/render-request.json",
    )


def _add_appearance_echo(output: Path, appearance: object) -> None:
    marker = output / "render.json"
    payload = json.loads(marker.read_text(encoding="utf-8"))
    payload["renders"][0]["appearance"] = appearance
    marker.write_text(json.dumps(payload), encoding="utf-8")


def test_client_writes_staged_controls_and_accepts_exact_echo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    command = _staged_command(tmp_path)
    monkeypatch.setattr(
        client, "validate_standard_scene_export", lambda path: _scene(path)
    )

    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert command.arbitrary_request_path is not None
        written = json.loads(command.arbitrary_request_path.read_text("utf-8"))
        assert written["appearance_policy"] == _POLICY.to_dict()
        assert written["cameras"][0]["appearance"] == _CONTROLS.to_dict()
        _write_result(command.output_directory)
        _add_appearance_echo(
            command.output_directory,
            {"policy": _POLICY.to_dict(), "controls": _CONTROLS.to_dict()},
        )
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(client.subprocess, "run", fake_run)

    result = client.NHTRenderClient().render(command)

    assert result.record("novel").width == 8


@pytest.mark.parametrize("echo", ["missing", "different"])
def test_client_rejects_missing_or_different_appearance_echo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    echo: str,
) -> None:
    command = _staged_command(tmp_path)
    monkeypatch.setattr(
        client, "validate_standard_scene_export", lambda path: _scene(path)
    )

    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        _write_result(command.output_directory)
        if echo == "different":
            _add_appearance_echo(
                command.output_directory,
                {
                    "policy": _POLICY.to_dict(),
                    "controls": {**_CONTROLS.to_dict(), "splat_progress": 1.0},
                },
            )
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(client.subprocess, "run", fake_run)

    with pytest.raises(ValueError, match="appearance"):
        client.NHTRenderClient().render(command)
