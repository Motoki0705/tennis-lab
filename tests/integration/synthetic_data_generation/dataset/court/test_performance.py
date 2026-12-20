from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image

from src.synthetic_data_generation.alignment.contracts import MetricSceneAdapter
from src.synthetic_data_generation.dataset.court import assembler
from src.synthetic_data_generation.dataset.court.components.labels import (
    SEMANTIC_CLASS_NAMES,
    CourtProjection,
    MultiCourtProjection,
    SemanticClass,
    SemanticPoint,
)
from src.synthetic_data_generation.dataset.court.contracts import (
    DatasetSplit,
    PlannedCourtSample,
)
from src.synthetic_data_generation.dataset.court.shards import (
    CourtRenderedSample,
    CourtRenderResult,
    CourtShardTiming,
)
from src.synthetic_data_generation.dataset.runtime import (
    PerformanceTimer,
    directory_size_bytes,
)
from src.synthetic_data_generation.rendering.nht import NHTRenderArrays
from src.synthetic_data_generation.scene_contract import RigidTransform, SceneCamera
from tests.support.synthetic_data_generation.dataset.court.performance_fixtures import (
    _budget,
)


def test_staged_evaluation_keeps_jpeg_and_discards_renderer_rasters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rendered = _rendered(tmp_path)
    rgb_before = np.load(rendered.rgb_path, allow_pickle=False)
    np.save(
        rendered.depth_path,
        np.full((3, 4, 1), 4.0, dtype=np.float32),
        allow_pickle=False,
    )
    calls = 0
    actual_conversion = NHTRenderArrays.metric_depth

    def counted_conversion(
        arrays: NHTRenderArrays,
        *,
        nht_scene_units_per_metre: float,
    ) -> NDArray[np.float32]:
        nonlocal calls
        calls += 1
        converted: NDArray[np.float32] = actual_conversion(
            arrays,
            nht_scene_units_per_metre=nht_scene_units_per_metre,
        )
        return converted

    monkeypatch.setattr(NHTRenderArrays, "metric_depth", counted_conversion)
    result = assembler._evaluate_staged_sample(
        rendered,
        projection=_projection(rendered),
        metric_adapter=MetricSceneAdapter.from_nht_scene_from_metric_scene(
            np.diag((2.0, 2.0, 2.0, 1.0)).astype(np.float64)
        ),
    )

    assert result.accepted
    assert calls == 1
    assert result.complete_array_scan_count == 1
    with Image.open(rendered.source_directory / "rgb.jpg") as image:
        restored = np.asarray(image.convert("RGB"))
    assert np.abs(restored.astype(float) - np.round(rgb_before * 255.0)).mean() < 3.0
    assert set(path.name for path in rendered.source_directory.iterdir()) == {"rgb.jpg"}

    assert not any(path.exists() for path in (rendered.rgb_path, rendered.alpha_path, rendered.depth_path))


def test_performance_writer_persists_exact_published_bytes(tmp_path: Path) -> None:
    root = tmp_path / "court"
    (root / "diagnostics").mkdir(parents=True)
    rendered = _rendered(tmp_path / "nht")
    render_result = CourtRenderResult(
        samples=(rendered,),
        pre_render_projections=(_projection(rendered),),
        pre_render_rejected_sample_ids=(),
        resolved_shard_count=1,
        nht_invocations=1,
        request_path_count=1,
        maximum_shard_sample_count=1,
        generated_bytes=10_000,
        nht_complete_array_scans=1,
        scene_validation_count=1,
        preview_validation_count=2,
        loaded_array_bytes=192,
        maximum_nht_live_array_bytes=192,
        retained_nht_array_bytes=0,
        shard_timings=(
            CourtShardTiming(
                shard_id="shard-000",
                camera_count=1,
                wall_seconds=0.0,
            ),
        ),
    )

    evidence = assembler._write_performance_evidence(
        root,
        timer=PerformanceTimer(),
        render_result=render_result,
        proposal_count=1,
        accepted_frame_count=1,
        rejected_frame_count=0,
        accepted_staged_complete_array_scans=1,
        post_render_rejected_staged_complete_array_scans=0,
        budget=_budget(maximum_nht_invocations=1, maximum_batch_frames=1),
        visible_by_class={name: 1 for name in SEMANTIC_CLASS_NAMES},
    )

    assert evidence.metrics.published_bytes == directory_size_bytes(root)
    assert (root / "diagnostics" / "performance.json").is_file()


def _projection(rendered: CourtRenderedSample) -> MultiCourtProjection:
    point = SemanticPoint(
        physical_index=0,
        uv=(1.0, 1.0),
        camera_depth_m=1.0,
        scene_xyz_m=(0.0, 0.0, 0.0),
        in_front=True,
        in_frame=True,
        renderer_visible=None,
    )
    classes = tuple(
        SemanticClass(
            class_id=index,
            class_name=name,
            points=(point, point),
        )
        for index, name in enumerate(SEMANTIC_CLASS_NAMES)
    )
    return MultiCourtProjection(
        camera_id=rendered.sample.sample_id,
        width=rendered.sample.camera.width,
        height=rendered.sample.camera.height,
        courts=(CourtProjection(court_instance_id="court-a", classes=classes),),
    )


def _rendered(root: Path) -> CourtRenderedSample:
    camera = SceneCamera(
        camera_id="court-sample-000000",
        source_frame_index=0,
        width=4,
        height=3,
        intrinsics=(4.0, 0.0, 1.5, 0.0, 4.0, 1.0, 0.0, 0.0, 1.0),
        camera_to_scene=RigidTransform.identity(),
        image_path="generated/court-sample-000000.png",
    )
    sample = PlannedCourtSample(
        sample_index=0,
        sample_id=camera.camera_id,
        trajectory_group_id="group-a",
        trajectory_id="trajectory-a",
        view_id="view-a",
        trajectory_frame_index=0,
        split=DatasetSplit.TRAIN,
        shard_id="shard-000",
        camera_center_scene_m=(0.0, 0.0, 0.0),
        camera=camera,
    )
    camera_root = root / sample.sample_id
    camera_root.mkdir(parents=True)
    np.save(camera_root / "rgb.npy", np.zeros((3, 4, 3), dtype=np.float32))
    np.save(camera_root / "alpha.npy", np.ones((3, 4, 1), dtype=np.float32))
    np.save(camera_root / "depth.npy", np.ones((3, 4, 1), dtype=np.float32))
    Image.new("RGB", (4, 3)).save(camera_root / "rgb.png")
    Image.new("L", (4, 3)).save(camera_root / "alpha.png")
    return CourtRenderedSample(
        sample=sample,
        rgb_path=camera_root / "rgb.npy",
        rgb_preview_path=camera_root / "rgb.png",
        alpha_path=camera_root / "alpha.npy",
        alpha_preview_path=camera_root / "alpha.png",
        depth_path=camera_root / "depth.npy",
    )
