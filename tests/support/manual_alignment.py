from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.synthetic_data_generation.alignment.contracts import (
    AlignmentAcceptancePolicy,
    AlignmentEvidence,
)
from src.synthetic_data_generation.alignment.fitting import fit_alignment
from src.synthetic_data_generation.alignment.heatmaps import (
    AlignmentLineHeatmaps,
    AlignmentLineHeatmapView,
)
from src.synthetic_data_generation.alignment.line_inputs import input_rgb_sha256
from src.synthetic_data_generation.alignment.manual.artifacts import (
    write_json,
)
from src.synthetic_data_generation.alignment.manual.models import (
    ApplyRequest,
    CourtPlacement,
    LayoutEdit,
)
from src.synthetic_data_generation.alignment.manual.service import AlignmentEditor
from src.synthetic_data_generation.alignment.validation import (
    write_alignment_outputs,
)
from src.synthetic_data_generation.pipeline.contracts import StageName, StageStatus
from src.synthetic_data_generation.pipeline.run_manifest import (
    MutableRunManifest,
    StageRecord,
)


@pytest.fixture
def editor(
    tmp_path: Path,
    alignment_evidence: AlignmentEvidence,
    alignment_policy: AlignmentAcceptancePolicy,
) -> AlignmentEditor:
    root = tmp_path / "B01"
    owner = root / "alignment"
    owner.mkdir(parents=True)
    evidence = alignment_evidence
    views = tuple(
        AlignmentLineHeatmapView(
            camera_id=camera_id,
            input_rgb=np.zeros((8, 12, 3), dtype=np.uint8),
            probability=np.ones((2, 2), np.float32),
            points_uv=evidence.ground_plane_frame.to_uv(
                evidence.metric_adapter.metric_from_nht_points(line.points_nht_scene)
            ),
            projected_probabilities=np.ones(len(line.points_nht_scene), np.float32),
            proximity_weights=np.ones(len(line.points_nht_scene)),
            included_in_aggregate=camera_id in evidence.partitions.fit_camera_ids,
        )
        for camera_id in evidence.diagnostics.selection.camera_prefix_ids
        for line in evidence.measured_camera_lines
        if camera_id == line.camera_id
    )
    heatmaps = AlignmentLineHeatmaps(
        bounds_uv=evidence.ground_plane_frame.bounds_uv_metres,
        grid_spacing=0.5,
        proximity_scale=1.0,
        proximity_power=2.0,
        input_source="captured_rgb",
        input_provenance=_input_provenance(views),
        views=views,
    )
    write_alignment_outputs(
        owner,
        evidence=evidence,
        result=fit_alignment(evidence, policy=alignment_policy),
        heatmaps=heatmaps,
    )
    export = root / "reconstruction" / "export"
    (export / "images").mkdir(parents=True)
    pose = np.eye(4)
    pose[2, 3] = -50
    write_json(export / "scene.json", {"scene_id": "B01"})
    write_json(
        export / "cameras.json",
        {
            "cameras": [
                {
                    "camera_id": "camera-0",
                    "image": "images/test.png",
                    "width": 64,
                    "height": 64,
                    "intrinsics": {"matrix": [[30, 0, 32], [0, 30, 32], [0, 0, 1]]},
                    "camera_to_scene": pose.tolist(),
                }
            ]
        },
    )
    np.save(export / "points_scene.npy", np.zeros((4, 3)))
    Image.new("RGB", (64, 64)).save(export / "images/test.png")
    manifest = MutableRunManifest(
        scene_id="B01",
        config_schema="canonical_scene_pipeline_v1",
        source_video="video.mp4",
        targets=["court"],
        stages={
            stage: StageRecord(status=StageStatus.COMPLETED, attempt=1)
            for stage in StageName
        },
    )
    manifest.save(root / "run.json")
    for name in (
        "datasets/court",
        "datasets/blcs",
        "datasets/plcs",
        "report",
        "publication",
    ):
        path = root / name
        path.mkdir(parents=True)
        (path / "old.txt").write_text(name)
    return AlignmentEditor(root)


def edit_layout() -> LayoutEdit:
    return LayoutEdit(
        scale=0.55,
        courts=[
            CourtPlacement(
                court_id=f"court-{index}",
                u=100.0 + index * 12,
                v=50.0,
                angle_degrees=32.0,
            )
            for index in range(3)
        ],
        primary_court_id="court-2",
    )


def apply_request(editor: AlignmentEditor) -> ApplyRequest:
    return ApplyRequest(
        revision=editor.revision, layout=edit_layout(), human_confirmed=True
    )


def _input_provenance(
    views: tuple[AlignmentLineHeatmapView, ...],
) -> dict[str, object]:
    return {
        "schema": "alignment_line_input_batch_v1",
        "source": "captured_rgb",
        "provenance": {"schema": "test_captured_rgb_v1"},
        "views": [
            {
                "camera_id": view.camera_id,
                "input_rgb_sha256": input_rgb_sha256(view.input_rgb),
            }
            for view in views
        ],
    }
