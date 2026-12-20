import pytest
import torch

from tests.support.tasks.ball_detection.models.mdd.x3d_csn_fixtures import stage_config


def test_stage_artifact_restores_explicit_topology_and_rejects_legacy_relabel() -> None:
    from src.tasks.ball_detection.model_io.mdd_heatmap import (
        heatmap_model_payload,
        restore_heatmap_model,
    )
    from src.tasks.ball_detection.model_io.mdd_temporal import build_temporal_model

    torch.set_num_threads(2)
    model = build_temporal_model(stage_config(kinds=("convnext", "convnext", "ffn", "ffn", "ffn"))).eval()
    payload = heatmap_model_payload(model)
    restored = restore_heatmap_model(payload).eval()
    rgb = torch.randint(256, (1, 32, 3, 17, 25), dtype=torch.uint8)
    with torch.no_grad():
        torch.testing.assert_close(model(rgb), restored(rgb), rtol=0, atol=0)
    payload["model_kind"] = "mdd_dpt_heatmap"
    with pytest.raises(ValueError, match="field"):
        restore_heatmap_model(payload)
