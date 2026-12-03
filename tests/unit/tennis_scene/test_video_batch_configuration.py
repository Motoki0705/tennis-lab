"""Strict video-entry configuration shares the dataset path and override authority."""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from src.tennis_scene.configuration.pipeline import parse_video_batch_config
from src.tennis_scene.pipeline.runtime.batching import BatchConfig
from src.tennis_scene.scripts.generate_dataset import _compose_pipeline_config
from src.utils.paths import PROJECT_ROOT


@pytest.mark.parametrize("name,expected", [("pipeline", "conv_next_unet"), ("pipeline_x3d_dpt", "x3d_csn_dpt")])
def test_explicit_pipeline_preset_and_subset(tmp_path: Path, name: str, expected: str) -> None:
    with initialize_config_dir(version_base="1.3", config_dir=str(PROJECT_ROOT / "src/tennis_scene/configs")):
        cfg = compose(config_name="run_video_batch", overrides=[f"paths.data_root={tmp_path}",
            "dataset_directory=dataset", "video_id=video_000", f"pipeline_config={name}",
            "clip_ids=[video_000/clip_037]", "batching.enabled=true", "batching.sizes.dino=1",
            "batching.clips_per_pass=3", "batching.triangulation_workers=2", "record_cuda=true", "record_cuda_synchronize=false",
            "record_sample_interval=0.25", 'pipeline_overrides=["event_detection.method=rule"]'])
        parsed = parse_video_batch_config(cfg)
        _, pipeline = _compose_pipeline_config(parsed.generation, config_name=parsed.pipeline_config)
    assert parsed.video_id == "video_000" and parsed.generation.clip_ids == ("video_000/clip_037",)
    assert parsed.generation.dataset_directory == tmp_path / "dataset"
    assert parsed.batching.enabled and parsed.batching.sizes.dino == 1
    assert parsed.batching.max_working_bytes == BatchConfig().max_working_bytes
    assert parsed.batching.clips_per_pass == 3 and parsed.record_cuda
    assert parsed.batching.triangulation_workers == 2
    assert not parsed.record_cuda_synchronize and parsed.record_sample_interval == .25
    assert pipeline.ball_detection is not None and pipeline.ball_detection.model_type == expected


@pytest.mark.parametrize("override,message", [
    ("+typo=true", "typo"), ("video_id=../bad", "video_id"),
    ("pipeline_config=unknown", "pipeline_config"),
    ('pipeline_overrides=["paths.data_root=elsewhere"]', "path authority"),
    ("clip_ids=[video_000/clip_000,video_000/clip_000]", "unique"),
    ("+batching.sizes.typo=2", "typo"), ("batching.sizes.hmr2=0", "sizes.hmr2"),
    ("batching.max_pending_items=1", "cover every configured batch"),
    ("batching.clips_per_pass=-1", "clips_per_pass"),
    ("batching.triangulation_workers=0", "triangulation_workers"),
    ("record_sample_interval=0", "finite and positive"),
])
def test_batch_config_rejects_unknown_fields_and_invalid_authority(override: str, message: str) -> None:
    with initialize_config_dir(version_base="1.3", config_dir=str(PROJECT_ROOT / "src/tennis_scene/configs")):
        cfg = compose(config_name="run_video_batch", overrides=["dataset_directory=dataset", "video_id=video_000", override])
        with pytest.raises((ValueError, TypeError), match=message):
            parse_video_batch_config(cfg)


def _linking(tmp_path: Path, *settings: str):
    options = '["event_detection.method=rule","player_identity_linking.enabled=true",'
    options += ",".join(f'"player_identity_linking.{item}"' for item in settings) + "]"
    with initialize_config_dir(version_base="1.3", config_dir=str(PROJECT_ROOT / "src/tennis_scene/configs")):
        cfg = compose(config_name="run_video_batch", overrides=[
            f"paths.data_root={tmp_path}", "dataset_directory=dataset", "video_id=video_000",
            f"pipeline_overrides={options}",
        ])
        parsed = parse_video_batch_config(cfg)
        _, pipeline = _compose_pipeline_config(parsed.generation)
    return pipeline.player_identity_linking


@pytest.mark.parametrize("preset,encoder,regime,update,thresholds", [
    ("match_default", "clip_reid_cached", "closed_set", "causal_high_confidence", (0.70, 0.0)),
    ("match_high_occlusion", "kpr_2d_prompted", "closed_set", "fixed_anchor", (-0.20, 0.02)),
    ("open_set_safe", "clip_reid_cached", "open_set_strict", "fixed_anchor", (0.84, 0.02)),
])
def test_identity_preset_from_video_overrides(tmp_path: Path, preset: str, encoder: str, regime: str, update: str,
                                              thresholds: tuple[float, float]) -> None:
    config = _linking(tmp_path, f"preset={preset}")
    assert config is not None
    assert (config.encoder, config.regime, config.update_mode, config.min_score, config.min_margin) == (encoder, regime, update, *thresholds)
    assert (config.init_mode, config.scope_mode, config.margin_mode) == ("auto_warmup_quality", "clip_hungarian", "swap_margin")


def test_identity_axes_override_the_selected_preset(tmp_path: Path) -> None:
    config = _linking(tmp_path, "preset=open_set_safe", "matching.regime=closed_set", "matching.margin_mode=row_margin",
                      "gallery.init_mode=explicit_clip", "gallery.clip_id=video_000/clip_004",
                      "solver.scope_mode=window_clustering_greedy")
    assert config is not None
    assert config.min_score == .70 and config.margin_mode == "row_margin"
    assert config.clip_id == "video_000/clip_004" and config.scope_mode == "window_clustering_greedy"


@pytest.mark.parametrize("settings,error", [
    (("preset=unknown",), "preset"),
    (("appearance.encoder=unknown",), "appearance.encoder"),
    (("matching.margin_mode=unknown",), "matching.margin_mode"),
    (("gallery.update_mode=unknown",), "gallery.update_mode"),
    (("gallery.init_mode=external_registry",), "existing gallery.external_registry"),
    (("gallery.init_mode=explicit_clip",), "gallery.clip_id"),
    (("appearance.encoder=kpr_2d_prompted", "matching.regime=open_set_strict"), "requires CLIP cosine"),
    (("solver.scope_mode=window_clustering_greedy",), "requires fixed_anchor"),
])
def test_invalid_identity_axes_are_rejected(tmp_path: Path, settings: tuple[str, ...], error: str) -> None:
    with pytest.raises(ValueError, match=error):
        _linking(tmp_path, *settings)
