from __future__ import annotations


def _config(
    *,
    max_num_cameras: int,
    max_seq_len: int,
    ffn_type: str = "swiglu",
) -> dict[str, object]:
    return {
        "court_keypoints": {"selector": "physical_v1"},
        "model": {
            "name": "blcs_multiview_axial",
            "io": {"input_profile": "multiview"},
            "hidden_dim": 16,
            "num_layers": 1,
            "num_heads": 4,
            "attention_type": "mha",
            "num_kv_heads": None,
            "ffn_dim": 64,
            "ffn_type": ffn_type,
            "camera_layers_per_stage": [1],
            "time_layers_per_stage": [1],
            "time_global_stage_mask": [False],
            "max_num_cameras": max_num_cameras,
            "max_seq_len": max_seq_len,
            "dropout": 0.0,
            "rope_dim": 4,
            "rope_theta_time": 10000.0,
            "rope_theta_camera": 10000.0,
            "physics_head": False,
            "predict_velocity": False,
            "invisible_init_std": 0.02,
            "num_court_tokens": 20,
            "time_window_radius": 2,
        },
    }
