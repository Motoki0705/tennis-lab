"""Shared schema for standard and saved-batch temporal placement settings."""

from src.utils.configuration import ConfigField, StrictConfigSchema

_PLACEMENT_FIELD_TYPES = {
    "data_sigma_m": float,
    "root_acceleration_sigma": float,
    "yaw_acceleration_sigma": float,
    "temporal_weight": float,
    "min_joints": int,
    "min_scale_pairs": int,
    "min_scale": float,
    "max_scale": float,
    "max_reprojection_rms_px": float,
    "reprojection_weight_sigma_px": float,
    "max_nfev": int,
}
PLACEMENT_FLOAT_FIELDS = tuple(
    name for name, field_type in _PLACEMENT_FIELD_TYPES.items() if field_type is float
)
PLACEMENT_INT_FIELDS = tuple(
    name for name, field_type in _PLACEMENT_FIELD_TYPES.items() if field_type is int
)

PLACEMENT_SCHEMA = StrictConfigSchema(
    name="tennis_scene.player_reconstruction.placement",
    fields={
        name: ConfigField.of(int) if field_type is int else ConfigField.of(float, int)
        for name, field_type in _PLACEMENT_FIELD_TYPES.items()
    },
)
