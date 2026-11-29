"""Validated options for the video-scoped identity linking pass."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

from src.tennis_scene.player_identity_schema import validate_identity_digest
from src.utils.configuration import (
    ConfigField,
    PathResolver,
    PathRole,
    StrictConfigSchema,
)

CLIP_CACHED: Final = "clip_reid_cached"
KPR_PROMPTED: Final = "kpr_2d_prompted"
CLIP_ASSIGNMENT: Final = "clip_hungarian"
WINDOW_CLUSTERING: Final = "window_clustering_greedy"
MAX_WINDOW_NODES: Final = 32
MAX_GALLERY_SAMPLES: Final = 8
WARMUP_CLIPS: Final = 5
AUTO_WARMUP: Final = "auto_warmup_quality"
EXPLICIT_CLIP: Final = "explicit_clip"
EXTERNAL_REGISTRY: Final = "external_registry"
CAUSAL: Final = "causal_high_confidence"
FIXED: Final = "fixed_anchor"
CLOSED: Final = "closed_set"
OPEN_STRICT: Final = "open_set_strict"

_PRESETS = {
    "match_default": (CLIP_CACHED, CLOSED, CAUSAL),
    "match_high_occlusion": (KPR_PROMPTED, CLOSED, FIXED),
    "open_set_safe": (CLIP_CACHED, OPEN_STRICT, FIXED),
}
_SECTION = "player_identity_linking"
_OPTIONAL_TEXT = ConfigField.of(str, type(None))


def _options(section: str, *fields: str) -> ConfigField:
    return ConfigField.mapping(StrictConfigSchema(
        name=f"{_SECTION}.{section}", fields=dict.fromkeys(fields, _OPTIONAL_TEXT),
    ))


LINKING_SCHEMA = StrictConfigSchema(name=_SECTION, fields={
    "enabled": ConfigField.of(bool),
    "preset": ConfigField.of(str),
    "appearance": _options("appearance", "encoder"),
    "matching": _options("matching", "regime", "margin_mode"),
    "gallery": _options("gallery", "update_mode", "init_mode", "clip_id", "external_registry", "external_registry_sha256"),
    "solver": _options("solver", "scope_mode"),
})


def _choice(field: str, value: object, choices: tuple[str, ...]) -> None:
    if value not in choices:
        raise ValueError(f"{_SECTION}.{field} must be one of {choices}, got {value!r}")


@dataclass(frozen=True)
class PlayerIdentityLinkingConfig:
    encoder: str = CLIP_CACHED
    regime: str = CLOSED
    margin_mode: str = "swap_margin"
    update_mode: str = CAUSAL
    init_mode: str = AUTO_WARMUP
    scope_mode: str = CLIP_ASSIGNMENT
    clip_id: str | None = None
    external_registry: Path | None = None
    external_registry_sha256: str | None = None

    def __post_init__(self) -> None:
        from src.tennis_scene.generate_dataset.manifest import split_clip_id

        _choice("appearance.encoder", self.encoder, (CLIP_CACHED, KPR_PROMPTED))
        _choice("matching.regime", self.regime, (CLOSED, OPEN_STRICT))
        _choice("matching.margin_mode", self.margin_mode, ("swap_margin", "row_margin"))
        _choice("gallery.update_mode", self.update_mode, (CAUSAL, FIXED))
        _choice("gallery.init_mode", self.init_mode, (AUTO_WARMUP, EXPLICIT_CLIP, EXTERNAL_REGISTRY))
        _choice("solver.scope_mode", self.scope_mode, (CLIP_ASSIGNMENT, WINDOW_CLUSTERING))
        if self.init_mode == EXPLICIT_CLIP:
            if not self.clip_id:
                raise ValueError("gallery.init_mode=explicit_clip requires gallery.clip_id")
            split_clip_id(self.clip_id)
        elif self.clip_id is not None:
            raise ValueError("gallery.clip_id requires gallery.init_mode=explicit_clip")
        if self.init_mode == EXTERNAL_REGISTRY:
            if self.external_registry is None or not self.external_registry.is_file():
                raise ValueError("gallery.init_mode=external_registry requires an existing gallery.external_registry file")
            validate_identity_digest(self.external_registry_sha256, location="gallery.external_registry_sha256")
        elif self.external_registry is not None or self.external_registry_sha256 is not None:
            raise ValueError("External gallery options require gallery.init_mode=external_registry")
        if self.regime == OPEN_STRICT and self.encoder != CLIP_CACHED:
            raise ValueError("matching.regime=open_set_strict requires CLIP cosine scores")
        if self.scope_mode == WINDOW_CLUSTERING and (self.update_mode, self.encoder, self.regime) != (
            FIXED, CLIP_CACHED, CLOSED,
        ):
            raise ValueError("solver.scope_mode=window_clustering_greedy requires fixed_anchor, clip_reid_cached and closed_set")

    @property
    def min_score(self) -> float:
        if self.regime == OPEN_STRICT:
            return 0.84
        return -0.20 if self.encoder == KPR_PROMPTED else 0.70

    @property
    def min_margin(self) -> float:
        return 0.02 if self.regime == OPEN_STRICT or self.encoder == KPR_PROMPTED else 0.0

    @classmethod
    def preset(cls, name: str, **overrides: Any) -> PlayerIdentityLinkingConfig:
        _choice("preset", name, tuple(_PRESETS))
        encoder, regime, update_mode = _PRESETS[name]
        return replace(cls(encoder=encoder, regime=regime, update_mode=update_mode), **overrides)

    @classmethod
    def from_mapping(cls, values: Mapping[str, object], resolver: PathResolver) -> PlayerIdentityLinkingConfig | None:
        checked = LINKING_SCHEMA.validate(values)
        options = {}
        for section in ("appearance", "matching", "gallery", "solver"):
            fields = checked[section]
            assert isinstance(fields, Mapping)  # validated by LINKING_SCHEMA
            options.update({key: value for key, value in fields.items() if value is not None})
        if "external_registry" in options:
            options["external_registry"] = resolver.resolve(PathRole.ARTIFACT, options["external_registry"])
        config = cls.preset(str(checked["preset"]), **options)
        return config if checked["enabled"] else None
