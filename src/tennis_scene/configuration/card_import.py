"""Runtime configuration for importing a match from SD cards."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

from omegaconf import DictConfig

from src.tennis_scene.card_import.importer import ImportSettings
from src.tennis_scene.configuration.common import (
    PATHS_SCHEMA,
    _mapping,
    _nullable_sequence,
    _plain,
    _positive,
    _roots,
)
from src.tennis_scene.match_layout import MATCHES_DIRECTORY
from src.utils.configuration import (
    ConfigField,
    SemanticConfigurationError,
    StrictConfigSchema,
)
from src.utils.configuration.local_storage import mirror_counterpart

_AUDIO_SCHEMA = StrictConfigSchema(
    name="tennis_scene.card_import.audio_sync",
    fields={
        "sample_rate": ConfigField.of(int),
        "envelope_rate": ConfigField.of(float),
    },
)
_SCHEMA = StrictConfigSchema(
    name="tennis_scene.card_import",
    fields={
        "paths": ConfigField.mapping(PATHS_SCHEMA),
        "camera_count": ConfigField.of(int),
        "min_minutes": ConfigField.of(float, int),
        "folders": ConfigField.of(list, type(None)),
        "free_reserve_gb": ConfigField.of(float, int),
        "audio_sync": ConfigField.mapping(_AUDIO_SCHEMA),
    },
)


@dataclass(frozen=True, slots=True)
class CardImportRuntimeConfig:
    """Resolved destination and the source of the cards."""

    settings: ImportSettings
    folders: tuple[str, ...] | None


def parse_card_import_config(cfg: DictConfig) -> CardImportRuntimeConfig:
    """Resolve the destination.

    One match takes about 50 GB. On a PC whose data is tiered, new matches go to
    the large E: disk instead of the data root on D:.
    """
    value = _SCHEMA.validate(_plain(cfg))
    roots, _ = _roots(value["paths"])
    camera_count = cast(int, value["camera_count"])
    if camera_count < 2:
        raise SemanticConfigurationError("camera_count must be at least 2.")
    min_minutes = cast(float | int, value["min_minutes"])
    reserve = cast(float | int, value["free_reserve_gb"])
    if min_minutes < 0 or reserve < 0:
        raise SemanticConfigurationError(
            "min_minutes and free_reserve_gb must not be negative."
        )
    audio = _mapping(value["audio_sync"], name="audio_sync")
    sample_rate = cast(int, audio["sample_rate"])
    envelope_rate = cast(float, audio["envelope_rate"])
    _positive(sample_rate, name="audio_sync.sample_rate")
    _positive(envelope_rate, name="audio_sync.envelope_rate")
    folders = _nullable_sequence(value["folders"], name="folders")
    local = roots.data_root / MATCHES_DIRECTORY
    archive = mirror_counterpart(local)
    return CardImportRuntimeConfig(
        settings=ImportSettings(
            matches_dir=archive or local,
            numbered_dirs=(local, archive) if archive else (local,),
            camera_numbers=Path.home() / ".config/tennis-lab/gopro_cameras.json",
            camera_count=camera_count,
            min_minutes=float(min_minutes),
            free_reserve_bytes=round(reserve * 1e9),
            sample_rate=sample_rate,
            envelope_rate=envelope_rate,
        ),
        folders=None if folders is None else tuple(str(folder) for folder in folders),
    )


def validate_card_import_boundary(cfg: DictConfig) -> None:
    """Validate the complete card import boundary."""
    parse_card_import_config(cfg)
