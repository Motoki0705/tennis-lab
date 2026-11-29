"""Parse fixed-size configuration sequences."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import cast


def parse_hw(value: object, *, name: str) -> tuple[int, int]:
    """Parse a length-2 ``(height, width)`` int pair from a Hydra config value."""
    sequence = _require_non_string_sequence(value, name=name)
    if len(sequence) != 2 or any(type(item) is not int for item in sequence):
        raise TypeError(f"{name} must contain exactly two int values.")
    return cast("int", sequence[0]), cast("int", sequence[1])


def parse_rgb(value: object, *, name: str) -> tuple[int, int, int]:
    """Parse a length-3 RGB int triple from a Hydra config value."""
    sequence = _require_non_string_sequence(value, name=name)
    if len(sequence) != 3 or any(type(item) is not int for item in sequence):
        raise TypeError(f"{name} must contain exactly three int values.")
    rgb = cast("tuple[int, int, int]", tuple(sequence))
    if any(channel < 0 or channel > 255 for channel in rgb):
        raise ValueError(f"{name} channels must be within [0, 255].")
    return rgb


def parse_float_triplet(value: object, *, name: str) -> tuple[float, float, float]:
    """Parse a length-3 float triple from a Hydra config value."""
    sequence = _require_non_string_sequence(value, name=name)
    if len(sequence) != 3 or any(type(item) not in (float, int) for item in sequence):
        raise TypeError(f"{name} must contain exactly three numeric values.")
    return (
        float(cast("float | int", sequence[0])),
        float(cast("float | int", sequence[1])),
        float(cast("float | int", sequence[2])),
    )


def _require_non_string_sequence(value: object, *, name: str) -> Sequence[object]:
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(
        value, Sequence
    ):
        raise TypeError(f"{name} must be a non-string sequence.")
    return cast("Sequence[object]", value)
