"""Projection from in-image pixel coordinates onto a finite centre grid."""


def pixel_center(value: float, size: int) -> float:
    """Keep subpixels, projecting only the strip after the last pixel centre."""
    if not 0 <= value < size:
        raise ValueError(f"Ball coordinate {value} outside image extent [0, {size})")
    return min(value, size - 1)


def heatmap_center(x: float, y: float, width: int, height: int) -> tuple[float, float]:
    """Normalize model-image pixels on the grid used by the Gaussian target."""
    return (
        pixel_center(x, width) / max(width - 1, 1),
        pixel_center(y, height) / max(height - 1, 1),
    )
