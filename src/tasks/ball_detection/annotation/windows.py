"""Real-frame backfill and centre ownership, also checked during model-free review."""

from __future__ import annotations


def window_owners(count: int, length: int, stride: int) -> tuple[int, ...]:
    if count < length:
        raise ValueError(
            f"inference requires {length} real frames and padding is forbidden"
        )
    if not 1 <= stride <= length:
        raise ValueError("stride must cover every frame without gaps")
    last = count - length
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    # Switch after the midpoint between adjacent centres, breaking ties left.
    owners: list[int] = []
    for left, right in zip(starts, starts[1:], strict=False):
        stop = (left + right + length - 1) // 2 + 1
        owners.extend([left] * (stop - len(owners)))
    owners.extend([last] * (count - len(owners)))
    return tuple(owners)
