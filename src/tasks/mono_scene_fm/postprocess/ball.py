"""Fixed post2 ball correction using the raw path, one detector and fitted wrists."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from src.utils.geometry.triangulation import PinholeCamera


def shots(ball: np.ndarray) -> list[int]:
    """Strong turns on the raw 30 Hz trajectory, excluding likely bounces."""
    smooth = gaussian_filter1d(ball, 1, axis=0)
    bend = np.linalg.norm(smooth[6:] + smooth[:-6] - 2 * smooth[3:-3], axis=-1) * 10
    peaks = find_peaks(bend, height=7, distance=6, prominence=2)[0] + 3
    low = find_peaks(-smooth[:, 2], height=-1.05, prominence=0.22, distance=6)[0]
    selected: list[int] = []
    for i in peaks[np.argsort(-bend[peaks - 3])]:
        if all(abs(i - j) >= 4 for j in (*low, *selected)):
            selected.append(int(i))
    return sorted(selected)


def _correct_rays(
    camera: PinholeCamera, ball: np.ndarray, detector: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    matrix = camera.matrix
    projected = ball @ matrix[:, :3].T + matrix[:, 3]
    if np.any(projected[:, 2] <= 0):
        raise ValueError("Ball behind camera")
    uv = projected[:, :2] / projected[:, 2:]
    error = detector[:, :2] - uv
    use = ((detector[:, 3] > 0) & (np.linalg.norm(error, axis=1) <= 32)).astype(float)
    # One isolated detection has support 1 at its centre. Keep the prediction
    # as a pseudo-observation with weight 0.3, including at the clip edges.
    peak = gaussian_filter1d(np.eye(41)[20], 5).max()
    support = gaussian_filter1d(use, 5, mode="constant") / peak
    shift = gaussian_filter1d(error * use[:, None], 5, axis=0, mode="constant") / peak
    uv += shift / (support + 0.3)[:, None]
    rays = (
        np.column_stack((uv, np.ones(len(ball))))
        @ np.linalg.inv(camera.intrinsic).T
        @ camera.rotation
    )
    return rays / np.linalg.norm(rays, axis=1, keepdims=True), support


def correct_ball(
    camera: PinholeCamera,
    prediction: np.ndarray,
    detector: np.ndarray,
    wrists: np.ndarray,
    *,
    anchor: bool = True,
) -> np.ndarray:
    """Wrists have shape (frames, 4 players, 2 hands, 3) in court metres."""
    ball: np.ndarray = prediction.astype(float)
    rays, support = _correct_rays(camera, ball, detector)
    center, forward = camera.center, camera.rotation[2]
    depth = ((ball - center) @ forward) / (rays @ forward)
    result: np.ndarray = center + rays * depth[:, None]
    if not anchor:
        return result.astype(np.float32)
    frames, residuals = [], []
    for i in shots(ball):
        if support[i] < 0.1:
            continue
        ray = rays[i]
        hands = wrists[i].astype(float) - center
        along = hands @ ray
        perp = np.linalg.norm(hands - along[..., None] * ray, axis=-1)
        distance = (result[i] - center) @ ray
        cost = np.hypot(perp, 0.3 * (along - distance))
        player, hand = np.unravel_index(cost.argmin(), cost.shape)
        if perp[player, hand] > 9 or cost[player, hand] > 2:
            continue
        offset = 0.3 if player < 2 else -0.3
        move = np.clip(0.6 * (along[player, hand] + offset - distance), -4, 4)
        frames.append(i)
        residuals.append(center + (distance + move) * ray - result[i])
    if frames:
        # Spread in world coordinates, tapering the two outer corrections to zero.
        times = [frames[0] - 10, *frames, frames[-1] + 10]
        for axis, values in enumerate(np.asarray(residuals).T):
            result[:, axis] += np.interp(np.arange(len(ball)), times, [0, *values, 0])
    return result.astype(np.float32)
