"""Freeze native-raster A0 court-line intersections and ROI masks."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

import cv2
import numpy as np
from composite import srgb_to_linear
from frozen_views import IMAGE_SIZE, FrozenViews, decode_jpeg

from src.synthetic_data_generation.alignment.contracts import AlignmentResult
from src.synthetic_data_generation.dataset.court.scale.publication import (
    contained,
    read_json,
)
from src.synthetic_data_generation.dataset.court.scale.quality import roi_mask
from src.synthetic_data_generation.scene_contract import SceneCamera
from src.utils.data.image_record_store import file_sha256
from src.utils.io import save_json_atomic
from src.utils.schema.court import (
    GROUND_COURT_KP_NAMES,
    STANDARD_COURT_CONFIG,
    court_keypoints_3d,
)

ANCHOR_SCHEMA = "court_weather_sun_qa_anchors_v1"
LUMINANCE = np.array([0.2126, 0.7152, 0.0722])
# Ordered physical IDs along each painted line in the immutable CourtKP20 schema.
COURT_LINES = (
    (0, 4, 6, 1),
    (2, 5, 7, 3),
    (0, 2),
    (1, 3),
    (4, 8, 10, 5),
    (6, 9, 11, 7),
    (8, 12, 9),
    (10, 13, 11),
    (12, 13),
)


@dataclass(frozen=True)
class FitSettings:
    search_px: float = 8.0
    support_px: float = 25.0
    gap_px: float = 6.0
    min_edge_step: float = 0.016
    max_width_px: float = 12.0


@dataclass(frozen=True)
class LocalLine:
    direction: list[float]
    offsets: list[float]


@dataclass(frozen=True)
class Stripe:
    tangent: np.ndarray
    normal: np.ndarray
    edges: np.ndarray
    support: tuple[float, float]

    def polygon(self, origin: np.ndarray) -> np.ndarray:
        left, right = self.edges
        start, stop = self.support
        polygon: np.ndarray = np.array(
            [
                origin + t * self.tangent + (edge[0] + t * edge[1]) * self.normal
                for t, edge in (
                    (start, left),
                    (stop, left),
                    (stop, right),
                    (start, right),
                )
            ]
        )
        return polygon


def _edge_peaks(
    derivatives: np.ndarray, grid: np.ndarray, index: np.ndarray
) -> np.ndarray:
    rows = np.arange(len(index))
    previous = derivatives[rows, np.maximum(index - 1, 0)]
    chosen = derivatives[rows, index]
    following = derivatives[rows, np.minimum(index + 1, len(grid) - 1)]
    curvature = previous - 2 * chosen + following
    refined = np.zeros(len(index))
    use = (
        (index > 0)
        & (index < len(grid) - 1)
        & np.isfinite(previous)
        & np.isfinite(following)
        & (curvature < -1e-12)
    )
    # A parabola through three gradient samples refines the 0.5-pixel grid.
    np.divide(0.25 * (previous - following), curvature, out=refined, where=use)
    peaks: np.ndarray = grid[index] + np.clip(refined, -0.25, 0.25)
    return peaks


def _fit_stripe(
    luminance: np.ndarray, origin: np.ndarray, line: LocalLine, settings: FitSettings
) -> tuple[Stripe | None, str | None]:
    tangent = np.array(line.direction)
    normal = np.array([-tangent[1], tangent[0]])
    along = np.array(line.offsets)
    if along.size < 5:
        return None, "edge_profile_count"

    radius = settings.search_px + settings.max_width_px / 2 + 1
    across = np.arange(-radius, radius + 0.1, 0.5)
    xy = origin + along[:, None, None] * tangent + across[None, :, None] * normal
    profiles = cv2.remap(
        np.asarray(luminance, dtype=np.float32),
        xy[..., 0].astype(np.float32),
        xy[..., 1].astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=float("nan"),
    )
    derivatives = np.diff(profiles, axis=1)
    edges = (across[1:] + across[:-1]) / 2
    widths = edges[None, :] - edges[:, None]
    centers = (edges[None, :] + edges[:, None]) / 2
    edge_strength = np.minimum(derivatives[:, :, None], -derivatives[:, None, :])
    candidate = (
        (widths >= 1.0)
        & (widths <= settings.max_width_px)
        & (np.abs(centers) <= settings.search_px)
        & (edge_strength >= settings.min_edge_step)
    )
    scores = np.where(candidate, edge_strength - 0.003 * np.abs(centers), -np.inf)
    best = scores.reshape(len(along), -1).argmax(axis=1)
    i, j = best // len(edges), best % len(edges)
    supported = candidate[np.arange(len(along)), i, j]
    along = along[supported]
    if along.size < 5:
        return None, "edge_pair_count"
    profiles = derivatives[supported]
    paired = np.column_stack(
        (
            _edge_peaks(profiles, edges, i[supported]),
            _edge_peaks(-profiles, edges, j[supported]),
        )
    )

    # Fit a common stripe consensus before estimating both edge lines separately.
    middle = paired.mean(axis=1)
    delta_t = along[None, :] - along[:, None]
    p, q = np.nonzero(delta_t >= 6)
    slopes = (middle[q] - middle[p]) / delta_t[p, q]
    intercepts = middle[p] - slopes * along[p]
    plausible = (np.abs(slopes) <= 0.25) & (np.abs(intercepts) <= settings.search_px)
    slopes, intercepts = slopes[plausible], intercepts[plausible]
    if slopes.size == 0:
        return None, "line_fit_no_consensus"
    residual = np.abs(intercepts[:, None] + slopes[:, None] * along - middle)
    inliers = residual <= 1.0
    rank = np.lexsort((np.abs(intercepts), -inliers.sum(axis=1)))
    selected = inliers[rank[0]]
    if selected.sum() < 5 or np.ptp(along[selected]) < 8:
        return None, "line_fit_support_span"
    design = np.stack([np.ones(int(selected.sum())), along[selected]], axis=1)
    fitted, *_ = np.linalg.lstsq(design, paired[selected], rcond=None)
    if not 0.5 <= fitted[0, 1] - fitted[0, 0] <= settings.max_width_px:
        return None, "line_fit_width"
    return Stripe(
        tangent, normal, fitted.T, (along[selected].min(), along[selected].max())
    ), None


def fit_intersection(
    luminance: np.ndarray,
    projected_xy: list[float],
    lines: list[LocalLine],
    settings: FitSettings,
) -> tuple[list[float] | None, str | None, list[Stripe]]:
    origin = np.array(projected_xy)
    stripes: list[Stripe] = []
    for index, line in enumerate(lines):
        stripe, reason = _fit_stripe(luminance, origin, line, settings)
        if stripe is None:
            return None, f"{reason}_line_{index + 1}", []
        stripes.append(stripe)
    centerlines = np.array([stripe.edges.mean(axis=0) for stripe in stripes])
    normals = np.stack([stripe.normal for stripe in stripes])
    tangents = np.stack([stripe.tangent for stripe in stripes])
    matrix = normals - centerlines[:, 1, None] * tangents
    if abs(np.linalg.det(matrix)) < 0.15:
        return None, "intersection_nearly_parallel", []
    shift = np.linalg.solve(matrix, centerlines[:, 0])
    if np.linalg.norm(shift) > settings.search_px:
        return None, "intersection_outside_search", []
    xy = origin + shift
    height, width = luminance.shape
    if not (0 <= xy[0] < width and 0 <= xy[1] < height):
        return None, "fitted_intersection_out_of_frame", []
    return xy.tolist(), None, stripes


def _local_lines(
    physical_id: int,
    points: dict[int, dict[str, Any]],
    camera: SceneCamera,
    settings: FitSettings,
) -> list[LocalLine]:
    origin = np.array(points[physical_id]["uv"])
    project_vector = (
        np.array(camera.intrinsics).reshape(3, 3)
        @ camera.camera_to_scene.matrix()[:3, :3].T
    )
    windows: list[LocalLine] = []
    for line in COURT_LINES:
        if physical_id not in line:
            continue
        direction_3d = np.subtract(
            points[line[-1]]["scene_xyz_m"], points[line[0]]["scene_xyz_m"]
        )
        h = project_vector @ direction_3d
        tangent = h[:2] - origin * h[2]
        length = np.linalg.norm(tangent)
        if length < 1e-9:
            return []
        tangent /= length

        offsets: list[float] = []
        at = line.index(physical_id)
        for adjacent in (at - 1, at + 1):
            if 0 <= adjacent < len(line):
                point = points[line[adjacent]]
                limit = settings.support_px
                if point["in_front"]:
                    neighbor_distance = float(
                        np.linalg.norm(np.subtract(point["uv"], origin))
                    )
                    limit = min(limit, 0.8 * neighbor_distance)
                sign = -1 if adjacent < at else 1
                offsets.extend(
                    (sign * np.arange(settings.gap_px, limit + 0.01, 2)).tolist()
                )
        windows.append(LocalLine(tangent.tolist(), sorted(offsets)))
    return windows


def anchor_points(
    luminance: np.ndarray,
    projection: dict[str, Any],
    camera: SceneCamera,
    settings: FitSettings,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    points = {
        cls["points"][0]["physical_index"]: cls["points"][0]
        for cls in projection["classes"]
    }
    if len(projection["classes"]) != 14 or set(points) != set(range(14)):
        raise ValueError("Missing or duplicate physical KP14 indices.")
    line_core = np.zeros(luminance.shape, dtype=np.uint8)
    records: list[dict[str, Any]] = []
    for physical_id, name in enumerate(GROUND_COURT_KP_NAMES):
        point = points[physical_id]
        origin = point["uv"]
        xy, reason = None, None
        lines: list[LocalLine] = []
        if not point["in_front"]:
            reason = "behind_camera"
        elif not point["in_frame"]:
            reason = "projected_out_of_frame"
        elif point["renderer_visible"] is not True:
            reason = "not_renderer_visible"
        else:
            lines = _local_lines(physical_id, points, camera, settings)
            if len(lines) != 2:
                reason = "degenerate_projected_direction"
            else:
                xy, reason, stripes = fit_intersection(
                    luminance, origin, lines, settings
                )
                for stripe in stripes:
                    polygon = stripe.polygon(np.array(origin))
                    cv2.fillConvexPoly(
                        line_core, np.rint(16 * polygon).astype(np.int32), 1, shift=4
                    )
        records.append(
            {
                "physical_index": physical_id,
                "physical_name": name,
                "projected_xy": origin,
                "a0_xy": xy,
                "reason": reason,
                "lines": [asdict(line) for line in lines],
            }
        )
    return records, line_core


def _roi_masks(
    rgb: np.ndarray,
    record: dict[str, Any],
    line_core: np.ndarray,
    camera: SceneCamera,
    alignment: AlignmentResult,
    near_m: float,
) -> dict[str, np.ndarray]:
    masks: dict[str, np.ndarray] = {}
    for court in alignment.layout.courts:
        key = court.court_instance_id
        masks[key] = roi_mask(
            {
                "camera": record["camera"],
                "projection": record["projection"],
                "target_court": {"binding": {"court_instance_id": key}},
            },
            near_m,
        )
    surface = np.logical_or.reduce(list(masks.values()))
    masks["line_core"] = line_core.astype(bool)
    band = cv2.dilate(line_core, np.ones((9, 9), dtype=np.uint8)).astype(bool)
    inner = cv2.dilate(line_core, np.ones((3, 3), dtype=np.uint8)).astype(bool)
    masks["line_band"] = band
    masks["court_near_line"] = surface & band & ~inner

    # These regions are image/geometry proposals for review, not segmentation.
    height, width = surface.shape
    bright_cool = (rgb[..., 2].astype(float) + 12 >= rgb[..., 0]) & (
        rgb.min(axis=-1) > 122
    )
    sky = np.zeros_like(surface)
    sky[: height // 2] = bright_cool[: height // 2] & ~surface[: height // 2]
    _, components = cv2.connectedComponents(sky.astype(np.uint8))
    touches_top = set(np.unique(components[0])) - {0}
    masks["sky_candidate"] = np.isin(components, list(touches_top))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 40, 100)
    texture = cv2.blur((edges > 0).astype(np.float32), (13, 13))
    surround = cv2.dilate(
        surface.astype(np.uint8), np.ones((41, 41), dtype=np.uint8)
    ).astype(bool)
    masks["fence_candidate"] = (
        surround & ~surface & ~masks["sky_candidate"] & (texture > 0.12)
    )

    posts = np.zeros_like(line_core)
    post_points = court_keypoints_3d(STANDARD_COURT_CONFIG)[15:19].numpy()
    for court in alignment.layout.courts:
        xyz = court.scene_from_court.apply(post_points)
        camera_xyz = camera.camera_to_scene.inverse().apply(xyz)
        for pair in (slice(0, 2), slice(2, 4)):
            if np.all(camera_xyz[pair, 2] >= near_m):
                uv, _ = camera.project_scene_points(xyz[pair])
                line = np.rint(
                    np.clip(uv, -(height + width), 2 * (height + width))
                ).astype(int)
                cv2.line(posts, tuple(line[0]), tuple(line[1]), 1, thickness=9)
    masks["post_candidate"] = posts.astype(bool)
    return masks


def _scene_json(views: FrozenViews, root: Path, field: str) -> dict[str, Any]:
    reference = views.document["scene"][field]
    path = contained(root, reference["path"])
    if file_sha256(path) != reference["sha256"]:
        raise ValueError(f"Frozen {field} hash changed.")
    value: dict[str, Any] = read_json(path)
    return value


def freeze_anchors(views: FrozenViews, scene_root: Path, output: Path) -> Path:
    rows = views.calibration()
    alignment = AlignmentResult.from_dict(_scene_json(views, scene_root, "alignment"))
    runtime = _scene_json(views, scene_root, "runtime_config")
    near_m = runtime["near_plane"] / alignment.metric_adapter.nht_scene_units_per_metre
    if not math.isfinite(near_m) or near_m <= 0:
        raise ValueError("Expected a positive metric near plane.")

    settings = FitSettings()
    output = output.absolute()
    if output.resolve().is_relative_to(views.root) or output.resolve().is_relative_to(
        scene_root.resolve()
    ):
        raise ValueError("QA output must be outside the frozen inputs and scene.")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".qa-") as temporary:
        stage = Path(temporary) / "anchors"
        (stage / "masks").mkdir(parents=True)
        results = []
        for row in rows:
            key = row["base_sample_id"]
            jpeg, record = views.a0(row)
            rgb = decode_jpeg(jpeg, IMAGE_SIZE)
            camera = SceneCamera.from_dict(row["camera"])
            projection = row["target_projection"]
            if projection not in record["projection"]["courts"]:
                raise ValueError(f"Frozen target projection changed for {key}.")
            luminance = srgb_to_linear(rgb.astype(np.float32) / 255) @ LUMINANCE
            points, line_core = anchor_points(luminance, projection, camera, settings)
            masks = _roi_masks(rgb, record, line_core, camera, alignment, near_m)
            relative = f"masks/{key}.npz"
            np.savez_compressed(
                stage / relative, allow_pickle=False, **cast(dict[str, Any], masks)
            )
            roi_records = {}
            for name, mask in masks.items():
                needs_review = name.endswith("_candidate")
                roi_records[name] = {
                    "pixels": int(mask.sum()),
                    "needs_review": needs_review,
                    "reason": "candidate_requires_visual_review"
                    if needs_review
                    else ("no_projected_support" if not mask.any() else None),
                }
            reasons = Counter(p["reason"] for p in points if p["reason"] is not None)
            results.append(
                {
                    "base_sample_id": key,
                    "a0_jpeg_sha256": row["a0_jpeg"]["sha256"],
                    "trajectory_id": row["trajectory_id"],
                    "points": points,
                    "adopted": len(points) - sum(reasons.values()),
                    "missing_reasons": dict(reasons),
                    "mask_file": relative,
                    "mask_sha256": file_sha256(stage / relative),
                    "rois": roi_records,
                }
            )
        save_json_atomic(
            {
                "schema": ANCHOR_SCHEMA,
                "view_manifest_sha256": views.sha,
                "image_size_wh": list(IMAGE_SIZE),
                "near_plane_m": near_m,
                "fit_settings": asdict(settings),
                "views": results,
            },
            stage / "qa-anchors.json",
        )
        stage.rename(output)
    return output / "qa-anchors.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--view-manifest-sha256", required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    views = FrozenViews.read(args.inputs, args.view_manifest_sha256)
    print(freeze_anchors(views, args.scene_root, args.output))


if __name__ == "__main__":
    main()
