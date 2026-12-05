"""Render the fixed B00 capture comparison and court-plane shadow evidence."""

from __future__ import annotations

import argparse
import csv
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from numpy.typing import NDArray
from PIL import Image
from run_gsir import check_file, read_json

Array: TypeAlias = NDArray[Any]


def save_png(figure: Figure, path: Path) -> None:
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    image = Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB").quantize(colors=256)
    image.save(path, optimize=True)
    if path.stat().st_size > 512 * 1024:
        raise ValueError(f"Figure exceeds the run artifact size limit: {path}")


def load_rgb(path: Path) -> Array:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def draw_capture(
    paths: list[Path], projection: Array, opacity: Array, camera: str, output: Path,
) -> dict[str, float | int]:
    photo, nht, gsir, removed = map(load_rgb, paths)
    if len({image.shape for image in (photo, nht, gsir, removed)}) != 1:
        raise ValueError(f"{camera}: the comparison rasters differ")
    height, width = photo.shape[:2]
    u, v, z = projection.T
    shown = (z > 0.01) & (u >= -0.5) & (u < width - 0.5) & (v >= -0.5) & (v < height - 0.5)
    figure = Figure(figsize=(10.0, 6.1), dpi=112, layout="constrained")
    axes = figure.subplots(2, 2)
    for ax, rgb, title in zip(
        axes.flat, (photo, nht, gsir, removed),
        ("Capture with caster centres", "NHT", "GS-IR geometry", "GS-IR with 3,022 casters removed"),
        strict=True,
    ):
        ax.imshow(rgb, interpolation="nearest")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_axis_off()
    # Draw the same projected points without moving the image limits.
    markers = axes[0, 0].scatter(
        u[shown], v[shown], c=opacity[shown], s=6, cmap="plasma",
        norm=Normalize(0.0, 1.0), linewidths=0, alpha=0.8,
    )
    bar = figure.colorbar(markers, ax=axes, location="bottom", shrink=0.59, aspect=36, pad=0.012)
    bar.set_label("Gaussian opacity")
    figure.suptitle(camera, fontsize=12)
    save_png(figure, output)
    delta = np.abs(gsir.astype(np.int16) - removed.astype(np.int16))
    return {
        "projected_centres": int(shown.sum()),
        "rgb_pixels": height * width,
        "pixels_changed_by_more_than_8_of_255": int((delta.max(2) > 8).sum()),
        "upper_half_pixels_changed_by_more_than_8_of_255": int((delta.max(2) > 8)[:height // 2].sum()),
        "mean_absolute_rgb_delta_0_255": float(delta.mean()),
    }


def draw_cameras(
    plan: dict[str, Any], data: Mapping[str, Array], capture_ids: list[str], shown: list[str], output: Path,
) -> None:
    low, high = (np.asarray(plan["weather_box"][key]) for key in ("minimum_m", "maximum_m"))
    half_x, half_y = plan["playable_half_extent_m"]
    figure = Figure(figsize=(10.2, 5.6), dpi=110, layout="constrained")
    axes = figure.subplots(1, 2)
    selected = [capture_ids.index(camera) for camera in shown]
    matrices = (
        (data["capture_centres_m"], "429 captured cameras", "0.39", "."),
        (data["calibration_centres_m"], "32 calibration cameras", "#198c66", "^"),
        (data["positions_m"], "3,022 caster centres", "#bc3a4d", "."),
        (data["capture_centres_m"][selected], "2 comparison views", "#163e83", "*"),
    )
    for ax, axis, title in zip(axes, (1, 2), ("Court plan", "Side view"), strict=True):
        ax.add_patch(Rectangle(
            low[[0, axis]], high[0] - low[0], high[axis] - low[axis],
            fill=False, edgecolor="#776600", linestyle="--", linewidth=1.3, label="Weather box",
        ))
        if axis == 1:
            ax.add_patch(Rectangle(
                (-half_x, -half_y), 2 * half_x, 2 * half_y, fill=False,
                edgecolor="black", linewidth=1.1, label="Playing court",
            ))
            ax.plot([-half_x, half_x], [0, 0], color="black", linewidth=0.8)
        else:
            ax.plot([-half_x, half_x], [0, 0], color="black", linewidth=1.1, label="Court surface")
        for points, label, color, marker in matrices:
            ax.scatter(
                points[:, 0], points[:, axis], color=color, marker=marker,
                label=label, s=45 if marker == "*" else 7, alpha=0.52 if marker == "." else 0.95,
            )
        ax.set_title(title)
        ax.set_xlabel("Court X (m)")
        ax.set_ylabel("Court Y (m)" if axis == 1 else "Height Z (m)")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.18)
    axes[0].legend(loc="lower left", fontsize=7)
    save_png(figure, output)


def draw_floor(plan: dict[str, Any], data: Mapping[str, Array], output: Path) -> None:
    half_x, half_y = plan["playable_half_extent_m"]
    grid = data["court_grid_m"]
    vis, coverage, interior = (data[key] for key in ("court_visibility", "court_coverage", "court_interior"))
    figure = Figure(figsize=(5.7, 6.0), dpi=120, layout="constrained")
    ax = figure.subplots()
    raster = ax.pcolormesh(
        grid[..., 0], grid[..., 1], np.ma.masked_where(~coverage, vis),
        norm=Normalize(0.0, 1.0), shading="nearest", cmap="cividis",
    )
    ax.contour(grid[..., 0], grid[..., 1], interior, levels=[0.5], colors="white",
               linestyles="dashed", linewidths=0.55)
    ax.add_patch(Rectangle(
        (-half_x, -half_y), 2 * half_x, 2 * half_y, facecolor="none",
        edgecolor="#403754", linewidth=0.9,
    ))
    ax.plot([-half_x, half_x], [0, 0], color="#b58fcc", linewidth=0.7)
    ax.annotate("Projection away from sun", xy=(-4.9, 12.9), xytext=(4.9, 12.9),
                arrowprops={"arrowstyle": "->", "color": "#403754"}, va="center", ha="right")
    ax.set(xlabel="Court X (m)", ylabel="Court Y (m)", ylim=(-12.5, 14.0),
           title="Floor visibility · azimuth 0° · altitude 45°")
    ax.set_aspect("equal", adjustable="box")
    figure.colorbar(raster, ax=ax, label="Visible fraction of the solar disc", shrink=0.78)
    save_png(figure, output)


def write_distances(data: Mapping[str, Array], ids: list[str], directory: Path) -> None:
    path = directory / "blocker-distances.csv"
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow([
            "gaussian_id", "crossing_samples", "capture_id", "capture_distance_m",
            "calibration_index", "calibration_distance_m", "nearest_camera_set",
            "nearest_distance_m", "max_alpha_times_transmittance",
        ])
        for i, gaussian in enumerate(data["blocker_ids"]):
            writer.writerow([
                gaussian, data["crossing_counts"][i], ids[data["nearest_capture"][i]],
                f"{data['nearest_capture_m'][i]:.4f}", data["nearest_calibration"][i],
                f"{data['nearest_calibration_m'][i]:.4f}",
                "capture" if data["nearest_any"][i] < len(ids) else "calibration",
                f"{data['nearest_any_m'][i]:.4f}", f"{data['scene_max_weights'][gaussian]:.6g}",
            ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--figures", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    args = parser.parse_args()
    root = args.campaign
    capture = root / "gsir/observation-v1"
    reference = root / "gsir/observation-nht-v1"
    receipt = read_json(reference / "nht-receipt.json", "tennis_s1_nht_observation_v1")
    observation_path = capture / "observation.json"
    check_file(observation_path, receipt["capture_observation_sha256"])
    scan = read_json(observation_path, "tennis_s1_capture_observation_v1")
    shadow = read_json(root / "gsir/production-30k-v1/shadow-30000/request.json", "tennis_s1_request_v1")
    plan_path = Path(shadow["shadow"]["receiver_plan"]["path"])
    check_file(plan_path, shadow["shadow"]["receiver_plan"]["sha256"])
    plan = read_json(plan_path, "tennis_s1_shadow_receivers_v1")
    scene = read_json(root / "scene/scene-manifest.json", "court_weather_sun_scene_v1")
    args.figures.mkdir(parents=True, exist_ok=True)
    args.tables.mkdir(parents=True, exist_ok=True)
    with np.load(capture / "arrays.npz", allow_pickle=False) as data:
        for index, camera in enumerate(scan["selected_captures"]):
            nht = reference / receipt["previews"][camera]
            check_file(nht, receipt["sha256"][camera])
            photo = root / "scene" / f"images/{camera}.png"
            check_file(photo, scene["files"][f"images/{camera}.png"])
            comparison = draw_capture(
                [photo, nht, capture / f"{camera}-3dgs.png", capture / f"{camera}-removed.png"],
                data["projected_centres"][index], data["blocker_opacity"], camera,
                args.figures / f"caster-{camera}.png",
            )
            print(camera, comparison)
        draw_cameras(plan, data, scan["capture_ids"], scan["selected_captures"], args.figures / "caster-cameras.png")
        draw_floor(plan, data, args.figures / "caster-floor-visibility.png")
        write_distances(data, scan["capture_ids"], args.tables)


if __name__ == "__main__":
    main()
