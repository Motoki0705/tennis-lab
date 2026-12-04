"""Plot the floor measurements and observed caster centres for one S2 receiver case."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image
from production_jobs import sha
from scipy.spatial.transform import Rotation

COLORS = ("#1476a8", "#109477", "#7b5fa2", "#d05c0b", "#a33943")
GROUP_LABELS = ("Centres ≥5 m", "Outside the court", "Net and posts", "Near-floor false", "Elevated false")


def save(figure: Figure, path: Path) -> None:
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB").quantize(colors=256).save(path, optimize=True)
    if path.stat().st_size > 512 * 1024:
        raise ValueError(f"Figure exceeds run artifact limit: {path}")


def floor_image(xy, visibility, half_extent):
    count = (2 * half_extent / 0.035).astype(int) + 1
    indices = np.rint((xy + half_extent) * (count - 1) / (2 * half_extent)).astype(int)
    image = np.full(count[::-1], np.nan, dtype=np.float32)
    if np.any((indices < 0) | (indices >= count)) or len(np.unique(indices, axis=0)) != len(xy):
        raise ValueError("Floor sample grid does not match the pinned S1 ROI")
    image[indices[:, 1], indices[:, 0]] = visibility
    return image


def draw_floor(case, data, anchored, old, half_extent, output):
    figure = Figure(figsize=(11, 7.4), dpi=110, layout="constrained")
    axes = figure.subplots(2, 4)
    lookup = {light["light_id"]: i for i, light in enumerate(old["lights"])}
    ordered = sorted(enumerate(case["lights"]), key=lambda pair: (pair[1]["elevation_deg"], pair[1]["azimuth_deg"]))
    for ax, (index, light) in zip(axes.flat, ordered, strict=True):
        xy = anchored[f"floor_xy_m_{lookup[light['light_id']]}"]
        visibility = data[f"{index}_floor_visibility"]
        if len(xy) != len(visibility):
            raise ValueError("The receiver run changed the floor sample count")
        image = floor_image(xy, visibility, half_extent)
        hx, hy = half_extent
        raster = ax.imshow(image, origin="lower", extent=(-hx, hx, -hy, hy),
                           interpolation="none", cmap="cividis", vmin=0, vmax=1)
        ax.set_facecolor("0.87")
        false = light["top_down_floor"]["fake_blocked_fraction_of_roi"]
        ax.set_title(f"{light['azimuth_deg']}° / {light['elevation_deg']}°\nFalse {false:.1%}", fontsize=10)
        ax.set_xlabel("Court X (m)")
        if ax in axes[:, 0]:
            ax.set_ylabel("Court Y (m)")
    figure.suptitle("B00 direct visibility at the fixed floor samples")
    figure.colorbar(raster, ax=axes, label="Visible fraction of potential direct irradiance", shrink=0.72)
    save(figure, output / "receiver-floor-visibility.png")


def draw_view_reference(case, data, output):
    index, light = max(enumerate(case["lights"]), key=lambda row: row[1]["top_down_floor"]["fake_blocked_fraction_of_roi"])
    figure = Figure(figsize=(8.8, 4.8), dpi=110, layout="constrained")
    axes = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.7]})
    titles = ("Nadir", f"Frozen camera {light['base_sample_id'][:12]}")
    for ax, key, title in zip(axes, ("top_rgb", "fixed_rgb"), titles, strict=True):
        ax.imshow(np.clip(data[f"{index}_{key}"].transpose(1, 2, 0), 0, 1))
        ax.set_title(title, fontsize=10)
        ax.set_axis_off()
    figure.suptitle(f"B00 geometry RGB before relighting · {light['azimuth_deg']}° / {light['elevation_deg']}°")
    save(figure, output / "receiver-view-reference.png")


def draw_geometry(plan, xyz, groups, output):
    figure = Figure(figsize=(10.5, 5.8), dpi=110, layout="constrained")
    axes = figure.subplots(1, 2)
    lo, hi = (np.asarray(plan["weather_box"][key]) for key in ("minimum_m", "maximum_m"))
    hx, hy = plan["playable_half_extent_m"]
    for ax, second, title in zip(axes, (1, 2), ("Court plan", "Side view"), strict=True):
        ax.add_patch(Rectangle((lo[0], lo[second]), hi[0] - lo[0], hi[second] - lo[second],
                               fill=False, ec="0.45", ls="--", lw=0.8, label="Weather box"))
        ax.plot([-hx, hx], [0, 0], "k-", lw=1)
        if second == 1:
            ax.add_patch(Rectangle((-hx, -hy), 2 * hx, 2 * hy, fill=False, ec="black", lw=1))
        for group, color in enumerate(COLORS):
            selected = xyz[groups == group]
            ax.scatter(selected[:, 0], selected[:, second], c=color, label=GROUP_LABELS[group], s=6, alpha=0.65, linewidths=0)
        ax.set_title(title)
        ax.set_xlabel("Court X (m)")
        ax.set_ylabel("Court Y (m)" if second == 1 else "Height Z (m)")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.2)
    axes[0].legend(loc="lower left", fontsize=7)
    figure.suptitle("Casters ranked by their top-view irradiance-deficit contribution")
    save(figure, output / "receiver-caster-geometry.png")


def draw_captures(payload, captured, selected, output):
    scene = Path(payload["scene_root"])
    info = json.loads((scene / "captured-splits.json").read_text())["images"]
    image_names = {row["camera_id"]: row["image"] for row in info}
    image_model = scene / "sparse/0"
    image_rows = (line.split() for line in (image_model / "images.txt").read_text().splitlines() if not line.startswith("#"))
    poses = {parts[9]: parts for parts in image_rows if len(parts) == 10 and parts[9].endswith(".png")}
    camera_rows = (line.split() for line in (image_model / "cameras.txt").read_text().splitlines() if not line.startswith("#"))
    intrinsics = {row[0]: np.asarray(row[4:8], dtype=np.float64) for row in camera_rows if len(row) == 8 and row[1] == "PINHOLE"}
    best = captured["max_capture_index"][selected]
    weight = captured["max_pixel_weight"][selected]
    valid = best >= 0
    ranked = np.argsort(np.bincount(best[valid], weights=weight[valid], minlength=len(payload["train_ids"])))[::-1]
    photos = [i for i in ranked if (best == i).any()][:2]
    transform = np.asarray(payload["receiver_plan"]["nht_from_reference_court"])
    xyz = captured["center_m"][selected] @ transform[:3, :3].T + transform[:3, 3]
    groups = captured["group"][selected]
    figure = Figure(figsize=(10.8, 4.2), dpi=110, layout="constrained")
    axes = figure.subplots(1, 2)
    for ax, index in zip(axes, photos, strict=False):
        capture_id = payload["train_ids"][index]
        image = image_names[capture_id]
        fields = poses[image]
        w, x, y, z = map(float, fields[1:5])
        camera_r = Rotation.from_quat([x, y, z, w]).as_matrix()
        camera_t = np.asarray(fields[5:8], dtype=np.float64)
        local = xyz @ camera_r.T + camera_t
        fx, fy, cx, cy = intrinsics[fields[8]]
        u = fx * local[:, 0] / np.maximum(local[:, 2], 1e-10) + cx
        v = fy * local[:, 1] / np.maximum(local[:, 2], 1e-10) + cy
        with Image.open(scene / "images" / image) as photo:
            w_photo, h_photo = photo.size
            ax.imshow(photo.convert("RGB"))
        inside = (best == index) & (local[:, 2] > 0.01) & (u >= 0) & (u < w_photo) & (v >= 0) & (v < h_photo)
        for group, color in enumerate(COLORS):
            mask = inside & (groups == group)
            ax.scatter(u[mask], v[mask], c=color, s=12, ec="white", linewidths=0.25, label=GROUP_LABELS[group])
        ax.set(xlim=(0, w_photo - 1), ylim=(h_photo - 1, 0), title=capture_id)
        ax.set_axis_off()
    if photos:
        axes[0].legend(loc="lower left", fontsize=7)
    for ax in axes[len(photos):]:
        ax.set_axis_off()
    figure.suptitle("Caster centre projections in their maximum-contribution captures")
    save(figure, output / "receiver-caster-captures.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("request", "measured", "anchored", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--case", default="upstream_distances")
    args = parser.parse_args()
    payload = json.loads(args.request.read_text())
    receipt = json.loads((args.measured / "receiver-sun.json").read_text())
    previous = json.loads((args.anchored / "direct-sun-trace.json").read_text())
    case, = (case for case in receipt["cases"] if case["name"] == args.case)
    planes, contributions = args.measured / case["artifact"], args.measured / "capture-contributions.npz"
    pinned = args.anchored / "direct-sun-trace.npz"
    if (sha(args.request) != receipt["request_sha256"] or receipt["request_sha256"] != previous["request_sha256"]
            or receipt["frozen_sha256"] != previous["frozen_sha256"] or sha(planes) != case["artifact_sha256"]
            or sha(contributions) != receipt["capture_contributions_sha256"] or sha(pinned) != previous["trace_sha256"]):
        raise ValueError("Figure inputs differ from the pinned data and traces")
    args.output.mkdir(parents=True, exist_ok=True)
    plan = payload["receiver_plan"]
    with np.load(planes, allow_pickle=False) as data, np.load(pinned, allow_pickle=False) as anchored, np.load(contributions, allow_pickle=False) as captured:
        draw_floor(case, data, anchored, previous, np.asarray(plan["playable_half_extent_m"]), args.output)
        draw_view_reference(case, data, args.output)
        subset = captured["local_index"]
        scores = sum(data[f"{i}_caster_scores"][subset] for i in range(len(case["lights"])))
        order = np.argsort(-scores, kind="stable")
        order = order[scores[order] > 0]
        draw_geometry(plan, captured["center_m"][order[:4000]], captured["group"][order[:4000]], args.output)
        draw_captures(payload, captured, order[:1000], args.output)


if __name__ == "__main__":
    main()
