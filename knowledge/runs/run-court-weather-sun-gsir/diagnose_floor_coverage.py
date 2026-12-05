"""Count S1 edits and explain rejected depths on the 32 frozen court views."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from make_request import write_json
from nht_floor_depth import DEPTH_RECEIPT_SCHEMA
from production_appearance import PLAN_SCHEMA, checked_path, completed
from production_floor_irradiance import SCHEMA as A2_SCHEMA
from production_floor_ratio import RATIO_PLAN_SCHEMA
from run_gsir import check_file, read_json, sha256
from s1_floor_irradiance import REGIONS as A2_REASONS
from s1_floor_ratio import EDITED, LUMA, PBR_LUMINANCE_FLOOR, floor_depth_regions
from s1_floor_ratio import REGIONS as A1_REASONS

AREA_NAMES = ("outside_projection", "play", "apron", "outer")
DEPTH_NAMES = ("unmeasured", "near", "within_tolerance", "far")
APRON_M = 2.0


def floor_projection(
    camera: dict[str, Any],
    receiver: dict[str, Any],
    pixel_offset: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return floor camera z, height change per unit z, and footprint classes."""
    world_to_camera = np.asarray(camera["R_w2c"], dtype=np.float64)
    center = -world_to_camera.T @ np.asarray(camera["t_w2c"])
    court_from_nht = np.linalg.inv(receiver["nht_from_reference_court"])
    to_court = court_from_nht[:3, :3]
    center_court = to_court @ center + court_from_nht[:3, 3]
    y, x = np.mgrid[: camera["height"], : camera["width"]]
    pixels = np.stack((x + pixel_offset, y + pixel_offset, np.ones_like(x)), axis=-1)
    rays = pixels @ (np.linalg.inv(camera["K"]).T @ world_to_camera @ to_court.T)
    height_change = rays[..., 2]
    floor_z = np.zeros_like(height_change)
    np.divide(-center_court[2], height_change, out=floor_z, where=height_change != 0)
    xy = center_court[:2] + floor_z[..., None] * rays[..., :2]
    low, high = receiver["ground_clip_m"]
    projected = (floor_z > 0) & ((low <= xy) & (xy <= high)).all(axis=-1)
    outside_lines = np.maximum(np.abs(xy) - receiver["playable_half_extent_m"], 0)
    distance = np.linalg.norm(outside_lines, axis=-1)
    areas = np.zeros(floor_z.shape, dtype=np.uint8)
    areas[projected] = AREA_NAMES.index("outer")
    areas[projected & (distance <= APRON_M)] = AREA_NAMES.index("apron")
    areas[projected & (distance == 0)] = AREA_NAMES.index("play")
    return floor_z, np.abs(height_change), areas


def signed_depth_error(
    surface_z: np.ndarray,
    support: np.ndarray,
    floor_z: np.ndarray,
    scale: np.ndarray,
    areas: np.ndarray,
) -> np.ndarray:
    """Use camera z for the sign and the original floor-normal metres for the magnitude."""
    measured = support & np.isfinite(surface_z) & (surface_z > 0) & (areas > 0)
    return np.where(measured, (surface_z - floor_z) * scale, np.nan)


def depth_state(error: np.ndarray, tolerance: float) -> np.ndarray:
    state = np.zeros(error.shape, dtype=np.uint8)
    state[np.isfinite(error)] = DEPTH_NAMES.index("within_tolerance")
    state[error < -tolerance] = DEPTH_NAMES.index("near")
    state[error > tolerance] = DEPTH_NAMES.index("far")
    return state


def a1_result(
    raw: dict[str, Any],
    camera: dict[str, Any],
    receiver: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = raw["points_nht"]
    support = raw["support"]
    z_floor, scale, areas = floor_projection(camera, receiver, 0.0)
    surface_z = points @ np.asarray(camera["R_w2c"])[2] + camera["t_w2c"][2]
    tags = floor_depth_regions(
        points, support, raw["shadow_coverage"], camera, receiver
    )
    dim = raw["no_edit_pbr"] @ LUMA < PBR_LUMINANCE_FLOOR
    tags[(tags == EDITED) & dim] = A1_REASONS.index("pbr_below_luminance_floor")
    return areas, tags, signed_depth_error(surface_z, support, z_floor, scale, areas)


def a2_result(
    depth: np.ndarray,
    tags: np.ndarray,
    raw: dict[str, Any],
    camera: dict[str, Any],
    receiver: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z_floor, scale, areas = floor_projection(camera, receiver, 0.5)
    valid = tags == EDITED
    ambient, shadow = raw["ambient_coverage"], raw["shadow_coverage"]
    dim = (raw["capture"] @ LUMA) < PBR_LUMINANCE_FLOOR
    selected = np.full(dim.shape, EDITED, dtype=np.uint8)
    selected[ambient & shadow & dim] = A2_REASONS.index("capture_below_luminance_floor")
    selected[ambient & ~shadow] = A2_REASONS.index("no_shadow_coverage")
    selected[~ambient] = A2_REASONS.index("outside_ao_volume")
    edited = tags.copy()
    edited[valid] = selected
    z = depth[..., 0]
    return areas, edited, signed_depth_error(z, np.isfinite(z), z_floor, scale, areas)


def verify_mask(
    areas: np.ndarray,
    tags: np.ndarray,
    error: np.ndarray,
    names: tuple[str, ...],
    expected: dict[str, int],
    tolerance: float,
    key: str,
) -> None:
    counts = np.bincount(tags.ravel(), minlength=len(names))
    wrong_depth = tags == names.index(
        next(name for name in names if name.endswith("depth_off_floor"))
    )
    if (
        dict(zip(names, counts.tolist(), strict=True)) != expected
        or not np.array_equal(areas > 0, tags > 0)
        or not np.array_equal(wrong_depth, np.abs(error) > tolerance)
    ):
        raise ValueError(
            f"{key}: calibrated footprint, depth or edit counts differ from the recorded QA"
        )


def region_depth_summary(values: np.ndarray, tolerance: float) -> dict[str, Any]:
    finite = np.isfinite(values)
    groups = {
        "near": values < 0,
        "at_floor": values == 0,
        "far": values > 0,
    }
    summary = {}
    for name, mask in groups.items():
        distance = np.abs(values[mask])
        summary[name] = {
            "pixels": int(distance.size),
            "beyond_tolerance": int(np.count_nonzero(distance > tolerance)),
            "abs_m_p5_p50_p95": np.percentile(distance, [5, 50, 95]).tolist()
            if distance.size
            else None,
        }
    return {**summary, "unmeasured": int(np.count_nonzero(~finite))}


def representatives(rows: list[dict[str, Any]]) -> list[tuple[int, str]]:
    ranked = sorted(
        (r for r in rows if r["view_index"] != 26),
        key=lambda r: (r["a1_edit_fraction"], r["view_index"]),
    )
    median = np.median([r["a1_edit_fraction"] for r in rows])
    middle = min(
        ranked[1:-1],
        key=lambda r: (abs(r["a1_edit_fraction"] - median), r["view_index"]),
    )
    return [
        (26, "Zero edited in A1"),
        (ranked[0]["view_index"], "Smallest remaining"),
        (middle["view_index"], "Near median"),
        (ranked[-1]["view_index"], "Largest"),
    ]


def overlay_plot(
    panels: list[tuple[int, str]],
    examples: dict[int, tuple[Any, ...]],
    path: Path,
) -> None:
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch

    colours = ("#059c8a", "#cf5c32", "#5754ac", "#e4b34e")
    rgba = np.array(
        [
            [0, 0, 0, 0],
            [0.02, 0.61, 0.54, 0.43],
            [0.81, 0.36, 0.20, 0.40],
            [0.34, 0.33, 0.67, 0.39],
            [0.89, 0.70, 0.31, 0.39],
        ],
        dtype=np.float32,
    )
    fig, axes = plt.subplots(4, 3, figsize=(10.2, 8.25))
    fig.subplots_adjust(
        left=0.02, right=0.98, bottom=0.07, top=0.96, wspace=0.035, hspace=0.18
    )
    for (index, title), columns in zip(panels, axes, strict=True):
        image, a1, a2, tolerance, fractions = examples[index]
        for ax, label in zip(columns, ("A0", "A1", "A2"), strict=True):
            ax.imshow(image, interpolation="bilinear")
            if label == "A0":
                ax.set_title(f"{title} · {index:02d}", fontsize=9)
            else:
                areas, tags, errors = a1 if label == "A1" else a2
                category = np.zeros(tags.shape, dtype=np.uint8)
                excluded = (areas > 0) & (tags != EDITED)
                category[excluded] = 4
                category[excluded & (errors < -tolerance)] = 2
                category[excluded & (errors > tolerance)] = 3
                category[tags == EDITED] = 1
                ax.imshow(rgba[category], interpolation="nearest")
                ax.contour(areas == 1, levels=[0.5], colors="#ffffff", linewidths=0.6)
                ax.contour(
                    (areas == 1) | (areas == 2),
                    levels=[0.5],
                    colors="#f8db8b",
                    linewidths=0.5,
                )
                ax.set_title(
                    f"{label} · {fractions[label]:.1%} of projected floor", fontsize=9
                )
            ax.axis("off")
    labels = ("Edited", "Depth in front", "Depth behind", "Other exclusion")
    handles = [Patch(color=c, label=s) for c, s in zip(colours, labels, strict=True)]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def analyze(a1_path: Path, a2_path: Path, output: Path) -> None:
    a1_plan = read_json(a1_path, RATIO_PLAN_SCHEMA)
    a2_plan = read_json(a2_path, A2_SCHEMA)
    if (
        a1_plan["source_plan"] != a2_plan["base"]
        or checked_path(a2_plan["a1_plan"]) != a1_path
    ):
        raise ValueError("A1 and A2 must use the same frozen render plan")
    base_path = checked_path(a2_plan["base"])
    base = read_json(base_path, PLAN_SCHEMA)
    manifest = checked_path(base["manifest"])
    qa_modules = [checked_path(ref) for ref in base["qa_modules"]]
    sys.path.insert(0, str(qa_modules[0].parent))
    from frozen_views import IMAGE_SIZE, FrozenViews, decode_jpeg

    frozen = FrozenViews.read(manifest.parent, base["manifest"]["sha256"])
    a1_qa = checked_path(a2_plan["a1_diagnosis"])
    a2_qa = a2_path.parent / "qa" / "diagnosis.json"
    recorded_a2 = Path(__file__).with_name("a2") / "qa-comparison.json"
    check_file(a2_qa, sha256(recorded_a2))
    old = read_json(a1_qa, "tennis_s1_floor_ratio_qa_diagnosis_v1")
    new = read_json(a2_qa, "tennis_s1_floor_irradiance_qa_v1")
    if old["plan_sha256"] != sha256(a1_path) or new["plan_sha256"] != sha256(a2_path):
        raise ValueError("The QA reports do not identify the two audited edit plans")
    old_render, request = completed(base_path.parent, "qa", base)
    new_receipt_path = a2_qa.with_name("irradiance-receipt.json")
    new_render = read_json(new_receipt_path, "tennis_s1_floor_irradiance_render_v1")
    checked_path(new_render["request"])
    depth_path = checked_path(new_render["depth"])
    depth = read_json(depth_path, DEPTH_RECEIPT_SCHEMA)
    if depth["view_manifest_sha256"] != base["manifest"]["sha256"]:
        raise ValueError("A2 depth was rendered for a different view manifest")
    depth_files = {row["base_sample_id"]: row["depth"] for row in depth["views"]}
    camera_path = Path(base["config"]["scene"]) / "cameras/calibration.json"
    scene_file = camera_path.parents[1] / "scene-manifest.json"
    check_file(scene_file, base["config"]["scene_sha256"])
    scene = read_json(scene_file, "court_weather_sun_scene_v1")
    check_file(camera_path, scene["files"]["cameras/calibration.json"])
    cameras = read_json(camera_path, "court_weather_sun_cameras_v1")["cameras"]
    receiver_path = checked_path(base["shadow"]["receiver_plan"])
    receiver = read_json(receiver_path, "tennis_s1_shadow_receivers_v1")
    court = frozen.document["target_court"]["binding"]["court_instance_id"]
    if court != receiver["weather_box"]["reference_court"]:
        raise ValueError(
            "Projected play boundaries must belong to the frozen target court"
        )
    tolerance = receiver["ground_alignment_q95_m"]
    panels = representatives(
        [
            {
                "view_index": row["view_index"],
                "a1_edit_fraction": row["a1"]["edited_floor_fraction"],
            }
            for row in new["views"]
        ]
    )
    needed = {index for index, _ in panels}
    examples = {}
    totals = {
        method: {area: Counter() for area in AREA_NAMES[1:]} for method in ("a1", "a2")
    }
    distances = {method: {area: [] for area in AREA_NAMES[1:]} for method in totals}
    agreement = np.zeros((3, 4, 4), dtype=np.int64)
    per_view = []
    for index, (row, camera, pair, a1_qa_row, a2_qa_row) in enumerate(
        zip(
            frozen.calibration(),
            cameras,
            request["views"],
            old["views"],
            new["views"],
            strict=True,
        ),
        1,
    ):
        key = row["base_sample_id"]
        if {
            item["base_sample_id"] for item in (camera, pair, a1_qa_row, a2_qa_row)
        } != {key}:
            raise ValueError("Comparison does not use the same ordered frozen cameras")
        name = f"{key}--{pair['light_id']}.npz"
        relative = f"render/{name}"
        a1_path_raw = base_path.parent / "qa" / relative
        check_file(a1_path_raw, old_render["output_files"][relative])
        with np.load(a1_path_raw, allow_pickle=False) as source:
            a1 = a1_result(source, camera, receiver)
        z = np.load(checked_path(depth_files[key]), allow_pickle=False)
        with (
            np.load(
                checked_path(new_render["receivers"][key]), allow_pickle=False
            ) as points,
            np.load(
                checked_path(new_render["views"][name]), allow_pickle=False
            ) as source,
        ):
            a2 = a2_result(z, points["regions"], source, camera, receiver)
        record = {"view_index": index, "base_sample_id": key}
        for method, (areas, tags, error), names, expected in (
            ("a1", a1, A1_REASONS, a1_qa_row["region_counts"]),
            ("a2", a2, A2_REASONS, a2_qa_row["a2"]["region_counts"]),
        ):
            verify_mask(
                areas, tags, error, names, expected, tolerance, f"{method}/{key}"
            )
            region_rows = {}
            for code, area in enumerate(AREA_NAMES[1:], 1):
                pixels = areas == code
                counts = np.bincount(tags[pixels], minlength=len(names))
                totals[method][area].update(
                    dict(zip(names, counts.tolist(), strict=True))
                )
                distances[method][area].append(error[pixels & (tags != EDITED)])
                region_rows[area] = {
                    "pixels": int(counts.sum()),
                    "edited": int(counts[EDITED]),
                }
            record[method] = region_rows
        per_view.append(record)
        joint = (a1[0] > 0) & (a1[0] == a2[0])
        a1_state, a2_state = (
            depth_state(result[2], tolerance)[joint] for result in (a1, a2)
        )
        codes = (a1[0][joint] - 1) * 16 + 4 * a1_state + a2_state
        agreement += np.bincount(codes, minlength=48).reshape(3, 4, 4)
        if index in needed:
            image = decode_jpeg(frozen.a0(row)[0], IMAGE_SIZE)
            ratios = {
                method.upper(): a2_qa_row[method]["edited_floor_fraction"]
                for method in totals
            }
            examples[index] = image, a1, a2, tolerance, ratios
    statistics = {}
    for method, by_area in totals.items():
        statistics[method] = {}
        for area, counts in by_area.items():
            pixels = counts.total()
            statistics[method][area] = {
                "pixels": pixels,
                "edited": counts["edited"],
                "excluded": pixels - counts["edited"],
                "edit_fraction": counts["edited"] / pixels if pixels else None,
                "reason_counts": dict(counts),
                "excluded_depth": region_depth_summary(
                    np.concatenate(distances[method][area]), tolerance
                ),
            }
    output.mkdir(parents=True, exist_ok=False)
    figure = output / "floor-coverage.png"
    overlay_plot(panels, examples, figure)
    write_json(
        output / "coverage.json",
        {
            "schema": "tennis_s1_floor_coverage_diagnosis_v1",
            "inputs": {
                "a1_qa_sha256": sha256(a1_qa),
                "a2_qa_sha256": sha256(a2_qa),
                "a1_source_sha256": sha256(base_path.parent / "qa" / "receipt.json"),
                "a2_source_sha256": sha256(new_receipt_path),
                "a2_depth_sha256": sha256(depth_path),
                "frozen_view_sha256": base["manifest"]["sha256"],
                "floor_sha256": sha256(receiver_path),
            },
            "court": court,
            "playable_half_extent_m": receiver["playable_half_extent_m"],
            "apron_m": APRON_M,
            "floor_tolerance_m": tolerance,
            "statistics": statistics,
            "views": per_view,
            "representative_views": panels,
            "joint_depth_states_a1_rows_a2_columns": {
                "state_order": list(DEPTH_NAMES),
                "by_area": dict(zip(AREA_NAMES[1:], agreement.tolist(), strict=True)),
            },
            "figure": {"file": figure.name, "sha256": sha256(figure)},
        },
    )
    print(f"Wrote {output / 'coverage.json'} and {figure}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("a1-plan", "a2-plan", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.a1_plan.resolve(), args.a2_plan.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
