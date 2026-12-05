"""Score A3 and locate the edit and shadow boundaries at the frozen stripes."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from diagnose_appearance_qa import score
from make_request import write_json
from production_appearance import QA_SCHEMA, checked_path, completed
from production_floor_apron import (
    A2_PLAN_SCHEMA,
    A2_RENDER,
    PASS,
    RENDER,
    RULE,
    open_plan,
    views,
)
from production_floor_ratio import validate_score
from run_gsir import check_file, read_json, sha256
from s1_floor_apron import REGIONS
from s1_floor_irradiance import apply_floor_irradiance
from s1_floor_ratio import EDITED, LUMA, PBR_LUMINANCE_FLOOR, floor_depth_regions

RUN = Path(__file__).resolve().parent
SUMMARY = "tennis_s1_floor_apron_diagnosis_v1"
BOUNDARIES = ("mask_only", "shadow_only", "both", "neither")


def crossing(
    state: np.ndarray, stripe: np.ndarray, valid: np.ndarray
) -> tuple[bool, bool]:
    """Check adjoining stripe pixels and flag missing visibility on the stripe."""
    usable = stripe & valid
    across_x = usable[:, :-1] & usable[:, 1:] & (state[:, :-1] != state[:, 1:])
    across_y = usable[:-1] & usable[1:] & (state[:-1] != state[1:])
    return bool(across_x.any() or across_y.any()), bool(np.any(stripe & ~valid))


def stripe_window(
    a0_luma: np.ndarray,
    point: dict[str, Any],
    settings: Any,
) -> tuple[tuple[slice, slice], list[np.ndarray]]:
    """Return the frozen QA search crop and the two fitted stripe cores."""
    from geometry_qa import SEARCH_PX, prepare_intersection
    from qa_anchors import LocalLine, fit_intersection

    template, reason = prepare_intersection(a0_luma, point, settings)
    if template is None:
        raise ValueError(f"Frozen stripe template changed: {reason}")
    origin = np.asarray(point["projected_xy"])
    _, _, stripes = fit_intersection(
        a0_luma,
        point["projected_xy"],
        [LocalLine(**line) for line in point["lines"]],
        settings,
    )
    x0, y0, x1, y1 = template.bounds
    radius = SEARCH_PX
    low = np.array([x0 - radius, y0 - radius])
    box = np.s_[y0 - radius : y1 + radius, x0 - radius : x1 + radius]
    cores = []
    for stripe in stripes:
        polygon = np.rint(16 * (stripe.polygon(origin) - low)).astype(np.int32)
        mask = np.zeros(a0_luma[box].shape, dtype=np.uint8)
        cv2.fillConvexPoly(mask, polygon, 1, shift=4)
        cores.append(mask.astype(bool))
    return box, cores


def boundary_context(
    a0_luma: np.ndarray,
    point: dict[str, Any],
    settings: Any,
    edited: np.ndarray,
    visibility: np.ndarray,
) -> dict[str, Any]:
    box, cores = stripe_window(a0_luma, point, settings)
    lit = visibility[box] >= 0.5
    valid = np.isfinite(visibility[box])
    selected = edited[box]
    mask_crossings, shadow_crossings, incomplete = [], [], []
    for core in cores:
        mask_crossings.append(crossing(selected, core, np.ones_like(valid))[0])
        shadow, unknown = crossing(lit, core, valid)
        shadow_crossings.append(shadow)
        incomplete.append(unknown)
    category = {
        (True, True): "both",
        (True, False): "mask_only",
        (False, True): "shadow_only",
        (False, False): "neither",
    }[any(mask_crossings), any(shadow_crossings)]
    return {
        "category": category,
        "edit_boundary_by_stripe": mask_crossings,
        "shadow_boundary_by_stripe": shadow_crossings,
        "incomplete_visibility_by_stripe": incomplete,
    }


def floor_visibility(
    shape: tuple[int, ...], indices: np.ndarray, samples: dict[str, np.ndarray]
) -> np.ndarray:
    values = np.full(shape, np.nan, dtype=np.float32)
    covered = samples["shadow_coverage"]
    values.ravel()[indices[covered]] = samples["shadow_visibility"][covered]
    return values


def report_boundaries(
    a0_luma: np.ndarray,
    anchor: dict,
    evaluated: dict,
    settings: Any,
    mask: np.ndarray,
    visibility: np.ndarray,
    index: int,
    *,
    keep_paired: bool,
) -> list[dict[str, Any]]:
    observations = []
    for measured, reference in zip(evaluated["points"], anchor["points"], strict=True):
        if (measured["physical_index"], measured["a0_xy"]) != (
            reference["physical_index"],
            reference["a0_xy"],
        ):
            raise ValueError(
                "The scored intersection does not match the frozen A0 anchor"
            )
        if reference["a0_xy"] is None or (
            measured["vendor_xy"] is not None and not keep_paired
        ):
            continue
        context = boundary_context(a0_luma, reference, settings, mask, visibility)
        observations.append(
            {
                "base_sample_id": anchor["base_sample_id"],
                "view_index": index,
                "physical_index": measured["physical_index"],
                "physical_name": reference["physical_name"],
                "a0_xy": measured["a0_xy"],
                "reason": measured["reason"],
                "missing": measured["vendor_xy"] is None,
                **context,
            }
        )
    return observations


def counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counter = Counter(row["category"] for row in rows)
    return {
        **{category: counter[category] for category in BOUNDARIES},
        "incomplete_shadow_visibility": sum(
            any(row["incomplete_visibility_by_stripe"]) for row in rows
        ),
    }


def render_comparison(
    directory: Path, examples: list[dict[str, Any]], representatives: list[list[Any]]
) -> Path:
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch

    plot, axes = plt.subplots(4, 5, figsize=(14, 7.7))
    plot.subplots_adjust(
        left=0.018, right=0.982, top=0.95, bottom=0.075, wspace=0.035, hspace=0.15
    )
    colours = ("#009e83", "#d47931")
    by_index = {row["index"]: row for row in examples}
    for (index, _), row_axes in zip(representatives, axes, strict=True):
        row = by_index[index]
        for column, (name, ax) in enumerate(
            zip(
                ("A0", "A1 mask", "A2 mask", "A3 mask", "A3 JPEG"),
                row_axes,
                strict=True,
            )
        ):
            ax.imshow(row["a3"] if column == 4 else row["a0"], interpolation="bilinear")
            if 1 <= column <= 3:
                mask = row["masks"][column - 1]
                rgba = np.zeros((*mask.shape, 4), dtype=np.float32)
                rgba[mask] = [0, 0.62, 0.51, 0.53]
                if column == 3:
                    rgba[row["occluders"]] = [0.83, 0.47, 0.19, 0.63]
                ax.imshow(rgba, interpolation="nearest")
                areas = row["areas"]
                ax.contour(areas == 1, levels=[0.5], colors="white", linewidths=0.55)
                ax.contour(
                    (areas == 1) | (areas == 2),
                    levels=[0.5],
                    colors="#f8db8b",
                    linewidths=0.5,
                )
                selected = areas == 1
                rate = (mask & selected).sum() / selected.sum()
                name += f" · play {rate:.1%}"
            elif column == 0:
                name += f" · view {index:02d}"
            ax.set_title(name, fontsize=8.5)
            ax.axis("off")
    handles = [
        Patch(color=c, label=name)
        for c, name in zip(
            colours, ("Edited pixels", "A3 nominal net and post"), strict=True
        )
    ]
    plot.legend(handles=handles, loc="lower center", ncol=2, fontsize=9, frameon=False)
    target = directory / "floor-apron-comparison.jpg"
    plot.savefig(target, dpi=98, pil_kwargs={"quality": 86, "optimize": True})
    plt.close(plot)
    return target


def analyze(path: Path, plan_sha: str, receipt_sha: str) -> None:
    plan, base, base_path = open_plan(path, plan_sha)
    from composite import srgb_to_linear
    from frozen_views import IMAGE_SIZE, decode_jpeg
    from qa_anchors import LUMINANCE, FitSettings

    directory = path.parent / "qa"
    receipt_path = directory / "irradiance-receipt.json"
    check_file(receipt_path, receipt_sha)
    receipt = read_json(receipt_path, RENDER)
    if receipt["a2_calibration"] != plan["a2_calibration"]:
        raise ValueError("A3 must be scored with the declared A2 calibration")
    a2_path = checked_path(plan["a2_plan"])
    a2 = read_json(a2_path, A2_PLAN_SCHEMA)
    prior_summary = read_json(
        RUN / "a2/qa-comparison.json", "tennis_s1_floor_irradiance_qa_v1"
    )
    prior_coverage = read_json(
        RUN / "floor-coverage-evidence.json", "tennis_s1_floor_coverage_diagnosis_v1"
    )
    ratio_path = checked_path(a2["a1_diagnosis"])
    ratio = read_json(ratio_path, "tennis_s1_floor_ratio_qa_diagnosis_v1")
    if prior_summary["plan_sha256"] != sha256(a2_path) or prior_summary[
        "a1_diagnosis_sha256"
    ] != sha256(ratio_path):
        raise ValueError("A1/A2 QA changed since the coverage analysis")
    reports = {}
    for name, report_path, expected in (
        ("a1", ratio_path.with_name("geometry-qa.json"), ratio["geometry_qa_sha256"]),
        ("a2", a2_path.parent / "qa/geometry-qa.json", prior_summary["report_sha256"]),
    ):
        check_file(report_path, expected)
        reports[name] = read_json(report_path, QA_SCHEMA)
        reports[name]["by_id"] = {
            row["base_sample_id"]: row for row in reports[name]["views"]
        }
    anchor_path = checked_path(base["anchors"])
    anchors = json.loads(anchor_path.read_bytes())
    settings = FitSettings(**anchors["fit_settings"])
    by_id = {row["base_sample_id"]: row for row in anchors["views"]}
    freeze_cameras = Path(base["config"]["scene"]) / "cameras/calibration.json"
    frozen_scene = read_json(
        freeze_cameras.parents[1] / "scene-manifest.json", "court_weather_sun_scene_v1"
    )
    check_file(freeze_cameras, frozen_scene["files"]["cameras/calibration.json"])
    cameras = {
        row["base_sample_id"]: row
        for row in read_json(freeze_cameras, "court_weather_sun_cameras_v1")["cameras"]
    }
    receiver = read_json(
        checked_path(base["shadow"]["receiver_plan"]), "tennis_s1_shadow_receivers_v1"
    )
    a1_render, _ = completed(base_path.parent, "qa", base)
    a2_render = read_json(checked_path(plan["a2_calibration"]), A2_RENDER)
    representatives = prior_coverage["representative_views"]
    examples, gains, records = [], [], []
    contexts: dict[str, list] = defaultdict(list)
    a3_masks = {}
    for index, (record, a0, reasons, areas, gain, indices, samples) in enumerate(
        views(directory, base, receipt), 1
    ):
        key = record["base_sample_id"]
        name = f"{key}--{record['light_id']}.npz"
        mask = reasons == EDITED
        visibility = floor_visibility(areas.shape, indices, samples)
        a0_luma = srgb_to_linear(a0.astype(np.float32) / 255) @ LUMINANCE
        a3_masks[key] = (a0_luma, mask, visibility)
        record["areas"] = {
            name: {
                "pixels": int((areas == i).sum()),
                "edited": int((mask & (areas == i)).sum()),
            }
            for i, name in enumerate(("play", "apron"), start=1)
        }
        gains.append(gain)
        records.append(record)
        want_example = any(index == chosen for chosen, _ in representatives)
        a1_view = reports["a1"]["by_id"][key]
        a2_view = reports["a2"]["by_id"][key]
        if want_example or a1_view["geometry"]["vendor_missing"]:
            relative = f"render/{name}"
            a1_path = base_path.parent / "qa" / relative
            check_file(a1_path, a1_render["output_files"][relative])
            with np.load(a1_path, allow_pickle=False) as raw:
                tags = floor_depth_regions(
                    raw["points_nht"],
                    raw["support"],
                    raw["shadow_coverage"],
                    cameras[key],
                    receiver,
                )
                a1_mask = (tags == EDITED) & (
                    (raw["no_edit_pbr"] @ LUMA) >= PBR_LUMINANCE_FLOOR
                )
                a1_visibility = np.where(
                    raw["support"] & raw["shadow_coverage"],
                    raw["shadow_visibility"],
                    np.nan,
                )
            if (
                a1_mask.sum()
                != prior_summary["views"][index - 1]["a1"]["region_counts"]["edited"]
            ):
                raise ValueError(
                    "The reconstructed A1 edit mask differs from the frozen count"
                )
            contexts["a1"].extend(
                report_boundaries(
                    a0_luma,
                    by_id[key],
                    a1_view,
                    settings,
                    a1_mask,
                    a1_visibility,
                    index,
                    keep_paired=False,
                )
            )
        with (
            np.load(
                checked_path(a2_render["receivers"][key]), allow_pickle=False
            ) as inputs,
            np.load(checked_path(a2_render["views"][name]), allow_pickle=False) as raw,
        ):
            _, a2_tags, _ = apply_floor_irradiance(a0, inputs["regions"], raw)
        a2_mask = a2_tags == EDITED
        if (
            a2_mask.sum()
            != prior_summary["views"][index - 1]["a2"]["region_counts"]["edited"]
        ):
            raise ValueError(
                "The reconstructed A2 edit mask differs from the frozen count"
            )
        contexts["a2"].extend(
            report_boundaries(
                a0_luma,
                by_id[key],
                a2_view,
                settings,
                a2_mask,
                visibility,
                index,
                keep_paired=True,
            )
        )
        if want_example:
            examples.append(
                {
                    "index": index,
                    "a0": a0,
                    "masks": (a1_mask, a2_mask, mask),
                    "areas": areas,
                    "occluders": (reasons == REGIONS.index("nominal_net"))
                    | (reasons == REGIONS.index("nominal_post")),
                    "a3": decode_jpeg(
                        (directory / "edited" / f"{key}.jpg").read_bytes(), IMAGE_SIZE
                    ),
                }
            )
    report_path = directory / "geometry-qa.json"
    report = score(directory / "edited", base, anchor_path, report_path)
    if any(
        report[field] != reports[earlier][field]
        for earlier in ("a1", "a2")
        for field in (
            "geometry_rule",
            "thresholds",
            "anchors_sha256",
            "view_manifest_sha256",
        )
    ):
        raise ValueError("A3 QA differs from the frozen A1 and A2 QA contract")
    for index, row in enumerate(report["views"], 1):
        key = row["base_sample_id"]
        if row["geometry"]["vendor_missing"]:
            a0_luma, mask, visibility = a3_masks[key]
            contexts["a3"].extend(
                report_boundaries(
                    a0_luma,
                    by_id[key],
                    row,
                    settings,
                    mask,
                    visibility,
                    index,
                    keep_paired=False,
                )
            )
    del a3_masks
    if any(
        sum(row["missing"] for row in contexts[label])
        != data["geometry"]["vendor_missing"]
        for label, data in {**reports, "a3": report}.items()
    ):
        raise ValueError(
            "A1–A3 boundary analysis must cover every reported missing anchor"
        )
    figure = render_comparison(directory, examples, representatives)
    by_area = {
        label: {
            region: {
                k: prior_coverage["statistics"][label][region][k]
                for k in ("pixels", "edited")
            }
            for region in ("play", "apron")
        }
        for label in ("a1", "a2")
    }
    by_area["a3"] = {
        region: {
            k: sum(r["areas"][region][k] for r in records) for k in ("pixels", "edited")
        }
        for region in ("play", "apron")
    }
    a3_gains = np.concatenate(gains)
    summary = {
        "schema": SUMMARY,
        "plan_sha256": plan_sha,
        "inputs": {
            "a3_irradiance_receipt": receipt_sha,
            "a1_qa": ratio["geometry_qa_sha256"],
            "a2_qa": prior_summary["report_sha256"],
            "anchors": report["anchors_sha256"],
        },
        "report_sha256": sha256(report_path),
        "views": records,
        "figure": {"file": figure.name, "sha256": sha256(figure)},
        "geometry_rule": report["geometry_rule"],
        "thresholds": report["thresholds"],
        "methods": {
            label: {
                "passed": q["passed"],
                "geometry": q["geometry"],
                "areas": by_area[label],
                "gain_p5_p50_p95": (
                    prior_summary[label]["gain_p5_p50_p95"]
                    if label != "a3"
                    else np.percentile(a3_gains, [5, 50, 95]).tolist()
                    if a3_gains.size
                    else None
                ),
                "missing_boundary_counts": counts(
                    [line for line in contexts[label] if line["missing"]]
                ),
                "missing_boundaries": [
                    line for line in contexts[label] if line["missing"]
                ],
            }
            for label, q in {**reports, "a3": report}.items()
        },
        "a2_paired_boundary_counts": counts(
            [line for line in contexts["a2"] if not line["missing"]]
        ),
    }
    write_json(directory / "diagnosis.json", summary)
    if report["passed"]:
        validate_score(directory, a2, base, report)
        write_json(
            directory / "qa-pass.json",
            {
                "schema": PASS,
                "rule": RULE,
                "passed": True,
                "plan_sha256": plan_sha,
                "irradiance_receipt_sha256": receipt_sha,
                "report_sha256": sha256(report_path),
            },
        )
    print(
        json.dumps(
            {
                k: {
                    field: data[field]
                    for field in ("passed", "areas", "missing_boundary_counts")
                }
                for k, data in summary["methods"].items()
            },
            allow_nan=False,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--receipt-sha256", required=True)
    args = parser.parse_args()
    analyze(args.plan.resolve(), args.plan_sha256, args.receipt_sha256)


if __name__ == "__main__":
    main()
