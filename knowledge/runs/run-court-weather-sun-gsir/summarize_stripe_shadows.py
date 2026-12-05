"""Count v2 caster classes by intersection and draw the sixteen A3 missing points."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from make_request import write_json
from production_appearance import checked_path
from production_floor_apron import open_plan
from run_gsir import check_file, read_json, sha256
from trace_stripe_shadows import PLAN, RECEIPT

CATEGORIES = ("open", "tall", "perimeter", "net_post", "self_shadow", "floating")
COHORTS = {"a1_missing", "a3_missing", "a3_paired"}


def indices_for(actual: np.ndarray, requested: np.ndarray) -> np.ndarray:
    indices = np.searchsorted(actual, requested)
    if (indices >= len(actual)).any() or not np.array_equal(actual[indices], requested):
        raise ValueError("A saved crossing endpoint has no caster-trace result")
    return indices


def counts(classes: np.ndarray) -> dict[str, Any]:
    histogram = np.bincount(classes, minlength=len(CATEGORIES))
    table = dict(zip(CATEGORIES, histogram.tolist(), strict=True))
    real = table["tall"] + table["perimeter"] + table["net_post"]
    false = table["self_shadow"] + table["floating"]
    total = real + false
    return {
        "traced_endpoints": len(classes),
        "shadowed": total,
        "real": real,
        "false": false,
        "real_fraction": real / total if total else None,
        "false_fraction": false / total if total else None,
        "classes": table,
    }


def capture_stats(
    ids: np.ndarray, labels: np.ndarray, weights: np.ndarray
) -> dict[str, Any]:
    """Summarize each caster once per reported set, even if it covers many pixels."""
    result = {}
    for index, name in enumerate(CATEGORIES[1:], 1):
        chosen = labels == index
        unique, first = np.unique(ids[chosen], return_index=True)
        values = weights[chosen][first]
        if not len(values):
            continue
        if not np.isfinite(values).all() or (values < 0).any() or (values > 0.99).any():
            raise ValueError("Invalid photographed-view contribution")
        result[name] = {
            "distinct_gaussians": len(unique),
            "zero": int(np.count_nonzero(values == 0)),
            "quantiles_p5_p50_p95_max": np.percentile(
                values, [5, 50, 95, 100]
            ).tolist(),
        }
    return result


def load_trace(probe: Path, trace: Path) -> dict[str, np.ndarray]:
    with (
        np.load(probe, allow_pickle=False) as src,
        np.load(trace, allow_pickle=False) as dst,
    ):
        if not np.array_equal(src["pixels"], dst["pixels"]):
            raise ValueError("The traced endpoints changed identity")
        np.testing.assert_allclose(
            src["visibility"], dst["visibility"], atol=1e-6, rtol=0
        )
        payload = {
            name: dst[name]
            for name in (
                "pixels",
                "visibility",
                "caster",
                "class",
                "max_capture_contribution",
            )
        }
        payload["edited"] = src["edited"]
    hit, label = payload["caster"], payload["class"]
    if (
        not np.array_equal(hit >= 0, payload["visibility"] < 0.5)
        or not np.array_equal(hit >= 0, label > 0)
        or (label >= len(CATEGORIES)).any()
    ):
        raise ValueError("A shadow sample lacks a valid v2 caster label")
    return payload


def draw_missing(
    examples: list[dict[str, Any]],
    directory: Path,
    base: dict,
    plan: dict,
    *,
    a4_jpegs: Path | None = None,
) -> Path:
    from frozen_views import IMAGE_SIZE, FrozenViews, decode_jpeg
    from matplotlib import pyplot as plt
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Patch

    colours = ("#28ab73", "#377fb8", "#ba52a0", "#e86d27", "#e0a72b")
    legends = ("Tall", "Perimeter", "Net / post", "Floor self-shadow", "Floater")
    cmap = np.array(
        [(0, 0, 0, 0), *(to_rgba(colour, alpha=0.92) for colour in colours)]
    )
    manifest = checked_path(base["manifest"])
    frozen = FrozenViews.read(manifest.parent, base["manifest"]["sha256"])
    cameras = {row["base_sample_id"]: row for row in frozen.calibration()}
    if len(examples) != 16:
        raise ValueError("The figure requires all sixteen A3 missing points")
    panels = 4 if a4_jpegs is not None else 3
    plot, axes = plt.subplots(
        8, panels * 2, figsize=(11.5 * panels / 3, 12), squeeze=False
    )
    plot.subplots_adjust(
        left=0.02, right=0.98, top=0.965, bottom=0.06, hspace=0.26, wspace=0.085
    )
    for n, point in enumerate(examples):
        key = point["base_sample_id"]
        x0, y0, x1, y1 = point["window_xyxy"]
        crop = np.s_[y0:y1, x0:x1]
        a0 = decode_jpeg(frozen.a0(cameras[key])[0], IMAGE_SIZE)[crop]
        jpeg = Path(plan["a3_dir"]) / f"{key}.jpg"
        check_file(jpeg, point["a3_sha256"])
        a3 = decode_jpeg(jpeg.read_bytes(), IMAGE_SIZE)[crop]
        overlay = np.zeros(a0.shape[:2], dtype=np.uint8)
        y, x = np.divmod(point["pixels"], IMAGE_SIZE[0])
        overlay[y - y0, x - x0] = point["class"]
        label = point["physical_name"].replace("_", " ")
        title = f"{point['view_index']:02d} · {label}"
        columns = (
            [(a0, title), (a3, "A3"), (a3, "A3 caster class")]
            if a4_jpegs
            else [(a0, title), (a3, "A3"), (a3, "Caster class")]
        )
        if a4_jpegs is not None:
            a4_jpeg = a4_jpegs / f"{key}.jpg"
            check_file(a4_jpeg, point["a4_sha256"])
            status = "missing" if point["a4_missing"] else "matched"
            columns.append(
                (decode_jpeg(a4_jpeg.read_bytes(), IMAGE_SIZE)[crop], f"A4 · {status}")
            )
        for i, (image, caption) in enumerate(columns):
            ax = axes[n % 8, panels * (n // 8) + i]
            ax.imshow(image, interpolation="nearest")
            if i == 2:
                ax.imshow(cmap[overlay], interpolation="nearest")
            ax.set_title(caption, fontsize=8, pad=2)
            ax.axis("off")
    patches = [
        Patch(color=colour, label=name)
        for colour, name in zip(colours, legends, strict=True)
    ]
    plot.legend(
        handles=patches,
        loc="lower center",
        ncol=len(patches),
        frameon=False,
        fontsize=8.5,
    )
    name = (
        "a3-a4-missing-stripes.png"
        if a4_jpegs
        else "a3-missing-stripe-shadow-classes.png"
    )
    path = directory / name
    plot.savefig(path, dpi=106)
    plt.close(plot)
    return path


def summarize(path: Path, receipt_sha: str, output: Path) -> None:
    plan_sha = sha256(path)
    plan = read_json(path, PLAN)
    _, base, _ = open_plan(checked_path(plan["a3_plan"]), plan["a3_plan"]["sha256"])
    receipt_path = path.parent / "traced/receipt.json"
    check_file(receipt_path, receipt_sha)
    receipt = read_json(receipt_path, RECEIPT)
    if receipt["plan_sha256"] != plan_sha:
        raise ValueError("The completed GPU trace belongs to a different plan")
    metrics = json.loads(checked_path(receipt["metrics"]).read_bytes())
    if metrics["status"] != "completed" or tuple(metrics["classes"]) != CATEGORIES:
        raise ValueError("The completed trace must use the v2 caster classes")
    report = json.loads(checked_path(plan["qa_report"]).read_bytes())
    a3_sha = {row["base_sample_id"]: row["vendor_sha256"] for row in report["views"]}
    point_rows = []
    examples = []
    per_cohort: dict[str, list[dict[str, np.ndarray]]] = {key: [] for key in COHORTS}
    for row in plan["views"]:
        method, key = row["method"], row["base_sample_id"]
        trace = checked_path(receipt["outputs"][f"{method}--{key}.npz"])
        data = load_trace(checked_path(row["probe"]), trace)
        used: dict[str, list[np.ndarray]] = {}
        for point in row["points"]:
            cohort = f"{method}_{'missing' if point['missing'] else 'paired'}"
            indices = indices_for(
                data["pixels"], np.asarray(point["pixels"], dtype=np.int64)
            )
            used.setdefault(cohort, []).append(indices)
            labels, hits, weights = (
                data[key][indices]
                for key in ("class", "caster", "max_capture_contribution")
            )
            record = {k: v for k, v in point.items() if k != "pixels"}
            record.update(
                cohort=cohort,
                base_sample_id=key,
                light_id=row["light_id"],
                **counts(labels),
                edited_endpoints=counts(labels[data["edited"][indices]]),
                capture_maximum_by_class=capture_stats(hits, labels, weights),
            )
            point_rows.append(record)
            if cohort == "a3_missing":
                examples.append(
                    {
                        **record,
                        "pixels": data["pixels"][indices],
                        "class": labels,
                        "a3_sha256": a3_sha[key],
                    }
                )
        for cohort, index_sets in used.items():
            unique = np.unique(np.concatenate(index_sets))
            per_cohort[cohort].append(
                {name: value[unique] for name, value in data.items()}
            )
    totals = {}
    for cohort, rows in sorted(per_cohort.items()):
        merged = {name: np.concatenate([row[name] for row in rows]) for name in rows[0]}
        total = counts(merged["class"])
        total.update(
            intersections=sum(row["cohort"] == cohort for row in point_rows),
            intersections_with_shadow=sum(
                row["cohort"] == cohort and row["shadowed"] > 0 for row in point_rows
            ),
            edited_endpoints=counts(merged["class"][merged["edited"]]),
            capture_maximum_by_class=capture_stats(
                merged["caster"], merged["class"], merged["max_capture_contribution"]
            ),
        )
        totals[cohort] = total
    if (
        totals["a1_missing"]["intersections"] != 4
        or totals["a3_missing"]["intersections"] != 16
    ):
        raise ValueError("The report omits a previously scored missing point")
    if totals["a3_paired"]["intersections"] > plan["paired_total"]:
        raise ValueError("The matched trace count exceeds the scored A3 count")
    output.mkdir(parents=True, exist_ok=True)
    figure = draw_missing(examples, output, base, plan)
    write_json(
        output / "caster-summary.json",
        {
            "schema": "tennis_s1_stripe_shadow_caster_summary_v1",
            "plan_sha256": plan_sha,
            "receipt_sha256": receipt_sha,
            "a3_paired_intersections": plan["paired_total"],
            "totals": totals,
            "intersections": point_rows,
            "figure": {"file": figure.name, "sha256": sha256(figure)},
        },
    )
    print(json.dumps(totals, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    summarize(args.plan.resolve(), args.receipt_sha256, args.output.resolve())


if __name__ == "__main__":
    main()
