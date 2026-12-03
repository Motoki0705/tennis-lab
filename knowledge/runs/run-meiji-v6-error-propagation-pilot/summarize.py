"""Join the C14 reference and pilot sensitivity for the tolerance discussion."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import median
from typing import Any

from pilot import REFERENCE, RUN, Condition, _control_gate

MODES = ("gt", "hybrid", "auto")
BOUNDARIES = ("oracle_clip", "observed")
CellIndex = dict[str, dict[str, dict[str, Any]]]
SHIFT_FIELDS = (
    "max_abs_value", "max_abs_bounds", "max_abs_denominator", "paired_values",
    "available_delta_pp", "reference_cells", "changed_estimate_kind", "lost_keys", "gained_keys",
)
GEOMETRY_FIELDS = (
    "geometry.contact_height_m", "geometry.incoming_speed_mps", "geometry.outgoing_speed_mps",
    "net_crossings.z_center_m", "net_crossings.net_clearance_bottom_m", "net_crossings.time_s",
    "geometry.landing_depth_m", "geometry.landing_course", "geometry.landing_lane",
    "shots.player", "shots.pair",
)
DECISION_GROUPS = (
    (
        "ポイントの結果",
        "試合経過の表示では、点数の許容誤差を1点、勝者の必要 coverage を95%、採点できた勝者の誤確定率上限を1%とする案。"
        "V5→V6 の Auto 点数は最大3点動き、予備の観測境界でも B1 の5 px で2点、B5 の欠測1%で最大8点動いた。"
        "勝者1件の誤りが後続のスコアを変えるため、算出可能なセルの割合に加え点単位の採点を使う。"
        "E 軸は全条件で勝者確定0点。誤確定率を見積もるには、確定できる条件と採点件数の確保が必要になる。",
        {
            "point.played_count": "ポイント数",
            "point.win_rate": "ポイント勝率",
            "point.terminal_cause_count": "終了原因別ポイント数",
            "point.forced_error_count": "フォーストエラー数",
            "point.unforced_error_count": "アンフォーストエラー数",
            "shot.unreturned_point_count": "返球されなかったポイント数",
        },
    ),
    (
        "ショット・打点",
        "練習中の打球量の傾向を見る用途では、打球数の差を5打/セルまでとする案。"
        "C14 の GT の版間差は最大3打、Auto は13打。予備の B1 5 px では8打、E4 ±1フレームでは10〜12打動いた。"
        "打種構成とラリー打数は Auto の参照値が得られる母集団を確かめ、打点の連続量は別途採点する。",
        {
            "shot.count": "打球数",
            "shot.type_share": "打種構成比",
            "shot.terminal_error_rate": "終端ショットのエラー率",
            "rally.completed_shot_count": "ラリーの完了打数",
            "rally.contact_count": "ラリーの接触数",
        },
    ),
    (
        "着地・コース",
        "コース別傾向を表示する用途では、着地幾何のアウト率について分母20以上のセルで5 pp を比べる案。"
        "1件が5 pp に相当し、GT の V5→V6 差は1.28 pp。着地条件別の勝率では最大11.90 pp だった。"
        "Auto のコース別指標には比較できる値がなく、B5 の欠測1%でも着地深さの得られた打球が192/363から114/361へ減った。"
        "まず着地の観測支持と独立のイン・アウト採点をそろえ、表示可能なセルに必要な coverage を検討する。",
        {
            "conditional.landing_geometry_out_rate": "着地別の幾何アウト率",
            "conditional.landing_out_rate": "着地別のアウト率",
            "conditional.landing_point_win_rate": "着地別のポイント勝率",
            "conditional.point_win_rate": "条件別のポイント勝率",
            "conditional.shot_error_rate": "条件別のショットエラー率",
        },
    ),
    (
        "サービス・リターン・スコアの比率",
        "コーチングで傾向を比較する比率では、確定した分母が20以上のセルで10 pp を比べる案。"
        "GT の版間差はサービス時勝率で最大6.67 pp、ゲームポイント獲得率で最大8.33 pp。"
        "B5 の欠測1%で算出可能なセルが変わった。得点後のスコアは B 軸で各条件0〜1点、E 軸で0点しか確定しなかった。"
        "スコアの掲示に使う場合はスコアと勝者を独立に照合してから数値の許容範囲を検討する。",
        {
            "serve.ace_count": "サービスエース数",
            "serve.ace_rate": "サービスエース率",
            "serve.double_fault_count": "ダブルフォールト数",
            "serve.double_fault_rate": "ダブルフォールト率",
            "serve.first_in_rate": "第1サービス成功率",
            "serve.first_point_win_rate": "第1サービス時のポイント勝率",
            "serve.point_win_rate": "サービス時のポイント勝率",
            "serve.second_point_win_rate": "第2サービス時のポイント勝率",
            "return.in_play_rate": "リターン成功率",
            "return.point_win_rate": "リターン時のポイント勝率",
            "game.service_win_rate": "サービスゲーム勝率",
            "game.return_win_rate": "リターンゲーム勝率",
            "score.break_point_conversion_rate": "ブレークポイント獲得率",
            "score.break_point_saved_rate": "ブレークポイントセーブ率",
            "score.game_point_conversion_rate": "ゲームポイント獲得率",
            "score.match_point_conversion_rate": "マッチポイント獲得率",
        },
    ),
)


def compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def value_range(values: list[float]) -> list[float] | None:
    return [min(values), max(values)] if values else None


def v6_reference(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    oracle = json.loads(path.read_bytes())["oracle"]
    metrics = {**oracle["metrics"], **oracle["diagnostic_metrics"]}
    indexed: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for metric, row in (
        *((name, row) for name, group in metrics.items() for row in group["cells"]),
        *((row["metric_id"], row) for row in oracle["non_common_cells"]),
    ):
        for mode, record in row["cells"].items():
            indexed[metric][mode].append({
                **record,
                "label": row["subject_id"] if row["subject_type"] == "team" and not row["filters"] else None,
            })
    result = {}
    for name, modes in indexed.items():
        result[name] = {}
        for mode, values in modes.items():
            kinds = Counter(cell["estimate_kind"] for cell in values)
            result[name][mode] = {
                "value_range": value_range([cell["value"] for cell in values if cell["value"] is not None]),
                "denominator_range": value_range([cell["denominator"] for cell in values]),
                "team_values": {
                    row["label"]: {
                        key: row[key] for key in ("value", "lower_bound", "upper_bound", "denominator")
                    }
                    for row in values if row["label"] is not None
                },
                "available_cells": len(values) - kinds["unavailable"],
                "cells": len(values),
                "available_pct": round(100 * (1 - kinds["unavailable"] / len(values)), 3),
                "estimate_kinds": dict(kinds),
                "bound_range": value_range([
                    cell[field] for cell in values if cell["value"] is None
                    for field in ("lower_bound", "upper_bound") if cell[field] is not None
                ]),
            }
    return metrics, result


def release_changes() -> dict[str, Any]:
    values: dict[tuple[str, str], list[float]] = defaultdict(list)
    denominators: dict[tuple[str, str], list[float]] = defaultdict(list)
    for mode in MODES:
        for path in sorted(REFERENCE.glob(f"v5-v6-{mode}-*.csv")):
            with path.open(newline="") as file:
                for row in csv.DictReader(file):
                    key = (row["metric"], mode)
                    if row["delta.value"]:
                        values[key].append(float(row["delta.value"]))
                    if row["delta.denominator"]:
                        denominators[key].append(float(row["delta.denominator"]))
    result: dict[str, dict[str, Any]] = defaultdict(dict)
    with (REFERENCE / "v5-v6-by-metric.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            mode, metric = row["mode"], row["metric"]
            key = (metric, mode)
            counts = {
                version: {
                    "available_cells": int(row[f"{version}.cells"]) - int(row[f"{version}.unavailable"]),
                    "cells": int(row[f"{version}.cells"]),
                }
                for version in ("v5", "v6")
            }
            before, after = counts["v5"], counts["v6"]
            result[metric][mode] = {
                "value_delta_range": value_range(values[key]),
                "paired_values": len(values[key]),
                "denominator_delta_range": value_range(denominators[key]),
                "available_counts": counts,
                "available_delta_pp": round(100 * (
                    after["available_cells"] / after["cells"] - before["available_cells"] / before["cells"]
                ), 3) if before["cells"] and after["cells"] else None,
                "changed_cells": int(row["changed_cells_excluding_reasons"]),
            }
    return result


def cell_shifts(
    base: dict[str, dict[str, Any]], changed: dict[str, dict[str, Any]], scale: int,
) -> dict[str, Any]:
    fixed = base.keys()
    all_keys = fixed | changed.keys()
    supports = Counter()
    max_shift: dict[str, float] = {}
    for key in all_keys:
        left, right = base.get(key, {}).get("value", {}), changed.get(key, {}).get("value", {})
        supports["reference_available"] += left.get("estimate_kind") not in (None, "unavailable")
        supports["condition_available_on_reference_keys"] += (
            key in fixed and right.get("estimate_kind") not in (None, "unavailable")
        )
        supports["changed_estimate_kind"] += left.get("estimate_kind") != right.get("estimate_kind")
        for field in ("value", "denominator", "lower_bound", "upper_bound"):
            a, b = left.get(field), right.get(field)
            if a is not None and b is not None:
                supports[f"paired_{field}"] += 1
                difference = abs(a - b) * (1 if field == "denominator" else scale)
                max_shift[field] = max(max_shift.get(field, 0.0), difference)
    return {
        "max_abs_value": max_shift.get("value"),
        "max_abs_bounds": max(
            (max_shift[k] for k in ("lower_bound", "upper_bound") if k in max_shift),
            default=None,
        ),
        "max_abs_denominator": max_shift.get("denominator"),
        "paired_values": supports["paired_value"],
        "available_delta_pp": (
            100 * (supports["condition_available_on_reference_keys"] - supports["reference_available"]) / len(fixed)
            if fixed else None
        ),
        "reference_cells": len(fixed),
        "changed_estimate_kind": supports["changed_estimate_kind"],
        "lost_keys": len(fixed - changed.keys()),
        "gained_keys": len(changed.keys() - fixed),
    }


def combine_pairs(
    base_and_changed: list[tuple[CellIndex, CellIndex]], kinds: dict[str, int],
) -> dict[str, Any]:
    result = {}
    for metric, scale in kinds.items():
        shifts = [cell_shifts(left[metric], right[metric], scale) for left, right in base_and_changed]
        result[metric] = {
            field: value_range([round(item[field], 5) for item in shifts if item[field] is not None])
            for field in SHIFT_FIELDS
        }
    return result


def _case_index(out: Path, case: Condition) -> dict[str, CellIndex]:
    document, _ = _read_case(out, case)
    return document["indexes"]


def _read_case(out: Path, case: Condition) -> tuple[dict[str, Any], str]:
    raw = (out / f"{case.label}.json").read_bytes()
    document = json.loads(raw)
    if Condition(**document["condition"]) != case:
        raise ValueError(f"Pilot result differs from its registered case: {case.label}")
    return document, sha256(raw).hexdigest()


def _median(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [row[field] for row in rows if row.get(field) is not None]
    return round(median(values), 5) if values else None


def condition_receipts(out: Path, destination: Path) -> None:
    plan = json.loads((RUN / "conditions.json").read_bytes())
    cases = [
        Condition(axis, 0, seed)
        for axis in ("B-control", "E-control")
        for seed in plan["control_seeds"]
    ]
    cases.extend(
        Condition(axis, strength, seed)
        for axis, strengths in plan["levels"].items()
        for strength in strengths
        for seed in plan["intervention_seeds"]
    )
    results = []
    for case in cases:
        doc, raw_digest = _read_case(out, case)
        rows = list(doc["diagnostic_by_clip"].values())
        trajectories = [row["ball_3d"] for row in rows if "ball_3d" in row]
        contacts = {
            kind: {
                field: sum(row["contact_evaluation"][kind][field] for row in rows)
                for field in (
                    "tp", "fp", "fn", "fn_outside_detector_coverage",
                    "prediction_outside_reference_coverage",
                )
            }
            for kind in ("shot", "bounce", "net")
        }
        tp, fp, fn = (sum(counts[name] for counts in contacts.values()) for name in ("tp", "fp", "fn"))
        result = {
            "axis": case.axis,
            "strength": case.strength,
            "seed": case.seed,
            "clips": len(rows),
            "condition_sha256": doc["condition_sha256"],
            "raw_result_sha256": raw_digest,
            "seconds": round(doc["seconds"], 3),
            **{
                field: sum(row[field] for row in rows) if field in rows[0] else None
                for field in (
                    "native_pixels", "removed_by_condition", "outside_image", "remaining_pixels",
                    "source_contacts", "edited", "ineligible", "collisions", "eligible_contacts",
                )
            },
            "pixel_error_clip_p90_median_fhd_px": _median(rows, "pixel_error_p90_fhd_px"),
            "reprojection_clip_p90_median_px": _median(rows, "reprojection_p90_px"),
            "position_error_clip_p90_median_m": _median(trajectories, "position_p90_m"),
            "original_3d_valid": sum(row["original_valid"] for row in trajectories) if trajectories else None,
            "edited_3d_valid": sum(row["edited_valid"] for row in trajectories) if trajectories else None,
            "lost_3d_frames": sum(row["lost"] for row in trajectories) if trajectories else None,
            "shift_clip_p90_median_ms": _median(rows, "ms_shift_p90"),
            "event_f1_at_2_frames": round(2 * tp / (2 * tp + fp + fn), 5) if tp or fp or fn else None,
            "event_counts_by_kind": compact(contacts),
        }
        for boundary, report in doc["reports"].items():
            availability = report["coverage"]
            result.update({
                f"{boundary}.points": report["points"],
                f"{boundary}.resolved_winner_teams": report["resolved_winners"],
                f"{boundary}.scores_after_available": availability["points.score_after_json"]["available"],
                f"{boundary}.snapshots": report["statistic_rows"],
                f"{boundary}.geometry_availability": compact({
                    field: [availability[field]["available"], availability[field]["total"]]
                    for field in GEOMETRY_FIELDS
                }),
            })
        results.append(result)
    with destination.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


def pilot_changes(
    out: Path, kinds: dict[str, int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    plan = json.loads((RUN / "conditions.json").read_bytes())
    noise: dict[str, dict[str, Any]] = defaultdict(dict)
    effects: dict[str, dict[str, Any]] = defaultdict(dict)
    controls = {}
    for control in ("B-control", "E-control"):
        samples = [_case_index(out, Condition(control, 0, seed)) for seed in plan["control_seeds"]]
        controls[control] = samples[0]
        for boundary in BOUNDARIES:
            compare = [(a[boundary], b[boundary]) for a, b in combinations(samples, 2)]
            for metric, entries in combine_pairs(compare, kinds).items():
                noise[metric][f"{control}/{boundary}"] = entries
    for axis, strengths in plan["levels"].items():
        for strength in strengths:
            conditions = [Condition(axis, strength, seed) for seed in plan["intervention_seeds"]]
            cases = [_case_index(out, case) for case in conditions]
            control = controls[conditions[0].control]
            for boundary in BOUNDARIES:
                paired = [(control[boundary], case[boundary]) for case in cases]
                effects_by_seed = combine_pairs(paired, kinds)
                seed_spread = combine_pairs([(a[boundary], b[boundary]) for a, b in combinations(cases, 2)], kinds)
                for metric, entries in effects_by_seed.items():
                    entries["seed_spread_value"] = seed_spread[metric]["max_abs_value"]
                    effects[metric][f"{axis} {strength:g}/{boundary}"] = entries
    return noise, effects


def display_number(value: float | None, *, signed: bool = False) -> str:
    if value is None:
        return "—"
    value = round(value, 2) or 0.0
    return f"{value:+.2f}".rstrip("0").rstrip(".") if signed and value else f"{value:g}"


def display_range(values: list[float] | None, scale: int = 1, *, signed: bool = False) -> str:
    if not values:
        return "—"
    return "〜".join(dict.fromkeys(display_number(value * scale, signed=signed) for value in values))


def reference_text(record: dict[str, Any], scale: int) -> str:
    if not record:
        return "—"
    suffix = "%" if scale == 100 else ""
    values = record["value_range"]
    bounds = record["bound_range"]
    detail = []
    if values:
        detail.append(display_range(values, scale) + suffix)
    for label, team in sorted(record["team_values"].items()):
        if team["value"] is not None:
            detail.append(f"{label} {display_number(team['value'] * scale)}{suffix}")
        elif team["lower_bound"] is not None and team["upper_bound"] is not None:
            detail.append(f"{label} 区間 {display_range([team['lower_bound'], team['upper_bound']], scale)}{suffix}")
    if bounds and not any("区間" in item for item in detail):
        detail.append("区間の範囲 " + display_range(bounds, scale) + suffix)
    return (
        " · ".join(detail or ["—"]) + f"<br>分母 {display_range(record['denominator_range'])}"
        f"<br>{display_number(record['available_pct'])}% ({record['available_cells']}/{record['cells']})"
    )


def range_across(rows: list[dict[str, Any]], field: str) -> list[float] | None:
    return value_range([value for row in rows for value in row[field] or ()])


def write_decision_markdown(
    path: Path, metrics: dict[str, Any], reference: dict[str, Any], changes: dict[str, Any],
    noise: dict[str, Any], effects: dict[str, Any], kinds: dict[str, int],
) -> None:
    plan = json.loads((RUN / "conditions.json").read_bytes())
    names = [name for _, _, labels in DECISION_GROUPS for name in labels]
    if len(names) != len(metrics) or set(names) != metrics.keys():
        raise ValueError("The decision groups must include each C14 metric once")
    limits = ("許容誤差", "必要 coverage", "誤確定率の上限")
    headers = ("統計（Δ値の単位）", "V6 GT", "V6 Auto", "V5→V6 最大Δ値 / Δ可用率 pp",
               "seed 間の最大Δ値", "軸ごとの低 → 高（Δ可用率 pp / 最大Δ値）", *limits)
    lines = [
        "# 統計品質の確認材料", "", "<!-- summarize.py が生成 -->", "",
        "- V6 と V5→V6 は C14 の69本。Auto のチーム別ポイント勝率は分母0で、上下限は0〜100%。",
        "- 分母と値はセルの範囲、A/B は非層別チームの値。可用率は区間だけが得られたセルも含む。率の値は %、率の差は pp。",
        "- 予備測定は開発58本で B/E 各対照との差。両境界・両 seed を合わせた可用率差の範囲と、同じセルの値の最大絶対差を示す。",
        "- `—` は比較できる値なし。無介入の比較可能な値は seed 間の差0。右の3欄は合意時に記入する。",
        "- E 軸の全15条件で勝者・終了原因を確定した点は0。これらの誤確定率は分母0で未定義。",
        "", "低 → 高の水準は B1 5→20 px、B2 1→10%、B4 0.05→0.25 m、B5 1→10%、"
        "E1 10→30%、E2 10→30%、E4 ±1→±5フレーム。", "",
        "境界・seed 別の値、上下限や分母の変化は[機械用 CSV](decision-material.csv)、"
        "勝者・終了原因の追加採点は[条件別 CSV](misconfirmation.csv)を参照。", "",
    ]
    for heading, proposal, labels in DECISION_GROUPS:
        lines.extend([f"## {heading}", "", f"**合意前の案**　{proposal}", "",
                      "| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"])
        for name, label in labels.items():
            scale = kinds[name]
            unit = "pp" if scale == 100 else "打/点" if name.startswith("rally.") else metrics[name]["unit"]
            unit = {"point": "点", "shot_attempt": "打"}.get(unit, unit)
            current, past = reference.get(name, {}), changes.get(name, {})
            release = []
            for mode in MODES:
                row = past.get(mode, {})
                values = row.get("value_delta_range")
                shift = display_number(max(map(abs, values)) * scale if values else None)
                available = display_number(row.get("available_delta_pp"), signed=True)
                release.append(f"{'GT' if mode == 'gt' else mode.title()} {shift} / {available}")
            baseline = range_across(list(noise[name].values()), "max_abs_value")
            spread = range_across(list(effects[name].values()), "seed_spread_value")
            dose_cells = {}
            for axis, strengths in plan["levels"].items():
                doses = []
                for strength in strengths:
                    rows = [effects[name][f"{axis} {strength:g}/{boundary}"] for boundary in BOUNDARIES]
                    availability = display_range(range_across(rows, "available_delta_pp"), signed=True)
                    difference = range_across(rows, "max_abs_value")
                    doses.append(f"{availability} / {display_number(difference[-1] if difference else None)}")
                dose_cells[axis] = " → ".join(doses)
            dose_text = (
                f"全7軸 {next(iter(dose_cells.values()))}" if len(set(dose_cells.values())) == 1 else
                "<br>".join(f"{axis} {text}" for axis, text in dose_cells.items())
            )
            values = [
                f"{label}<br>`{name}`（{unit}）", reference_text(current.get("gt", {}), scale),
                reference_text(current.get("auto", {}), scale), "<br>".join(release),
                f"無介入 {display_number(baseline[-1] if baseline else None)}"
                f"<br>介入 {display_number(spread[-1] if spread else None)}", dose_text, "", "", "",
            ]
            lines.append("| " + " | ".join(values) + " |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    args = parser.parse_args()
    _control_gate(args.control)
    metrics, reference = v6_reference(args.control / "comparison.json")
    changes = release_changes()
    kinds = {name: 100 if spec["value_kind"] == "rate" else 1 for name, spec in metrics.items()}
    if len(metrics) != 32:
        raise ValueError("Expected the full C14 metric catalogue")
    noise, effects = pilot_changes(args.pilot, kinds)
    with args.out.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow((
            "統計", "比較差の単位", "V6参照値・分母・算出可能率", "C14 V5→V6差（率の値は比率）",
            "無介入seedの揺らぎ", "予備測定の変化", "許容誤差", "必要coverage", "誤確定率の上限",
        ))
        for name, spec in sorted(metrics.items()):
            current = {
                mode: {field: value for field, value in row.items() if field != "bound_range"}
                for mode, row in reference.get(name, {}).items()
            }
            previous = changes.get(name, {})
            unit = "pp" if kinds[name] == 100 else "打/point" if name.startswith("rally.") else spec["unit"]
            writer.writerow((
                name, unit,
                compact(current), compact(previous),
                compact({key: [row[field] for field in SHIFT_FIELDS] for key, row in noise[name].items()}),
                compact({
                    key: [row[field] for field in (*SHIFT_FIELDS, "seed_spread_value")]
                    for key, row in effects[name].items()
                }),
                "", "", "",
            ))
    if args.markdown_out is not None:
        write_decision_markdown(args.markdown_out, metrics, reference, changes, noise, effects, kinds)
    if args.cases_out is not None:
        condition_receipts(args.pilot, args.cases_out)


if __name__ == "__main__":
    main()
