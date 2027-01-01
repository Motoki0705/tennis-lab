"""What decoded features cost the finished network, beside the lines of E037. CPU only.

python -m src.tasks.mono_scene_fm.compression.fixed_tables JOB --output DIRECTORY

``JOB`` has the results of ``fixed``. Views are averaged within their clip, and then the
clips. The differences are paired by clip, and their intervals draw the clips again, as in
E036. A positive difference is an error that has grown, or a gain that has shrunk. ``Q0``
once more stands beside the schemes, and has no part in any decision.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import load_json, save_json

from ..evaluation.common import over_rallies
from ..evaluation.compare import BOOTSTRAP_SEED, REPLICATES
from ..evaluation.metrics import Metrics
from ..evaluation.report import aggregate
from ..features.inputs import Row
from ..selfcorrect import summary as layout
from ..selfcorrect.cause_tables import VAL
from ..selfcorrect.job import SUMMARY
from ..selfcorrect.score import GEOMETRY_ONLY, REGISTERED, SHOWN
from .fixed import BASE, DEVICES, DRAWING, PROBES
from .fixed import VIEWS as FILE
from .probes import REGIONS, STILL, VIDEO

VIEWS, CLIPS = 44, 11
# The upper end of the interval may not be above these.
LINES = dict(ball_m=0.005, pelvis_m=0.005, mpjpe_mm=0.5)
LINE_OF_THE_GAIN = 0.004  # metres, of what a drawing improves from step 12 to 13
READ = DRAWING[-1] + 1
PLACES = ("ball_m", "pelvis_m")
# After a drawing was read, one step later, and at the end.
WHEN = (*(k for step in DRAWING for k in (step + 1, step + 2)), "end")
WORST = 5
TITLES = dict(ball_m="球", pelvis_m="骨盤", mpjpe_mm="MPJPE")
UNITS = dict(ball_m=("cm", 100, 2), pelvis_m=("cm", 100, 2), mpjpe_mm=("mm", 1, 3))
NAMES = dict(ball="球", hands="手元", background="背景")

Pick = Callable[[Row], Metrics]


def at(when: int | str) -> Pick:
    """The errors of the estimate of a step, or of the scene."""

    def pick(row: Row) -> Metrics:
        if when == "end":
            found: Metrics = row["metrics"]
            return found
        step = row["steps"][int(when) - 1]
        if step["step"] != when:
            raise ValueError(f"Expected step {when}, found {step['step']}")
        return dict(step["metrics"])

    return pick


def less(a: Metrics, b: Metrics, keys: Sequence[str] = PLACES) -> Metrics:
    """A view without such labels has no value here either."""
    found: Metrics = {}
    for key in keys:
        left, right = a[key], b[key]
        found[key] = None if left is None or right is None else left - right
    return found


def by_clip(rows: Sequence[Row], values: Sequence[Metrics]) -> Row:
    pairs = zip(rows, values, strict=True)
    found: Row = aggregate([dict(clip=r["clip"], metrics=v) for r, v in pairs])
    return found


class Made:
    """Both generations of every label, view by view in the same order."""

    def __init__(self, directory: Path, labels: Sequence[str]):
        self.rows: dict[tuple[str, bool], list[Row]] = {}
        for label in labels:
            for sampler in (REGISTERED, GEOMETRY_ONLY):
                rows = load_json(directory / label / sampler.name / VAL / FILE)
                self.rows[label, sampler.visual] = rows
        names = [[name_of(r) for r in rows] for rows in self.rows.values()]
        clips = {r["clip"] for r in self.rows[BASE, True]}
        if any(x != names[0] for x in names) or len(set(names[0])) != len(names[0]):
            raise ValueError("The generations have other views")
        if (len(names[0]), len(clips)) != (VIEWS, CLIPS):
            raise ValueError(f"Expected {VIEWS} views of {CLIPS} clips: {names[0]}")

    def errors(self, label: str, when: int | str = "end", visual: bool = True) -> Row:
        rows = self.rows[label, visual]
        return by_clip(rows, [at(when)(r) for r in rows])

    def gain_of_the_drawing(self, label: str) -> Row:
        """What the estimate of step 13 is better than that of step 12."""
        rows = self.rows[label, True]
        return by_clip(rows, [less(at(READ - 1)(r), at(READ)(r)) for r in rows])

    def gain_over_none(self, label: str, when: int | str) -> Row:
        """What the drawings make better than the same features without any."""
        rows, blind = (self.rows[label, visual] for visual in (True, False))
        pairs = zip(blind, rows, strict=True)
        return by_clip(rows, [less(at(when)(b), at(when)(r)) for b, r in pairs])

    def differences_by_step(self, label: str, visual: bool) -> Row:
        """Of every estimate on the way, paired by clip."""
        numbers = [step["step"] for step in self.rows[BASE, visual][0]["steps"]]
        return {
            str(k): over_rallies(
                *(self.errors(x, k, visual)["clips"] for x in (label, BASE))
            )
            for k in numbers
        }

    def worst(self, label: str, key: str) -> list[Row]:
        """The views with the largest growth of an error."""
        pairs = zip(self.rows[label, True], self.rows[BASE, True], strict=True)
        found = [
            dict(
                view=name_of(r),
                difference=less(r["metrics"], b["metrics"], [key])[key],
                stored=b["metrics"][key],
            )
            for r, b in pairs
        ]
        known = [x for x in found if x["difference"] is not None]
        return sorted(known, key=lambda x: -x["difference"])[:WORST]


def name_of(row: Row) -> str:
    return f"{row['clip']}-{row['camera']}"


def decided(differences: Row, lost: Row) -> Row:
    """By the lines of E037 alone. Without an interval there is no decision."""
    found = {
        **{f"error/{k}": (differences[k], line) for k, line in LINES.items()},
        **{f"gain/{k}": (lost[k], LINE_OF_THE_GAIN) for k in PLACES},
    }
    if any(
        cell["ci95"] is None or cell["rallies"] != CLIPS for cell, _ in found.values()
    ):
        raise ValueError("A line needs the interval over all clips")
    lines = {
        name: dict(high=cell["ci95"][1], line=line, passed=cell["ci95"][1] <= line)
        for name, (cell, line) in found.items()
    }
    return dict(lines=lines, passed=all(x["passed"] for x in lines.values()))


def flat(row: Row, before: str = "") -> Metrics:
    """The numbers of nested rows and lists, by their path."""
    found: Metrics = {}
    items = row.items() if isinstance(row, dict) else enumerate(row)
    for key, value in items:
        name = f"{before}{key}"
        if isinstance(value, (dict, list)):
            found |= flat(value, f"{name}/")
        else:
            found[name] = value
    return found


def means(probes: Sequence[Row], part: str, label: str) -> Metrics:
    """Over the views of a clip and then the clips. A region that a view does not have is
    left out of its mean."""
    rows = [p for p in probes if part in p]
    values = [flat(p[part][label]) for p in rows]
    every = sorted({key for v in values for key in v})
    found: Metrics = by_clip(rows, [{k: v.get(k) for k in every} for v in values])[
        "mean"
    ]
    return found


def of_changes(probes: Sequence[Row], label: str) -> Row:
    """The three drawings of a view count the same."""
    found, result = means(probes, "change", label), {}
    for region in REGIONS:
        rows = [p["change"][label][str(k)].get(region) for p in probes for k in DRAWING]
        known = [r for r in rows if r is not None]
        tokens = sum(r["tokens"] for r in known)
        cells: Row = dict(
            tokens=tokens,
            still=sum(r["still"] for r in known) / tokens if tokens else None,
        )
        for name in ("moved", "relative", "cosine"):
            values = [
                [found.get(f"{k}/{region}/{name}/{i}") for k in DRAWING] for i in (0, 1)
            ]
            cells[name] = [None if None in x else float(np.mean(x)) for x in values]
        result[region] = cells
    return result


def summarize(directory: Path) -> Row:
    summary = load_json(directory / SUMMARY)
    if "seconds" not in summary:
        raise ValueError(f"{directory}: the job has not finished")
    probes, labels = load_json(directory / PROBES), [*summary["generated"]]
    made = Made(directory, labels)
    rows = made.rows[BASE, True]
    if [p["view"] for p in probes] != [name_of(r) for r in rows]:
        raise ValueError("The probes have other views")
    stored = {when: made.gain_over_none(BASE, when) for when in WHEN}
    gain = made.gain_of_the_drawing(BASE)
    result: Row = {}
    for label in labels:
        its = made.errors(label)
        own = made.gain_of_the_drawing(label)
        over_none = {when: made.gain_over_none(label, when) for when in WHEN}
        result[label] = row = dict(
            errors={k: its["mean"][k] for k in SHOWN},
            gain_12_to_13=own["mean"],
            gain_over_none={str(k): v["mean"] for k, v in over_none.items()},
        )
        if label == BASE:
            continue
        differences = over_rallies(its["clips"], made.errors(BASE)["clips"])
        lost = over_rallies(gain["clips"], own["clips"])
        row |= dict(
            differences=differences,
            differences_by_step={
                sampler.name: made.differences_by_step(label, sampler.visual)
                for sampler in (REGISTERED, GEOMETRY_ONLY)
            },
            gain_12_to_13_lost=lost,
            gain_over_none_lost={
                str(k): over_rallies(stored[k]["clips"], v["clips"])
                for k, v in over_none.items()
            },
            lines=decided(differences, lost),
            worst={key: made.worst(label, key) for key in LINES},
        )
        if label in probes[0]["change"]:
            row["change"] = of_changes(probes, label)
            row["attention"] = means(probes, "attention", label)
    checks = dict(
        views=len(probes),
        # The bits of all estimates, by generation.
        earlier={k: same(probes, "earlier", k) for k in probes[0]["earlier"]},
        same_prediction=sum(
            p["earlier"][REGISTERED.name]["same_prediction"] for p in probes
        ),
        again={k: same(probes, "again", k) for k in probes[0]["again"]},
        probed=sum("attention" in p for p in probes),
        devices=load_json(directory / DEVICES),
    )
    return dict(
        job={
            k: summary[k] for k in ("commit", "job", "source_sha256", "gpu", "seconds")
        },
        summary_sha256=file_sha256(directory / SUMMARY),
        bootstrap=dict(replicates=REPLICATES, seed=BOOTSTRAP_SEED),
        lossless_same_bits=summary["lossless"],
        checks=checks,
        labels=result,
    )


def same(probes: Sequence[Row], part: str, sampler: str) -> Row:
    rows = [p[part][sampler] for p in probes]
    return dict(
        same_bits=sum(r["same_bits"] for r in rows),
        largest={
            k: max(r[k] for r in rows) for k in ("ball_m", "pelvis_m", "mpjpe_mm")
        },
    )


def grid(heads: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    found: list[str] = layout.grid(heads, rows)
    return found


def cell(value: Row, key: str) -> str:
    _, factor, digits = UNITS[key]
    low, high = (factor * x for x in value["ci95"])
    return (
        f"{factor * value['mean']:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"
    )


def plain(x: float | None, digits: int = 3) -> str:
    return "–" if x is None else f"{x:.{digits}f}"


def of_the_checks(result: Row) -> list[str]:
    checks = result["checks"]

    def bits(part: str) -> str:
        views = checks["views"]
        return "、".join(
            f"{k} {v['same_bits']}/{views}" for k, v in checks[part].items()
        )

    lossless = "、".join(result["lossless_same_bits"]) or "なし（流していない）"
    lines = [
        f"- 旧 C の保存済みの結果と、全部のステップの推定がビット一致: {bits('earlier')}。"
        f"予測のファイルとは {checks['same_prediction']}/{checks['views']}。",
        f"- Q0 をもう 1 回流した物とビット一致: {bits('again')}。",
        f"- 可逆でビット一致: {lossless}。",
    ]
    for name, r in checks["devices"].items():
        found = "ビット一致"
        if not r["same_bits"]:
            found = (
                f"違う値の割合 {r['different_numbers']:.2e}、"
                f"差は方式の誤差の {r['difference_over_loss']:.2e} 倍"
            )
        lines.append(f"- {name} を GPU と CPU で復号: {found}。")
    return [*lines, ""]


def of_the_lines(labels: Row, others: Sequence[str]) -> list[str]:
    heads = [
        f"{TITLES[k]} {UNITS[k][0]}（線 {UNITS[k][1] * v:+g}）"
        for k, v in LINES.items()
    ]
    line = f"（線 {100 * LINE_OF_THE_GAIN:+g}）"
    heads += [f"12→13 の改善の減り、{TITLES[k]} cm{line}" for k in PLACES]
    rows = [
        [
            name,
            *(cell(labels[name]["differences"][k], k) for k in LINES),
            *(cell(labels[name]["gain_12_to_13_lost"][k], k) for k in PLACES),
            "合格" if labels[name]["lines"]["passed"] else "不合格",
        ]
        for name in others
    ]
    return grid(["候補 − Q0", *heads, "全部"], rows)


def of_the_errors(labels: Row) -> list[str]:
    heads = ["", "球 m", "骨盤 m", "MPJPE mm", "12→13 の改善、球 cm", "骨盤 cm"]
    rows = [
        [
            name,
            *(plain(r["errors"][k], 3 if k in PLACES else 2) for k in LINES),
            *(plain(100 * r["gain_12_to_13"][k], 2) for k in PLACES),
        ]
        for name, r in labels.items()
    ]
    return grid(heads, rows)


def of_the_steps(labels: Row, others: Sequence[str], sampler: str) -> list[str]:
    found = [labels[name]["differences_by_step"][sampler] for name in others]
    heads = [f"{n}、{TITLES[k]} {UNITS[k][0]}" for n in others for k in LINES]
    rows = [
        [step, *(cell(its[step][k], k) for its in found for k in LINES)]
        for step in found[0]
    ]
    return grid(["ステップ", *heads], rows)


def of_the_drawings(labels: Row, others: Sequence[str], key: str) -> list[str]:
    rows = [
        [name, *(plain(100 * r["gain_over_none"][str(k)][key], 2) for k in WHEN)]
        for name, r in labels.items()
    ]
    for name in others:
        lost = labels[name]["gain_over_none_lost"]
        rows.append([f"{BASE} − {name}", *(cell(lost[str(k)][key], key) for k in WHEN)])
    return grid([TITLES[key], *("最後" if k == "end" else str(k) for k in WHEN)], rows)


def of_the_differences(labels: Row, probed: Sequence[str]) -> list[str]:
    heads = [
        "動いた大きさ、中央値",
        "相対誤差、中央値",
        "p95",
        "cos、中央値",
        "下 5%",
        "外した割合",
    ]
    rows = [
        [
            f"{name}、{NAMES[region]}",
            plain(r["moved"][0]),
            *(plain(v, 4) for v in r["relative"]),
            *(plain(v, 5) for v in r["cosine"]),
            plain(r["still"], 4),
        ]
        for name in probed
        for region, r in labels[name]["change"].items()
    ]
    return grid(["方式、領域", *heads], rows)


def of_the_attentions(found: Metrics, name: str) -> list[str]:
    # Of the last step, which has both. The keys are in the order of their names.
    mine = [k.split("/")[1:3] for k in found if k.startswith(f"{READ}/")]
    places = sorted({(k != VIDEO, k, layer) for k, layer in mine})
    rows = [
        [
            f"{'元の映像' if kind == VIDEO else '描き直し'}、{layer} 層",
            *(
                plain(mean_of_steps(found, kind, layer, way, token), 4)
                for way in ("whole", "alone")
                for token in ("ball", "players")
            ),
        ]
        for _, kind, layer in places
    ]
    return grid([name, "通し、球", "通し、選手", "層だけ、球", "層だけ、選手"], rows)


def of_the_worst(labels: Row, others: Sequence[str]) -> list[str]:
    rows = []
    for name in others:
        for key, views in labels[name]["worst"].items():
            unit, factor, _ = UNITS[key]
            shown = [
                f"{v['view'].removeprefix(f'{VAL}-')} {factor * v['difference']:+.2f}"
                for v in views
            ]
            rows.append([f"{name}、{TITLES[key]} {unit}", *shown])
    return grid(["方式、指標", *(str(i + 1) for i in range(WORST))], rows)


def markdown(result: Row) -> str:
    labels = result["labels"]
    others = [name for name in labels if name != BASE]
    probed = [name for name in others if "change" in labels[name]]
    lines = [
        "# 固定した旧 C で、特徴だけを符号化・復号した値に替えた時の差",
        "",
        "001 の val、11 クリップ・44 視点。[ ] は、クリップ単位の対応つき 95% 区間（1 万回）。"
        "正は、誤差が増えた、または改善が減った。",
        "",
        "## 照合",
        "",
        *of_the_checks(result),
        "## 採用の線",
        "",
        "区間の上端が線以下なら合格。",
        "",
        *of_the_lines(labels, others),
        "## 誤差",
        "",
        *of_the_errors(labels),
        "## 全部のステップの完成予測の差",
        "",
        "方式 − Q0。描き直した映像は 5・9・13 ステップ目が読む。",
        "",
        "### 登録の生成（4 ステップごとに描く）",
        "",
        *of_the_steps(labels, probed, REGISTERED.name),
        "### 描かない生成",
        "",
        *of_the_steps(labels, probed, GEOMETRY_ONLY.name),
        "## Visual ありが、なしより良い量 cm",
        "",
        "5・9・13 は読んだ直後、6・10・14 は次のステップ。",
        "",
        *(line for key in PLACES for line in of_the_drawings(labels, others, key)),
        "## 描き直しの差 F′−F",
        "",
        "F′ は Q0 の描き直しに固定。視点の中の値を、3 回の描き直しとクリップで平均。"
        f"「外した割合」は、描き直しで F の長さの {STILL:.0%} も動いていないトークンで、"
        "相対誤差と cos に入れない。",
        "",
        *of_the_differences(labels, probed),
        "## 注意の出力の差（相対 L2）",
        "",
        f"{result['checks']['probed']} 視点。ネットワークへの入力を Q0 の生成の途中に固定し、"
        "5・9・13 ステップ目を平均。「通し」は前の層の差も入り、「層だけ」はその層の問いを Q0 に固定。",
        "",
        *(x for n in probed for x in of_the_attentions(labels[n]["attention"], n)),
        "## 悪化の大きい視点",
        "",
        *of_the_worst(labels, probed),
    ]
    return "\n".join(lines)


def mean_of_steps(found: Metrics, kind: str, layer: str, way: str, token: str) -> float:
    values = [found[f"{k + 1}/{kind}/{layer}/{way}/{token}/all"] for k in DRAWING]
    return float(np.mean(values))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="a new directory")
    args = parser.parse_args()
    result = summarize(args.job)
    text = markdown(result)
    args.output.mkdir(parents=True)
    save_json(result, args.output / "fixed.json")
    (args.output / "fixed.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
