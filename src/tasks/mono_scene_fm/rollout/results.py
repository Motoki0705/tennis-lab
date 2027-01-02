"""The scores of ``evaluate`` brought together: which steps are drawn, and what it gives.

    results SCORES --output DIRECTORY

SCORES is what ``evaluate score`` has left. Of stage A (``steps``) it makes the choice by
the rule of ``choice``, and a table of all conditions. Of the other seeds it makes the same
table, without a choice. Stage B is in ``report``. CPU only.

Every mean is one of the views of a clip and then one of the clips. An interval draws the
clips again, the same ones for both sides of a difference.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import file_sha256, json_object
from src.utils.io import load_json, save_json

from ..allmatch.tables import over_clips
from ..evaluation.common import over_rallies
from ..evaluation.metrics import PRIMARY, Metrics
from ..evaluation.report import aggregate
from ..features.inputs import Row
from ..generate_dataset.dataset import publish
from ..selfcorrect.summary import ABSENT, grid, number, plain
from .choice import choose, gain, listed
from .choice import name as set_name
from .conditions import NONE, Condition, Drawn
from .evaluate import SCORES
from .generations import IDENTITY

# What the tables show: a title, the metric, its factor and its digits.
SHOWN = (
    ("球 cm", "ball_m", 100.0, 1),
    ("骨盤 cm", "pelvis_m", 100.0, 1),
    ("MPJPE mm", "mpjpe_mm", 1.0, 2),
)
BESIDE = (
    ("22関節の加速度誤差 mm/フレーム²", "smpl22_accel_mm", 1.0, 1),
    ("打球の前後の球の速度誤差 m/s", "velocity_mps/shot", 1.0, 2),
)
GB = 1e9


class Scored(NamedTuple):
    made_of: Row
    sets: dict[str, list[Row]]  # the views of each
    files: Row  # the SHA-256 of what has been read

    @property
    def conditions(self) -> dict[str, Condition]:
        return {
            name: Condition(**c | dict(drawn=tuple(c["drawn"])))
            for name, c in self.made_of["conditions"].items()
        }


def read_scores(directory: Path) -> Scored:
    place = directory / SCORES if (directory / SCORES).is_dir() else directory
    made_of = json_object((place / IDENTITY).read_bytes(), "identity")
    sets, files = {}, {IDENTITY: file_sha256(place / IDENTITY)}
    for part, names in made_of["views"].items():
        paths = [(place / part / n).with_suffix(".json") for n in names]
        sets[part] = [load_json(p) for p in paths]
        files |= {f"{part}/{p.name}": file_sha256(p) for p in paths}
    return Scored(made_of, sets, files)


def by_clip(views: Iterable[Row], measures: Iterable[Metrics]) -> dict[str, Metrics]:
    """The mean of the views of every clip."""
    pairs = zip(views, measures, strict=True)
    clips: dict[str, Metrics] = aggregate(
        [dict(clip=view["clip"], metrics=its) for view, its in pairs]
    )["clips"]
    return clips


def end_of(view: Row, name: str) -> Metrics:
    """All numbers of the last output of a condition."""
    found = view["ends"][name]
    if found["metrics"].keys() & found["contact"].keys():
        raise ValueError("Two measures of one name")
    whole: Metrics = found["metrics"] | found["contact"]
    return whole


def ends_of(views: Sequence[Row], name: str) -> dict[str, Metrics]:
    return by_clip(views, [end_of(v, name) for v in views])


def step_of(view: Row, name: str, step: int) -> Metrics:
    """The main errors of its estimate."""
    errors = view["nodes"][view["conditions"][name][step - 1]]["errors"]
    return {m: errors[m] for m in PRIMARY}


def cost_of(view: Row, name: str) -> Row:
    """As if the condition had been generated alone. Its video is read once, and without a
    drawing the original frames need not be on the GPU."""
    nodes = [view["nodes"][i] for i in view["conditions"][name]]
    record, drawings = view["record"], sum("redraw_seconds" in n for n in nodes)
    redraw = sum(n.get("redraw_seconds", 0.0) for n in nodes)
    steps = record["video_seconds"] + sum(n["step_seconds"] for n in nodes)
    peak = max(max(n["step_peak"], n.get("redraw_peak", 0)) for n in nodes)
    return dict(
        drawings=drawings,
        step_seconds=steps,
        redraw_seconds=redraw,
        peak_bytes=peak - (0 if drawings else record["film_bytes"]),
    )


def costs(views: Sequence[Row], name: str) -> Row:
    rows = [cost_of(v, name) for v in views]
    frames = sum(v["frames"] for v in views)
    (drawings,) = {r["drawings"] for r in rows}
    total = {k: sum(r[k] for r in rows) for k in ("step_seconds", "redraw_seconds")}
    return dict(
        drawings=drawings,
        seconds_per_view=sum(total.values()) / len(rows),
        ms_per_frame={k: 1000 * v / frames for k, v in total.items()},
        peak_gb=max(r["peak_bytes"] for r in rows) / GB,
    )


def better(control: dict[str, Metrics], other: dict[str, Metrics]) -> Row:
    """How much smaller the errors of ``other`` are, by metric."""
    found: Row = over_rallies(control, other)
    for cell in found.values():
        del cell["clips"]
    return found


# The gain of one drawing, and how long it lasts


def less(a: Metrics, b: Metrics) -> Metrics:
    """How much smaller the errors of ``b`` are."""
    found: Metrics = {}
    for m, x in a.items():
        y = b[m]
        found[m] = None if x is None or y is None else x - y
    return found


def of_one(views: Sequence[Row], drawn: str, undrawn: str, t: int, last: int) -> Row:
    """What is better with the drawing of step ``t`` than with the same displacements
    alone: in the step that reads it, in the next one and at the end."""
    when = dict(read=t + 1, next=t + 2, end=last)
    if t + 2 > last:
        del when["next"]
    gains = {
        key: [less(step_of(v, undrawn, step), step_of(v, drawn, step)) for v in views]
        for key, step in when.items()
    }
    clips = {key: by_clip(views, rows) for key, rows in gains.items()}
    cells = {key: over_clips(its) for key, its in clips.items()}
    result: Row = dict(step=t, gains=cells, kept={}, sides={})
    for m in PRIMARY:
        sums = {
            key: sum(x for c in its.values() if (x := c[m]) is not None)
            for key, its in clips.items()
        }
        # Without a clear gain there is nothing of which a share could be left.
        ci = cells["read"][m]["ci95"]
        if ci is not None and ci[0] > 0:
            result["kept"][m] = {
                key: x / sums["read"] for key, x in sums.items() if key != "read"
            }
        sides: dict[str, list[dict[str, float]]] = dict(better=[], worse=[])
        for i in range(len(views)):
            row = {k: x for k, rows in gains.items() if (x := rows[i][m]) is not None}
            if row and row["read"] != 0:
                sides["better" if row["read"] > 0 else "worse"].append(row)
        result["sides"][m] = {
            side: dict(views=len(its))
            | {k: float(np.mean([r[k] for r in its])) if its else None for k in when}
            for side, its in sides.items()
        }
    return result


def compared(views: Sequence[Row], conditions: Mapping[str, Condition]) -> Row:
    """All conditions of one seed and one set."""
    (seed,) = {c.seed for c in conditions.values()}
    names = {(c.rule, c.drawn, c.visual): n for n, c in conditions.items()}
    ends = {n: ends_of(views, n) for n in conditions}
    last = len(next(iter(views[0]["conditions"].values())))
    rows = {}
    for name, c in conditions.items():
        steps = [
            over_clips(by_clip(views, [step_of(v, name, s) for v in views]))
            for s in range(1, last + 1)
        ]
        row: Row = dict(
            condition=c._asdict(),
            scores=over_clips(ends[name]),
            cost=costs(views, name),
            steps=[{m: its[m]["mean"] for m in PRIMARY} for its in steps],
        )
        none = ends[names[c.rule, NONE, True]]
        if c.drawn:
            row["better_than_none"] = better(none, ends[name])
            g = gain({NONE: none, c.drawn: ends[name]}, c.drawn)
            row["gain"] = dict(worst=g.worst, **g.over(0.0))
        control = names.get((c.rule, c.drawn, False))
        if c.visual and c.drawn and control:
            row["better_than_undrawn"] = better(ends[control], ends[name])
        rows[name] = row
    lasting = [
        of_one(views, n, names[c.rule, c.drawn, False], c.drawn[0], last)
        for n, c in conditions.items()
        if c.visual and len(c.drawn) == 1 and (c.rule, c.drawn, False) in names
    ]
    clips = len(next(iter(ends.values())))
    return dict(
        seed=seed, views=len(views), clips=clips, conditions=rows, lasting=lasting
    )


def by_set(
    views: Sequence[Row], conditions: Mapping[str, Condition], rule: str
) -> dict[Drawn, dict[str, Metrics]]:
    """For the choice: what draws by the main rule."""
    return {
        c.drawn: ends_of(views, n)
        for n, c in conditions.items()
        if c.visual and c.rule == rule
    }


# The tables

RULES = {"step-before": "1 つ前から", "last-start": "直近の再描画から"}


def title(c: Condition) -> str:
    beside = "" if c.visual or not c.drawn else "、描かない"
    return f"{set_name(c.drawn)}{beside}"


def scaled(cell: Row, factor: float) -> Row:
    ci = cell["ci95"]
    return cell | dict(
        mean=None if cell["mean"] is None else cell["mean"] * factor,
        ci95=None if ci is None else [x * factor for x in ci],
    )


def differences(row: Row, clips: int) -> list[str]:
    return [number(scaled(row[m], f), d, clips, sign=True) for _, m, f, d in SHOWN]


def tables(found: Row, rule: str) -> list[str]:
    rows, clips = found["conditions"], found["clips"]
    of = {
        n: Condition(**r["condition"] | dict(drawn=tuple(r["condition"]["drawn"])))
        for n, r in rows.items()
    }
    main = [n for n, c in of.items() if c.rule == rule and c.visual]
    heads = [h for h, *_ in SHOWN]
    text = [
        "### 最後の出力の誤差",
        "",
        *grid(
            [
                "描くステップ",
                *heads,
                *(h for h, *_ in BESIDE),
                "再符号化",
                "1 視点の秒",
                "最大 GB",
            ],
            (
                [
                    title(of[n]),
                    *(
                        plain(f * rows[n]["scores"][m]["mean"], d)
                        for _, m, f, d in (*SHOWN, *BESIDE)
                    ),
                    str(rows[n]["cost"]["drawings"]),
                    f"{rows[n]['cost']['seconds_per_view']:.1f}",
                    f"{rows[n]['cost']['peak_gb']:.1f}",
                ]
                for n in main
            ),
        ),
        "### 空集合との差",
        "",
        "正なら、描いた方が良い。G は 3 つの誤差の対数比の平均（ポイント）。",
        "",
        *grid(
            ["描くステップ", "G", *heads],
            (
                [
                    title(of[n]),
                    number(rows[n]["gain"] | dict(rallies=clips), 2, clips, sign=True),
                    *differences(rows[n]["better_than_none"], clips),
                ]
                for n in main
                if of[n].drawn
            ),
        ),
    ]
    pairs = [n for n in main if "better_than_undrawn" in rows[n]]
    if pairs:
        text += [
            "### 絵だけの効果",
            "",
            "変位は同じで、描かない対照との差。正なら、描いた方が良い。",
            "",
            *grid(
                ["描くステップ", *heads],
                (
                    [title(of[n]), *differences(rows[n]["better_than_undrawn"], clips)]
                    for n in pairs
                ),
            ),
        ]
    rest = [n for n, c in of.items() if c.rule != rule]
    if rest:
        text += [
            f"### 変位の基準をもう一方（{RULES[of[rest[0]].rule]}）にした時",
            "",
            f"主の決まりは「{RULES[rule]}」。選択には使わない。",
            "",
            *grid(
                ["描くステップ", *heads],
                (
                    [
                        title(of[n]),
                        *(
                            plain(f * rows[n]["scores"][m]["mean"], d)
                            for _, m, f, d in SHOWN
                        ),
                    ]
                    for n in rest
                ),
            ),
        ]
    if found["lasting"]:
        text += lasting(found["lasting"], clips)
    return text


def lasting(rows: Sequence[Row], clips: int) -> list[str]:
    text = [
        "### 1 回の修正がどこまで残るか",
        "",
        "変位が同じで描かない対照より、どれだけ誤差が小さいか。残りは、読んだステップの改善に対する割合で、"
        "読んだステップの改善の区間が 0 より上の時だけ書く。",
        "",
    ]
    for head, m, factor, digits in SHOWN:

        def cell(
            row: Row, key: str, m: str = m, f: float = factor, d: int = digits
        ) -> str:
            text: str = ABSENT
            if found := row["gains"].get(key):
                text = number(scaled(found[m], f), d, clips, sign=True)
            return text

        def share(row: Row, key: str, m: str = m) -> str:
            found = row["kept"].get(m, {}).get(key)
            return ABSENT if found is None else f"{100 * found:.0f}%"

        def side(
            row: Row, which: str, m: str = m, f: float = factor, d: int = digits
        ) -> str:
            its = row["sides"][m][which]
            means = [
                ABSENT if its.get(k) is None else f"{f * its[k]:+.{d}f}"
                for k in ("read", "next", "end")
            ]
            return f"{its['views']} 視点: {' → '.join(means)}"

        text += [
            f"**{head}**",
            "",
            *grid(
                [
                    "描いた t",
                    "読んだ t+1",
                    "次の t+2",
                    "最後",
                    "t+2 の残り",
                    "最後の残り",
                    "t+1 で良くなった視点",
                    "t+1 で悪くなった視点",
                ],
                (
                    [
                        str(r["step"]),
                        cell(r, "read"),
                        cell(r, "next"),
                        cell(r, "end"),
                        share(r, "next"),
                        share(r, "end"),
                        side(r, "better"),
                        side(r, "worse"),
                    ]
                    for r in rows
                ),
            ),
        ]
    return text


def main_rule(conditions: Mapping[str, Condition]) -> str:
    """That of the first one, see ``conditions``."""
    rule: str = next(iter(conditions.values())).rule
    return rule


def result_of(scored: Scored) -> Row:
    stage, conditions = scored.made_of["stage"], scored.conditions
    (views,) = scored.sets.values()  # match_001 alone
    rule = main_rule(conditions)
    seeds = sorted({c.seed for c in conditions.values()})
    found = [
        compared(views, {n: c for n, c in conditions.items() if c.seed == seed})
        for seed in seeds
    ]
    result: Row = dict(
        made_of=scored.made_of, files=scored.files, rule=rule, seeds=found
    )
    if stage == "steps" and not scored.made_of["trial"]:
        steps = len(found[0]["conditions"][next(iter(conditions))]["steps"])
        result["choice"] = listed(choose(by_set(views, conditions, rule), steps))
    return result


def markdown(result: Row) -> str:
    made_of, rule = result["made_of"], result["rule"]
    first = result["seeds"][0]
    text = [
        f"# 再描画するステップ{'の選択' if made_of['stage'] == 'steps' else '、雑音の種を変えた確かめ'}",
        "",
        *(
            ["**少ない視点での試し。ここからは何も選ばない。**", ""]
            if made_of["trial"]
            else []
        ),
        f"001 の検証用 {first['clips']} クリップ・{first['views']} 視点。重みは {made_of['run']} の"
        f" {made_of['updates']:,} 更新（{made_of['weights']}）。変位の基準は「{RULES[rule]}」。"
        "値は視点→クリップの順の平均、[ ] はクリップを組にした 95% 区間。",
        "",
    ]
    if choice := result.get("choice"):
        drawn = choice["drawn"]
        text += [
            f"**選んだ S: {'自動では決まらない' if drawn is None else set_name(tuple(drawn))}**",
            "",
            *(f"- {r}" for r in choice["reasons"]),
            "",
        ]
    for found in result["seeds"]:
        text += [f"## seed {found['seed']}", "", *tables(found, rule)]
    return "\n".join(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scored = read_scores(args.scores)
    if scored.made_of["stage"] == "report":
        from . import report as stage_b

        found, text = stage_b.result_of(scored), stage_b.markdown
    else:
        found, text = result_of(scored), markdown
    with publish(args.output, shared=True) as place:  # also on the disk of the server
        save_json(found, place / "results.json")
        (place / "results.md").write_text(text(found), encoding="utf-8")


if __name__ == "__main__":
    main()
