"""Stage B: the chosen generation of E038 on both matches, and what its heads are worth.

Beside it stand the generation without drawings and the one with the same displacements
alone. The two matches are never averaged together. See ``results`` for the command.

What a mean over clips would hide is a ratio of sums, as in ``events.detections``: the views
of a clip are averaged, the clips are added up, and the interval draws clips again. That is
how the certainty, the states of the feet and the contacts are counted. The thresholds of
the contacts are those of match_001, and for its own clips those that the others choose.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import log, sqrt

import numpy as np

from ..allmatch.tables import MATCH001, SETS, over_clips, sets_of
from ..events import compare, detections
from ..events.detections import cell, over_views, ratio, redrawn, summed
from ..events.sources import KINDS
from ..features.inputs import Row
from ..selfcorrect.summary import TITLES, grid, number, plain
from .conditions import NONE, Condition
from .foot_teacher import STATES
from .readings import BINS, KNOWN_STATES
from .results import (
    BESIDE,
    RULES,
    SHOWN,
    Scored,
    better,
    by_clip,
    costs,
    differences,
    ends_of,
    scaled,
    title,
)

POINTS = dict(
    ball_image="球、画像",
    ball_depth="球、奥行き",
    joints_image="関節、画像",
    joints_depth="関節、奥行き",
)
PLAYERS = (  # a title, the measure, its factor and its digits
    ("足裏が床より下にある深さの平均 cm", "sole_under_floor_cm", 1.0, 2),
    ("足裏が 3 cm より深く沈む割合 %", "sole_under_floor_share", 100.0, 1),
    ("静止の足の浮き cm", "still_sole_over_floor_cm", 1.0, 2),
    ("静止の足の水平の速さ m/s", "still_sole_mps", 1.0, 3),
    ("距離教師の打球: 距離の誤差 cm", "reach_wrong_m/by_distance", 100.0, 1),
    ("距離教師の打球: 帯の外の割合 %", "reach_outside/by_distance", 100.0, 1),
    ("許容帯の打球: 帯の外の割合 %", "reach_outside/by_band", 100.0, 1),
    ("許容帯の打球: 外れた量 cm", "reach_beyond_m/by_band", 100.0, 1),
    (
        "距離教師の打球: 打った手首の誤差（骨盤から）mm",
        "hitting_wrist_mm/by_distance",
        1.0,
        1,
    ),
    ("許容帯の打球: 同上 mm", "hitting_wrist_mm/by_band", 1.0, 1),
)
SAID, SCENE = "said", "scene"  # by the head, and read from the 3D by the fixed rule
EVENTS = dict(shot="打球", bounce="バウンド", net="ネット")


# How sure the steps are


COLUMNS = "points", "variance", "square", "nll"


def of_points(
    views: Sequence[Row],
    name: str,
    step: int,
    kind: str,
    limits: tuple[float, float],
) -> Row:
    """Named as in ``calibration``, and in the units of the loss. ``variance_ratio`` is 1 if
    the network is right about itself, and less if it is too sure. ``gain`` is how much
    better its likelihood is than with the one best variance for all points."""
    rows = []
    for v in views:
        table = np.array(v[SAID][name]["certainty"][step - 1][kind])
        one = {
            f"{key}_{i}": float(x)
            for i, line in enumerate(table)
            for key, x in zip(COLUMNS, line, strict=True)
        }
        total = zip(COLUMNS, table.sum(0), strict=True)
        rows.append((v["clip"], one | {k: float(x) for k, x in total}))
    counts = over_views(rows)
    sums, draws = summed(counts), redrawn(counts)

    def gain(s: Mapping[str, np.ndarray]) -> np.ndarray:
        square = np.maximum(ratio(s["square"], s["points"]), 1e-12)
        best = np.clip(np.log(square), *limits)
        one: np.ndarray = (square * np.exp(-best) + best) / 2
        more: np.ndarray = one - ratio(s["nll"], s["points"])
        return more

    bins = [
        dict(
            points=float(sums[f"points_{i}"]),
            variance=float(sums[f"variance_{i}"] / sums[f"points_{i}"]),
            square=float(sums[f"square_{i}"] / sums[f"points_{i}"]),
        )
        for i in range(BINS)
        if sums[f"points_{i}"] > 0
    ]
    return dict(
        points=float(sums["points"]),
        variance=float(sums["variance"] / sums["points"]),
        square=float(sums["square"] / sums["points"]),
        variance_ratio=cell(
            ratio(sums["variance"], sums["square"]),
            ratio(draws["variance"], draws["square"]),
            len(counts),
        ),
        gain=cell(gain(sums), gain(draws), len(counts)),
        bins=bins,
    )


def certainty(
    views: Sequence[Row], name: str, steps: int, limits: tuple[float, float]
) -> list[Row]:
    nodes = [[v["nodes"][i] for i in v["conditions"][name]] for v in views[:1]][0]
    return [
        dict(
            step=s,
            redrawn="redraw_seconds" in nodes[s - 1],
            **{k: of_points(views, name, s, k, limits) for k in POINTS},
        )
        for s in range(1, steps + 1)
    ]


# The feet


def feet(views: Sequence[Row], name: str) -> Row:
    counts = over_views((v["clip"], v[SAID][name]["feet"]) for v in views)
    sums, draws = summed(counts), redrawn(counts)

    def shares(
        s: Mapping[str, np.ndarray], state: str
    ) -> tuple[np.ndarray, np.ndarray]:
        right = s[f"{state}>{state}"]
        found = sum(s[f"{a}>{state}"] for a in KNOWN_STATES)
        true = sum(s[f"{state}>{b}"] for b in STATES)
        return ratio(right, np.asarray(found)), ratio(right, np.asarray(true))

    result: Row = dict(counts={k: float(v) for k, v in sums.items()})
    for state in KNOWN_STATES:
        pairs = zip(shares(sums, state), shares(draws, state), strict=True)
        precision, recall = (cell(a, b, len(counts)) for a, b in pairs)
        result[state] = dict(precision=precision, recall=recall)
    return result


# The contacts


def contacts(
    views: Mapping[str, Row], names: Sequence[str], sets: Mapping[str, list[str]]
) -> Row:
    """``views`` by file, all of them: the thresholds come from match_001."""
    counted = {
        f"{name}/{way}": {f: v[SAID][name]["contacts"][way] for f, v in views.items()}
        for name in names
        for way in (SAID, SCENE)
    }
    at = {n: compare.thresholds(own, views) for n, own in counted.items()}
    without = {n: compare.left_out(own, views) for n, own in counted.items()}
    result: Row = dict(thresholds=at, sets={})
    for part, files in sets.items():
        clips = {views[f]["clip"] for f in files}
        chosen = {
            n: without[n]
            if part == MATCH001 and without[n]
            else dict.fromkeys(clips, at[n])
            for n in counted
        }
        kinds = {
            n: compare.of_kinds(own, files, views, chosen[n])
            for n, own in counted.items()
        }
        result["sets"][part] = dict(
            scores={n: detections.scores(k) for n, k in kinds.items()},
            said_minus_scene={
                name: detections.scores(
                    kinds[f"{name}/{SAID}"], kinds[f"{name}/{SCENE}"]
                )
                for name in names
            },
        )
    return result


# The whole


def of_set(
    views: Sequence[Row],
    conditions: Mapping[str, Condition],
    limits: tuple[float, float],
) -> Row:
    names = {(c.drawn != NONE, c.visual): n for n, c in conditions.items()}
    main, none, undrawn = names[True, True], names[False, True], names[True, False]
    ends = {n: ends_of(views, n) for n in conditions}
    players = {
        n: by_clip(views, [v[SAID][n]["players"] for v in views]) for n in conditions
    }
    steps = len(views[0]["conditions"][main])
    numbers = [v[SAID][main]["counts"] for v in views]
    return dict(
        views=len(views),
        clips=len(ends[main]),
        scores={n: over_clips(c) for n, c in ends.items()},
        better_than={n: better(ends[n], ends[main]) for n in (none, undrawn)},
        cost={n: costs(views, n) for n in conditions},
        players={n: over_clips(c) for n, c in players.items()},
        players_better_than={
            n: better(players[n], players[main]) for n in (none, undrawn)
        },
        # Of all views, and the same for all conditions.
        counts={k: sum(row[k] for row in numbers) for k in numbers[0]},
        certainty={n: certainty(views, n, steps, limits) for n in (main, none)},
        feet={n: feet(views, n) for n in conditions},
    )


def result_of(scored: Scored) -> Row:
    conditions = scored.conditions
    views = {v["file"]: v for its in scored.sets.values() for v in its}
    members = {
        part: files
        for part in SETS
        if (files := [f for f, v in views.items() if part in sets_of(v)])
    }
    if len(views) != sum(map(len, scored.sets.values())):
        raise ValueError("Two views of one name")
    limit = log(scored.made_of["config"]["largest_variance"])
    return dict(
        made_of=scored.made_of,
        files=scored.files,
        sets={
            part: of_set([views[f] for f in files], conditions, (-limit, limit))
            for part, files in members.items()
        },
        contacts=contacts(views, list(conditions), members),
    )


# The text


def sure(rows: Sequence[Row], units: Row) -> list[str]:
    """The steps, and then the bins of the last one. Roots, in pixels and metres."""
    sizes = {k: units["pixels" if k.endswith("image") else "metres"] for k in POINTS}

    def line(row: Row, kind: str) -> str:
        of, size = row[kind], sizes[kind]
        digits = 1 if kind.endswith("image") else 2
        said, real = (size * sqrt(of[k]) for k in ("variance", "square"))
        ratio, gain = (of[k]["mean"] for k in ("variance_ratio", "gain"))
        beside = f"（{plain(ratio, 2)}、{plain(gain, 2, '+')}）"
        return f"{said:.{digits}f}／{real:.{digits}f}{beside}"

    text = [
        "予測した標準偏差／実際の誤差（予測した分散 ÷ 誤差の二乗、尤度の利得）。画像は 1 軸あたりの px、奥行きは m。"
        "分散の比は 1 が正しく、1 より小さいと自信を持ちすぎている。利得は、全部の点に一番良い 1 つの分散を使った時より"
        "尤度がどれだけ良いかで、0 なら、どの点が外れているかを知らない。太字は、描いた映像を読んだステップ。",
        "",
        *grid(
            ["ステップ", *POINTS.values()],
            (
                [
                    f"**{r['step']}**" if r["redrawn"] else str(r["step"]),
                    *(line(r, k) for k in POINTS),
                ]
                for r in rows
            ),
        ),
        "最後のステップを、予測した分散の区間ごとに見る（2 倍きざみ。点は視点の平均をクリップで足した数）。",
        "",
    ]
    for kind, head in POINTS.items():
        digits, size = (1 if kind.endswith("image") else 2), sizes[kind]
        text += [
            f"{head}:",
            "",
            *grid(
                ["点", "予測した標準偏差", "実際の誤差"],
                (
                    [
                        f"{b['points']:,.0f}",
                        *(
                            f"{size * sqrt(b[k]):.{digits}f}"
                            for k in ("variance", "square")
                        ),
                    ]
                    for b in rows[-1][kind]["bins"]
                ),
            ),
        ]
    return text


def of_feet(rows: Mapping[str, Row], heads: Mapping[str, str]) -> list[str]:
    words = dict(air="空中", still="静止")
    return [
        *grid(
            [
                "生成",
                *(
                    f"{words[s]}の{x}"
                    for s in KNOWN_STATES
                    for x in ("適合率", "再現率")
                ),
            ],
            (
                [
                    heads[n],
                    *(
                        number(row[s][k], 3, row[s][k]["rallies"])
                        for s in KNOWN_STATES
                        for k in ("precision", "recall")
                    ),
                ]
                for n, row in rows.items()
            ),
        ),
        "教師で判定できた足だけ。滑走は教師に無く、ヘッドが滑走と言った足は、再現率の誤りに数える。",
        "",
    ]


def of_contacts(
    found: Row, names: Sequence[str], heads: Mapping[str, str]
) -> list[str]:
    ways = {SAID: "ヘッド", SCENE: "3D を規則で読む"}
    scores, text = found["scores"], []
    shown = (
        *((f"{EVENTS[k]} F1 ±{n}", f"f1_{n}/{k}") for n in (1, 2) for k in KINDS),
        ("打球と打者 F1 ±2", "hit_f1_2"),
        ("打者の正解率", "hitter"),
    )

    def cells(row: Row, sign: bool = False) -> list[str]:
        return [number(row[k], 3, row[k]["rallies"], sign=sign) for _, k in shown]

    text += grid(
        ["生成", "読み方", *(h for h, _ in shown)],
        ([heads[n], ways[w], *cells(scores[f"{n}/{w}"])] for n in names for w in ways),
    )
    text += [
        "ヘッド − 規則（正ならヘッドが良い）:",
        "",
        *grid(
            ["生成", *(h for h, _ in shown)],
            ([heads[n], *cells(found["said_minus_scene"][n], True)] for n in names),
        ),
    ]
    return text


def markdown(result: Row) -> str:
    made_of = result["made_of"]
    conditions = {
        n: Condition(**c | dict(drawn=tuple(c["drawn"])))
        for n, c in made_of["conditions"].items()
    }
    main = next(iter(conditions))
    heads = {n: title(c) for n, c in conditions.items()}
    config = made_of["config"]
    text = [
        "# 新しい E の主評価",
        "",
        *(["**少ない視点での試し。**", ""] if made_of["trial"] else []),
        f"重みは {made_of['run']} の {made_of['updates']:,} 更新（{made_of['weights']}）。"
        f"主の生成は S={heads[main]}、変位の基準は「{RULES[conditions[main].rule]}」。"
        "2 つの試合は合わせて平均しない。[ ] はクリップの再抽出の 95% 区間。",
        "",
    ]
    for part, found in result["sets"].items():
        clips = found["clips"]
        text += [
            f"## {TITLES.get(part, part)}",
            "",
            f"{clips} クリップ・{found['views']} 視点。",
            "",
        ]
        text += grid(
            ["生成", *(h for h, *_ in (*SHOWN, *BESIDE)), "1 視点の秒", "最大 GB"],
            (
                [
                    heads[n],
                    *(
                        number(scaled(found["scores"][n][m], f), d, clips)
                        for _, m, f, d in (*SHOWN, *BESIDE)
                    ),
                    f"{found['cost'][n]['seconds_per_view']:.1f}",
                    f"{found['cost'][n]['peak_gb']:.1f}",
                ]
                for n in conditions
            ),
        )
        text += [
            "主がどれだけ良いか（正なら主が良い）:",
            "",
            *grid(
                ["相手", *(h for h, *_ in SHOWN)],
                (
                    [heads[n], *differences(row, clips)]
                    for n, row in found["better_than"].items()
                ),
            ),
            "### 信頼度",
            "",
            *sure(
                found["certainty"][main],
                dict(pixels=config["nll_pixels"], metres=config["nll_metres"]),
            ),
            "### 足の状態",
            "",
            *of_feet(found["feet"], heads),
            "### 床・足滑り・打球時の距離",
            "",
            *grid(
                ["", *heads.values(), "教師", "件数"],
                (
                    [
                        h,
                        *(
                            number(scaled(found["players"][n][m], f), d, clips)
                            for n in conditions
                        ),
                        number(
                            scaled(found["players"][main][f"{m}_teacher"], f), d, clips
                        )
                        if f"{m}_teacher" in found["players"][main]
                        else plain(None, 0),
                        f"{found['counts'][m]:,}",
                    ]
                    for h, m, f, d in PLAYERS
                ),
            ),
            f"除外した打球は {found['counts']['reach_left_out']:,} 件（視点ごとに数える）。",
            "",
            "### 接触と打者",
            "",
            *of_contacts(result["contacts"]["sets"][part], list(conditions), heads),
        ]
    return "\n".join(text)
