"""What the steps of a generation did, over the clips of a set: ``steps.json`` for the pages
that show the estimates, and ``steps.md`` to read. ``steps`` measures the single views.

Nothing is written if a scene is not the one that it has to be, see ``require``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

from src.utils.io import save_json

from ..allmatch.tables import FAILURES_IN, over_clips
from ..evaluation.common import Clips, over_rallies
from ..evaluation.report import aggregate
from ..events.scores import NEAR
from ..features.inputs import Row
from . import rise
from .score import SHOWN
from .steps import (
    ACROSS,
    COUNT,
    DRAWN,
    ERRORS,
    ESTIMATES,
    FAR,
    GEOMETRY,
    LIMITS,
    MAIN,
    MEASURES,
    NATURAL,
    ON_THE_WAY,
    ONE,
    SHAPE,
    SIGHT,
    Reader,
    Steps,
    of_view,
    require_same,
    steps_of,
)
from .summary import ABSENT, TITLES, grid, number, plain
from .tables import AGREE, PACKAGE

MEASURED_BY = tuple(
    PACKAGE / name
    for name in (
        "selfcorrect/steps.py",
        "selfcorrect/steps_summary.py",
        "selfcorrect/rise.py",
        "selfcorrect/estimates.py",
        "selfcorrect/contacts.py",
        "selfcorrect/physics.py",
        "events/scores.py",
        "events/measure.py",
    )
)
GAINS = dict(ball_m="gain_ball_m", pelvis_m="gain_pelvis_m", mpjpe_mm="gain_pose_mm")
NEARLY, LITTLE = 5.0, 2.0  # percent, in the predictions of E035.md
# The tables of the moves. The rest is in the file for the pages.
MOVED = (
    *(
        (
            *(
                f"{kind}_{place}{unit}"
                for kind, unit in (
                    ("move", "_m"),
                    ("gain", "_m"),
                    ("closer", ""),
                    ("moved", ""),
                    ("cosine", ""),
                )
            ),
            *(
                f"{kind}_{place}_{part}{unit}"
                for part in ("depth", "across")
                for kind, unit in (("move", "_m"), ("gain", "_m"), ("cosine", ""))
            ),
        )
        for place in ("ball", "pelvis")
    ),
    ("move_pose_mm", "gain_pose_mm", "closer_pose"),
)


# All views


def require(views: Sequence[Row], jobs: Mapping[str, Steps]) -> Row:
    """What has to come out the same. ``jobs`` has what each job itself measured."""
    drawn = DRAWN[0]

    def same(
        places: Callable[[Row], Iterable[Row]],
        what: str,
        limits: Mapping[str, float] = LIMITS,
    ) -> Row:
        found = [dict(view=v["file"], **gap) for v in views for gap in places(v)]
        return require_same(found, what, limits)

    wrong, largest, compared = [], 0.0, 0
    for name, parts in jobs.items():
        for part in FAILURES_IN:
            own = [v for v in views if v["set"] == part]
            for i in range(COUNT - 1):
                ours = aggregate([_row(v, name, i, SHOWN) for v in own])["mean"]
                theirs = aggregate(
                    [
                        dict(
                            clip=v["clip"], metrics=parts[part][v["file"]][i]["metrics"]
                        )
                        for v in own
                    ]
                )["mean"]
                for key in SHOWN:
                    a, b = ours[key], theirs[key]
                    gap = 0.0 if a == b else math.inf
                    if a is not None and b is not None and a != b:
                        gap = abs(a - b) / max(abs(a), abs(b))
                    largest, compared = max(largest, gap), compared + 1
                    if not gap <= AGREE:
                        wrong.append((name, part, i + 1, key, a, b))
    if wrong or not compared:
        raise ValueError(f"Other errors than those of the job: {wrong}")
    # The one step was made by the evaluation, and all the others by the later jobs.
    one = same(lambda v: v["first"], f"Step 1 and {ONE.name}", ACROSS)
    one["same_bits"] = all(gap["same_bits"] for v in views for gap in v["first"])
    return dict(
        one_step=one,
        before_any_drawing=same(lambda v: v["apart"][:drawn], f"Steps 1 to {drawn}"),
        last_step=same(lambda v: v["last"], "The last step and the scene"),
        job=dict(limit=AGREE, compared=compared, largest=largest),
    )


def _row(view: Row, name: str, i: int, keys: Iterable[str] = tuple(MEASURES)) -> Row:
    steps = view["scores"][name]["steps"]
    return dict(clip=view["clip"], metrics={key: steps[key][i] for key in keys})


def cells(found: Row) -> Row:
    """Without the clips, which ``views`` has."""
    return {
        key: dict(rallies=c["rallies"], mean=c["mean"], ci95=c["ci95"])
        for key, c in found.items()
    }


def of_set(views: Sequence[Row], names: Sequence[str]) -> Row:
    """The means over the clips, and paired differences between and within generations."""

    def clips(rows: Iterable[Row]) -> Clips:
        found: Clips = aggregate(list(rows))["clips"]
        return found

    by_step = {
        name: [clips(_row(v, name, i) for v in views) for i in range(COUNT)]
        for name in names
    }
    whole = {
        name: clips(
            dict(clip=v["clip"], metrics=v["scores"][name]["whole"]) for v in views
        )
        for name in names
    }
    teacher = over_clips(
        clips(dict(clip=v["clip"], metrics=v["teacher"]) for v in views)
    )
    result: Row = dict(
        views=len(views),
        clips=len(by_step[names[0]][0]),
        scores={k: [cells(over_clips(x)) for x in v] for k, v in by_step.items()},
        differences={
            f"{MAIN} minus {name}": [
                cells(over_rallies(a, b))
                for a, b in zip(by_step[MAIN], by_step[name], strict=True)
            ]
            for name in names
            if name != MAIN
        },
        first_to_last={
            name: cells(
                {
                    key: cell
                    for key, cell in over_rallies(steps[0], steps[-1]).items()
                    if key in ESTIMATES
                }
                | over_clips(whole[name])
            )
            for name, steps in by_step.items()
        },
        teacher=cells(teacher),
        apart=[
            cells(
                over_clips(
                    clips(dict(clip=v["clip"], metrics=v["apart"][i]) for v in views)
                )
            )
            for i in range(COUNT)
        ],
        reordered={
            name: [
                sum(v["scores"][name]["reordered"][i] for v in views)
                for i in range(COUNT)
            ]
            for name in names
        },
    )
    result["with_a_drawing"] = with_a_drawing(by_step)
    result["expected"] = expected(result)
    return result


def with_a_drawing(by_step: Mapping[str, Sequence[Clips]]) -> list[Row]:
    """At the steps that read one: how much more of the error goes away than without it,
    and which part of the error before the step this is."""
    main, other = by_step[MAIN], by_step[GEOMETRY]
    found = []
    for i in DRAWN:  # the place of the step after the drawing
        gaps = cells(over_rallies(main[i], other[i]))
        before = over_clips(main[i - 1])
        for error, gain in GAINS.items():
            gap, base = gaps[gain], before[error]["mean"]
            share = 100 * gap["mean"] / base if gap["mean"] is not None else None
            found.append(
                dict(
                    step=i + 1,
                    error=error,
                    gain={
                        name: over_clips(by_step[name][i])[gain]["mean"]
                        for name in (MAIN, GEOMETRY)
                    },
                    more=gap,
                    error_before=base,
                    more_percent=share,
                )
            )
    return found


def expected(found: Row) -> list[Row]:
    """The predictions of E035.md, by the rule that it fixed for them."""
    first, last = (found["scores"][MAIN][i] for i in (0, -1))
    gaps = found["first_to_last"][MAIN]
    result = []

    def add(what: str, share: float | None, right: bool | None) -> None:
        result.append(dict(what=what, percent=share, right=right))

    def share(key: str) -> float | None:
        base = last[key]["mean"]
        return 100 * (first[key]["mean"] / base - 1) if base else None

    for key in ("ball_m", "pelvis_m"):
        x = share(key)
        what = f"{ERRORS[key].title}の誤差は、1 歩目が最後の ±{NEARLY:g}% 以内"
        add(what, x, None if x is None else abs(x) <= NEARLY)
    low = gaps["mpjpe_mm"]["ci95"]
    # The first step is not surely worse.
    right = None if low is None else low[0] <= 0
    add("MPJPE は、1 歩目が最後と同じか、少し良い", share("mpjpe_mm"), right)
    for key in ("motion_mps2", "ball_m/shot", "ball_m/bounce"):
        low = gaps[key]["ci95"]
        right = None if low is None else low[0] > 0
        add(f"{MEASURES[key].title}は、最後の方が小さい", share(key), right)
    for x in found["with_a_drawing"]:
        what = f"{x['step']} 歩目の、主だけの{ERRORS[x['error']].title}の改善は {LITTLE:g}% 未満"
        more = x["more_percent"]
        add(what, more, None if more is None else more < LITTLE)
    return result


# For the readers


def short(x: float | None) -> float | None:
    return None if x is None else float(f"{x:.6g}")


def numbers(found: Row) -> Row:
    """By measure the mean, both ends of its interval, and how many clips have it."""
    result = {}
    for key, cell in found.items():
        low, high = cell["ci95"] or (None, None)
        result[key] = dict(
            mean=short(cell["mean"]),
            low=short(low),
            high=short(high),
            clips=cell["rallies"],
        )
    return result


def lined_up(found: Sequence[Row]) -> Row:
    """One list for each of these numbers, in place of one number for each step."""
    steps = [numbers(step) for step in found]
    return {
        key: {name: [step[key][name] for step in steps] for name in steps[0][key]}
        for key in steps[0]
    }


def document(views: Sequence[Row], sets: Row, labels: Mapping[str, str]) -> Row:
    """For the pages: every list has one number for each place of the files."""
    return dict(
        s=[i / (COUNT - 1) for i in range(COUNT)],
        steps=[*(str(i + 1) for i in range(COUNT - 1)), "x₁"],
        generations={
            name: dict(
                label=label,
                reads_drawing=[name != GEOMETRY and i in DRAWN for i in range(COUNT)],
            )
            for name, label in labels.items()
        },
        metrics={key: measure._asdict() for key, measure in MEASURES.items()},
        sets={
            part: dict(
                views=found["views"],
                clips=found["clips"],
                scores={k: lined_up(v) for k, v in found["scores"].items()},
                differences={k: lined_up(v) for k, v in found["differences"].items()},
                first_to_last={
                    k: numbers(v) for k, v in found["first_to_last"].items()
                },
                with_a_drawing=found["with_a_drawing"],
                expected=found["expected"],
                apart=lined_up(found["apart"]),
                teacher={k: short(v["mean"]) for k, v in found["teacher"].items()},
            )
            for part, found in sets.items()
        },
        views={
            v["file"]: dict(
                set=v["set"],
                clip=v["clip"],
                camera=v["camera"],
                frames=v["frames"],
                scores={
                    name: {k: [short(x) for x in own] for k, own in s["steps"].items()}
                    for name, s in v["scores"].items()
                },
                teacher={k: short(x) for k, x in v["teacher"].items()},
            )
            for v in views
        },
    )


def summarize(views: Sequence[Row], jobs: Mapping[str, Steps]) -> Row:
    """Refuses first, then the two sets. They are never averaged."""
    checks = require(views, jobs)
    by_set: dict[str, list[Row]] = defaultdict(list)
    for view in views:
        by_set[view["set"]].append(view)
    names = [*views[0]["scores"]]
    return dict(
        checks=checks, sets={part: of_set(by_set[part], names) for part in FAILURES_IN}
    )


NOTES = (
    "`x̂₁` は、その歩で見えている行き先。1 歩目は `s=0` で、戻す推定がない。映像だけから 1 回で答えた値になる。",
    "**1 歩目が最後と同じくらい良ければ、「このモデルの精度は、ほぼ 1 回の推定で出ている」と言える。"
    "1 歩目が悪くても、「直接回帰では駄目」とは言えない。** 学習で引く時刻のうち `s=0` は 25% だけで、"
    "直接回帰のために学習したモデルではない。",
    "「残った速度の変化」は、接触の前後の速度の変化を、教師の変化の向きに測った割合。1 なら教師と同じ、"
    "0 なら急な変化が消えて、平均の軌道のようになっている。",
    f"「近く」は接触の前後 {1000 * NEAR:.0f} ms。飛行と接触の値は、[events の採点](../events/README.md#採点)と"
    "同じ関数と定数で測る。",
    "「動き」は、隣の歩の推定との距離。「減った誤差」は、その歩で誤差が減った量で、正なら教師に近づいた。",
    f"余弦は、{100 * FAR:g} cm 以上動いた時刻だけで出す。1 なら教師の方へ、−1 なら反対へ動いた。"
    "視線方向の余弦は時刻ごとに +1 か −1。",
    SIGHT,
    "選手の並びは、歩ごとに教師に合わせる。並びが替わった歩では、選手の動きにその分も入る。",
    "「Geometry だけ」の 5・9・13 歩は、変位が 0 で描いた映像がない。この組は学習に出ないので、"
    "5・9・13 歩の差には、この不慣れの分も入りうる。",
    "区間は、クリップごとに視点を平均し、クリップを 1 万回再抽出した平均の 2.5〜97.5%。",
)


def gaps(found: Row) -> str:
    """The largest ones that ``require_same`` has found, and where."""
    text: str = "、".join(
        f"{ERRORS[k].title} {found['largest'][k]:.2g} {ERRORS[k].unit}"
        f"（{found['largest_in'][k].removesuffix('.npz')}、上限 {limit:g}）"
        for k, limit in found["limits"].items()
    )
    return text


def across_jobs(found: Row) -> str:
    """What the two jobs made of the same generation."""
    if found["same_bits"]:
        return "ビット単位で同じ。"
    return (
        f"**ビット単位では同じでない。** 視点の平均の違いの最大は {gaps(found)}。"
        "許す差の中なので、続けた。"
    )


def markdown(result: Row, labels: Mapping[str, str]) -> str:
    checks = result["checks"]

    text = [
        "# 歩ごとの推定: いつから良いか、歩を重ねると何が良くなるか",
        "",
        "値はクリップの平均で、[ ] は 95% 区間。2 つの試合は合わせて平均しない。",
        "歩ごとの全部の値（視点ごと、区間つき）は `steps.json`。",
        "主も「Geometry だけ」も、描き直しだけを外すジョブの中の生成。主の値として報告するのは、"
        "先の評価のジョブの値（`visual.md`）。",
        "",
        "同じはずの値の確かめ（差の最大）:",
        "",
        f"- 1 歩目の推定と、先の評価のジョブの 1 歩だけの生成: {across_jobs(checks['one_step'])}",
        f"- {DRAWN[0]} 歩目までの、主と「Geometry だけ」: "
        f"{gaps(checks['before_any_drawing'])}。",
        f"- 最後の歩の推定と、採点した予測: {gaps(checks['last_step'])}。",
        f"- ジョブが GPU で測った歩ごとの誤差 {checks['job']['compared']:,} 個と、ここで測った誤差: "
        f"相対で {checks['job']['largest']:.2g}（上限 {AGREE:g}）。",
        "",
    ]
    for part, found in result["sets"].items():
        text += section(TITLES.get(part, part), found, labels)
    return "\n".join([*text, "## 読み方", "", *(f"- {note}" for note in NOTES), ""])


def section(title: str, found: Row, labels: Mapping[str, str]) -> list[str]:
    clips = found["clips"]

    def cell(value: Row, key: str, sign: bool = False) -> str:
        text: str = number(value[key], MEASURES[key].digits, clips, sign)
        return text

    def mean(value: Row, key: str) -> str:
        text: str = plain(value[key]["mean"], MEASURES[key].digits)
        return text

    text = [
        f"## {title}",
        "",
        f"{clips} クリップ・{found['views']} 視点。",
        "",
        "### 予想と結果",
        "",
        *grid(
            ["予想（主の生成。結果の前に登録した）", "割合", "合うか"],
            (
                [x["what"], plain(x["percent"], 1, "+") + "%", WORDS[x["right"]]]
                for x in found["expected"]
            ),
        ),
        "割合は、1 歩目が最後よりどれだけ大きいか。「主だけの改善」の行は、主の 1 つ前の歩の誤差に対する割合。",
        "",
        "### 1 歩目と最後",
        "",
    ]
    for name, label in labels.items():
        first, last = (found["scores"][name][i] for i in (0, -1))
        rows = []
        for key in ESTIMATES:
            gap, base = found["first_to_last"][name][key], last[key]["mean"]
            share = ABSENT
            if base and key != SHAPE:
                share = plain(100 * gap["mean"] / base, 1, "+") + "%"
            teacher = found["teacher"].get(key)
            rows.append(
                [
                    MEASURES[key].head,
                    mean(first, key),
                    mean(last, key),
                    cell(found["first_to_last"][name], key, sign=True),
                    share,
                    ABSENT if teacher is None else mean(found["teacher"], key),
                ]
            )
        heads = ["値", "1 歩目", "最後", "1 歩目 − 最後", "最後に対する割合", "教師"]
        text += [f"{label}:", "", *grid(heads, rows)]
    text += ["### 歩ごとの、動きの自然さ", ""]
    for name in (MAIN, GEOMETRY):
        text += [
            f"{labels[name]}:",
            "",
            *grid(
                ["歩", *(MEASURES[key].head for key in NATURAL)],
                (
                    [_step(name, i), *(mean(step, key) for key in NATURAL)]
                    for i, step in enumerate(found["scores"][name][:-1])
                ),
            ),
        ]
    text += [
        "### 修正の大きさと向き（主）",
        "",
        "行は、その歩に入る時の動き。最後の行は、1 歩目から最後までを 1 つの動きと見た値。",
        "",
    ]
    steps, whole = found["scores"][MAIN], found["first_to_last"][MAIN]
    for keys in MOVED:

        def line(first: str, value: Row, keys: Sequence[str] = keys) -> list[str]:
            """Only the gains have room for their intervals."""
            return [
                first,
                *(
                    cell(value, k, sign=True)
                    if k.startswith("gain")
                    else mean(value, k)
                    for k in keys
                ),
            ]

        rows = [line(_step(MAIN, i), steps[i]) for i in range(1, COUNT - 1)]
        rows.append(line("1 → 最後", whole))
        text += grid(["歩", *(MEASURES[key].head for key in keys)], rows)
    swapped = sum(found["reordered"][MAIN])
    text += [
        f"選手の並びが隣の歩と替わったのは、主で {swapped} 回（{found['views']} 視点・16 歩）。",
        "",
        "### 描いた映像を読む歩で、主だけに出る改善",
        "",
        "「主だけの改善」は、その歩で減った誤差の差（主 − Geometry だけ）。割合は、主の 1 つ前の歩の"
        "誤差に対して。5 歩目は 2 つの生成が同じ所から動く。9・13 歩目は、それまでの差も持って動く。",
        "",
    ]
    rows = []
    for x in found["with_a_drawing"]:
        measure, gain = ERRORS[x["error"]], GAINS[x["error"]]
        digits = MEASURES[gain].digits
        share = x["more_percent"]
        rows.append(
            [
                f"{x['step']}、{measure.head}",
                *(plain(g, digits, "+") for g in x["gain"].values()),
                number(x["more"], digits, clips, sign=True),
                plain(share, 2, "+") + "%",
            ]
        )
    heads = ["歩と誤差", "主", "Geometry だけ", "主だけの改善", "割合"]
    return [*text, *grid(heads, rows)]


WORDS = {True: "合う", False: "合わない", None: ABSENT}


def _step(name: str, i: int) -> str:
    return f"**{i + 1}**" if name != GEOMETRY and i in DRAWN else str(i + 1)


def write(directory: Path, reader: Reader, labels: Mapping[str, str]) -> None:
    views = []
    for part, row in reader.rows():
        views.append(of_view(row, part, reader))
        print("steps of", row["file"], flush=True)
    jobs = {
        name: steps_of(made.run, made.sampler, reader.data)
        for name, made in reader.made.items()
    }
    result = summarize(views, jobs)
    pages = document(views, result["sets"], labels) | dict(checks=result["checks"])
    save_json(pages, directory / "steps.json")
    (directory / "steps.md").write_text(markdown(result, labels))
    if ON_THE_WAY in reader.made:
        rise.write(directory, views)
