"""Where the gain of a drawing goes: the generations of ``CAUSES`` beside the known ones.
CPU only.

``--run`` is the evaluation with the registered samplers, whose ends stay the results of
E035. ``--geometry`` has the registered one again and ``GEOMETRY_ONLY``, both with the
errors of all steps. ``--causes`` has those of ``CAUSES`` for all views, and ``EVERY`` for
the views of ``some``. Nothing is written if generations that begin or end the same are
further apart than ``steps.ACROSS``, or than ``steps.LIMITS`` within a job.

Views are averaged within their clip, and then the clips. The intervals draw the clips
again. The two matches are never averaged with one another.

What stays of a gain is that of the step after the reading one, as a share of the gain of
the reading one, both against the same generation without drawings:

    (without[k + 1] - with[k + 1]) / (without[k] - with[k]),    k = 5, 9, 13

The means over the clips come before the ratio, and the sums over the three ``k`` before
the ratio of all of them.

A job that has ended early needs ``--partial``: the tables say what they have, and what is
not complete gets no verdict. E035.md has fixed the rules before the job.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple, TypeAlias

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.input_files import file_sha256, json_object
from src.utils.io import load_json, save_json

from ..evaluation.compare import BOOTSTRAP_SEED, REPLICATES
from ..evaluation.report import aggregate
from ..features.inputs import Row
from ..generate_dataset.dataset import publish
from .curve_tables import interval, shares
from .schedule import drawing_steps
from .score import CAUSES, EVERY, GEOMETRY_ONLY, REGISTERED, SHOWN, SOME, Sampler
from .steps import ACROSS, LIMITS, require_same
from .steps_summary import gaps
from .summary import grid, number

VAL, HELD_OUT = SETS = ("match_001", "match_006")
TITLES = {VAL: "001 の val", HELD_OUT: "006"}
((LAST, ALONE), (WRITTEN,)) = CAUSES
LABELS = {
    REGISTERED: "主（4 ステップごとに描く）",
    GEOMETRY_ONLY: "Geometry だけ",
    EVERY: "毎ステップ描く",
    LAST: "最後に 1 回",
    WRITTEN: "書き込み",
    ALONE: "書き込み、描画なし",
}
COLUMNS = (
    ("球 m", "ball_m", 3),
    ("骨盤 m", "pelvis_m", 3),
    ("MPJPE mm", "mpjpe_mm", 1),
    ("球 px", "ball_px", 1),
    ("骨盤 px", "pelvis_px", 1),
    ("22関節 px", "smpl22_px", 1),
)
PLACES = ("ball_m", "pelvis_m")
READ = tuple(
    k + 1 for k in drawing_steps(REGISTERED.steps, REGISTERED.drawings)
)  # 5, 9, 13
ALL = "all"
# The rules of E035.md.
STATE, TAUGHT = 0.5, 1 / 3  # of the gain in the pelvis
NEAR = 0.02  # metres
SAME = (
    "source_run",
    "source_sha256",
    "training_commit",
    "generation_weights",
    "config",
)
VERSIONS = ("inputs_sha256", "teacher_sha256", "features")
Vector: TypeAlias = NDArray[np.float64]


def over_clips(rows: list[Row], key: str) -> Vector:
    """The means of the clips that have this error, in the order of their names."""
    clips = aggregate(rows)["clips"]
    found = [clips[c][key] for c in sorted(clips)]
    return np.array([x for x in found if x is not None], np.float64)


class Generation(NamedTuple):
    """The rows of its views, by set and by clip and camera."""

    sampler: Sampler
    views: dict[str, dict[str, Row]]

    def curve(self, part: str, key: str, names: Iterable[str] | None = None) -> Vector:
        """[clips, steps] of an error, in the order of the names of the clips. ``names``
        are the views to take."""
        rows = [self.views[part][n] for n in names or self.views[part]]
        return np.stack(
            [
                over_clips(
                    [r | dict(metrics=r["steps"][i]["metrics"]) for r in rows], key
                )
                for i in range(self.sampler.steps)
            ],
            axis=1,
        )

    def end(self, part: str, key: str) -> Vector:
        return over_clips([*self.views[part].values()], key)

    def seconds(self, part: str) -> float:
        return float(np.mean([r["seconds"] for r in self.views[part].values()]))


def name_of(row: Row) -> str:
    return f"{row['clip']}-{row['camera']}"


def read(directory: Path, sampler: Sampler) -> Generation:
    """For all views."""
    place = directory / sampler.name
    return Generation(
        sampler,
        {p: {name_of(r): r for r in load_json(place / p / "views.json")} for p in SETS},
    )


def read_some(directory: Path, planned: Sequence[str], partial: bool) -> Generation:
    """The lines of ``EVERY``, which have to be the first ones of the plan."""
    text = (directory / EVERY.name / SOME).read_text().split("\n")
    if text[-1]:  # it was being written when the job ended
        if not partial:
            raise ValueError(f"The last line of {SOME} has no end")
        print("Left out: the line without an end")
    rows = [json_object(line.encode(), SOME) for line in text[:-1]]
    if [r["view"] for r in rows] != list(planned[: len(rows)]):
        raise ValueError(f"{SOME} has other views than the job was to generate")
    if len(rows) != len(planned) and not partial:
        raise ValueError(f"Only {len(rows)} of {len(planned)} views: --partial?")
    views = {p: {name_of(r): r for r in rows if r["set"] == p} for p in SETS}
    return Generation(EVERY, views)


# Whether the generations may be compared


def apart(
    a: Generation, b: Generation, steps: Sequence[int], limits: Mapping[str, float]
) -> Row:
    """The largest differences of the errors after these steps, or with none of the scored
    ends, in the views of ``a``. The scenes are not here, so this is a necessary sign only.
    """
    found = []
    for part, views in a.views.items():
        for name, row in views.items():
            other = b.views[part][name]
            pairs = [
                (f"{name}、{k} ステップ目", *(r["steps"][k - 1] for r in (row, other)))
                for k in steps
            ] or [(name, row, other)]
            for view, x, y in pairs:
                both = {k: (x["metrics"][k], y["metrics"][k]) for k in limits}
                if any((p is None) != (q is None) for p, q in both.values()):
                    raise ValueError(f"{view}: other labels")
                gap = {
                    k: 0.0 if p is None else abs(p - q) for k, (p, q) in both.items()
                }
                found.append(dict(view=view, **gap))
    what = f"{a.sampler.name} and {b.sampler.name}"
    checked = require_same(found, what, limits)
    return checked | dict(same=not any(checked["largest"].values()))


def require_kin(summaries: Mapping[str, Row]) -> None:
    """All of the same weights, inputs and teacher."""
    first, *others = summaries.items()
    for name, summary in others:
        wrong = [k for k in SAME if summary[k] != first[1][k]]
        its, right = summary["dataset"], first[1]["dataset"]
        wrong += [k for k in VERSIONS if its[k] != right[k]]
        if wrong:
            raise ValueError(f"{name}: other than {first[0]} in {', '.join(wrong)}")


# What is measured


def mean_of(x: Vector) -> Row:
    """Of one number for each clip."""
    return dict(mean=float(x.mean()), ci95=interval(x), rallies=len(x))


def share(after: Vector, reading: Vector) -> Row:
    """The ratio of the two mean gains. Without a gain there is nothing to have a share
    of, and draws of the clips without one leave no interval."""
    gain, nothing = float(reading.mean()), None
    span: list[float] | None = None
    if len(reading) > 1:
        draws = shares(len(reading))
        below = draws @ reading
        nothing = int((below <= 0).sum())
        if not nothing:
            bounds = np.asarray(np.quantile(draws @ after / below, [0.025, 0.975]))
            span = [float(q) for q in bounds]
    return dict(
        gain=gain,
        kept=float(after.mean()),
        mean=float(after.mean()) / gain if gain > 0 else None,
        ci95=span if gain > 0 else None,
        rallies=len(reading),
        draws_without_gain=nothing,
    )


def kept(drawn: Generation, without: Generation) -> Row:
    """What stays of the gains, by set, error and reading step."""
    result: Row = {}
    for part in SETS:
        result[part] = {}
        for key in PLACES:
            gain = without.curve(part, key) - drawn.curve(part, key)
            reading, after = gain[:, [k - 1 for k in READ]], gain[:, [*READ]]
            result[part][key] = {
                str(k): share(after[:, i], reading[:, i]) for i, k in enumerate(READ)
            } | {ALL: share(after.sum(1), reading.sum(1))}
    return result


def differences(
    a: Callable[[str, str], Vector], b: Callable[[str, str], Vector]
) -> Row:
    """Of the ends of two generations, over the clips."""
    return {p: {k: mean_of(a(p, k) - b(p, k)) for k in SHOWN} for p in SETS}


def curves(
    made: Sequence[Generation], names: Mapping[str, Sequence[str]] | None
) -> Row:
    """The mean errors after every step, by set and generation."""
    result: Row = {}
    for part in SETS:
        only = None if names is None else names[part]
        result[part] = {
            g.sampler.name: {
                key: [mean_of(x) for x in g.curve(part, key, only).T] for key in SHOWN
            }
            for g in made
        }
    return result


def against(a: Generation, b: Generation, names: Mapping[str, Sequence[str]]) -> Row:
    """The differences after every step in these views, by set and error."""
    return {
        part: {
            key: [
                mean_of(x)
                for x in (
                    a.curve(part, key, names[part]) - b.curve(part, key, names[part])
                ).T
            ]
            for key in SHOWN
        }
        for part in SETS
    }


# The rules of E035.md


def where_it_goes(written: Row) -> Row:
    """By what stays in the pelvis over the three readings, in both matches."""
    found = {part: written[part]["pelvis_m"][ALL]["mean"] for part in SETS}
    if None in found.values():
        return dict(cause=None, share=found)
    if all(x >= STATE for x in found.values()):
        cause = "state"
    elif all(x <= TAUGHT for x in found.values()):
        cause = "taught"
    else:
        cause = "both"
    return dict(cause=cause, share=found)


def two_curves(gap: Row) -> Row:
    """Whether a step that has read a drawing is where that of the registered generation
    is, whatever was drawn before. By set and error, from the intervals of the three."""
    found: Row = {}
    for part in SETS:
        found[part] = {}
        for key in PLACES:
            spans = [gap[part][key][k - 1]["ci95"] for k in READ]
            if None in spans:
                found[part][key] = None
            elif all(low >= -NEAR and high <= NEAR for low, high in spans):
                found[part][key] = "two"
            elif any(high < -NEAR for _, high in spans):
                found[part][key] = "adds_up"
            else:
                found[part][key] = "open"
    return found


def guess(
    title: str, part: str, key: str, value: float, low: float, high: float
) -> Row:
    return dict(
        guess=title, set=part, metric=key, value=value, right=low <= value <= high
    )


def of_the_ends(made: Mapping[Sampler, Generation], result: Row) -> list[Row]:
    """The predictions for ``LAST`` and ``WRITTEN``."""
    ranges = {
        VAL: dict(pelvis_m=(0.36, 0.39), ball_m=(0.64, 0.67)),
        HELD_OUT: dict(pelvis_m=(0.255, 0.275), ball_m=(0.42, 0.44)),
    }
    found = []
    for part in SETS:
        if LAST in made:
            for key, (low, high) in ranges[part].items():
                value = float(made[LAST].end(part, key).mean())
                title = f"「最後に 1 回」の最後が {low:g}〜{high:g} m"
                found.append(guess(title, part, key, value, low, high))
            pose = result["ends"]["last_minus_main"][part]["mpjpe_mm"]["mean"]
            title = "「最後に 1 回」と主の MPJPE の差が ±1 mm"
            found.append(guess(title, part, "mpjpe_mm", pose, -1, 1))
        if WRITTEN in made:
            gap = result["ends"]["written_minus_main"][part]["pelvis_m"]["mean"]
            better = -100 * gap / float(made[REGISTERED].end(part, "pelvis_m").mean())
            title = "「書き込み」の最後の骨盤が、主より 0〜5% 良い（%）"
            found.append(guess(title, part, "pelvis_m", better, 0, 5))
    return found


def of_the_curves(result: Row, some: bool) -> list[Row]:
    """The predictions for ``GEOMETRY_ONLY`` and ``EVERY``. The value is the one furthest
    from what was expected."""
    unread = [k for k in range(1, REGISTERED.steps + 1) if k not in READ]
    found = []
    for part in SETS:
        for key in PLACES:
            gap = [x["mean"] for x in result["geometry_minus_main"][part][key]]
            title = "読まないステップで、「Geometry だけ」と主の差が ±2 cm"
            far = max((gap[k - 1] for k in unread), key=abs)
            found.append(guess(title, part, key, far, -NEAR, NEAR))
            title = "読んだ次のステップで、「Geometry だけ」が主より 0〜2 cm 悪い"
            after = [gap[k] for k in READ]
            far = max(after, key=lambda x: abs(x - NEAR / 2))
            found.append(guess(title, part, key, far, 0, NEAR))
            if not some:
                continue
            gap = [x["mean"] for x in result["every_minus_main"][part][key]]
            title = "5・9・13 ステップ目で、「毎ステップ描く」と主の差が ±1.5 cm"
            far = max((gap[k - 1] for k in READ), key=abs)
            found.append(guess(title, part, key, far, -0.015, 0.015))
            title = "2 ステップ目から、「毎ステップ描く」が主の読まないステップより下"
            far = max(gap[k - 1] for k in unread if k > 1)
            found.append(guess(title, part, key, far, -np.inf, -1e-9))
            its = result["same_views"][part]
            end = its[EVERY.name][key][-1]["mean"]
            lower = its[REGISTERED.name][key][READ[-1] - 1]["mean"] - end
            title = "「毎ステップ描く」の最後が、主の 13 ステップ目より 0.5〜2.5 cm 下"
            found.append(guess(title, part, key, lower, 0.005, 0.025))
    return found


def summarize(run: Path, geometry: Path, causes: Path, *, partial: bool) -> Row:
    places = dict(run=run, geometry=geometry, causes=causes)
    summaries = {
        name: json_object((path / "summary.json").read_bytes(), name)
        for name, path in places.items()
    }
    require_kin(summaries)
    new = summaries["causes"]
    if new["planned"] != [s.name for group in CAUSES for s in group]:
        raise ValueError(f"{causes}: planned other generations")
    done = [s for group in CAUSES for s in group if s.name in new["result"]]
    if len(done) != len(new["planned"]) and not partial:
        raise ValueError(f"{causes}: only {len(done)} generations: --partial?")

    first, first_every = read(run, REGISTERED), read(run, EVERY)
    main, alone = read(geometry, REGISTERED), read(geometry, GEOMETRY_ONLY)
    made = {s: read(causes, s) for s in done}
    for g in (first_every, main, alone, *made.values()):
        if any(g.views[p].keys() != first.views[p].keys() for p in SETS):
            raise ValueError(f"{g.sampler.name}: other views than in {run}")
    some = None
    if (causes / EVERY.name / SOME).exists():
        some = read_some(causes, new["some"]["views"], partial)
        if not all(some.views.values()):  # not yet one of each match
            some = None
    if some is None and not partial:
        raise ValueError(f"{causes}: nothing of {EVERY.name}")

    whole = range(1, REGISTERED.steps + 1)
    checks = dict(main_again=apart(main, first, whole, ACROSS))
    alike = {LAST: (alone, 15), ALONE: (alone, READ[0]), WRITTEN: (main, READ[0])}
    for sampler, its in made.items():
        known, steps = alike[sampler]
        checks[sampler.name] = apart(its, known, whole[:steps], ACROSS)
    if WRITTEN in made and ALONE in made:
        both = made[WRITTEN], made[ALONE]
        checks["before_any_drawing"] = apart(*both, whole[: READ[0] - 1], LIMITS)
    if some:
        checks[EVERY.name] = apart(some, first_every, (), ACROSS)

    ends = {
        name: differences(made[a].end, b.end)
        for name, a, b in (
            ("last_minus_main", LAST, first),
            ("written_minus_main", WRITTEN, first),
            ("last_minus_every", LAST, first_every),
        )
        if a in made
    }
    result: Row = dict(
        runs={
            name: dict(
                commit=s["commit"],
                job=s.get("job"),
                summary_sha256=file_sha256(places[name] / "summary.json"),
            )
            for name, s in summaries.items()
        },
        source={k: new[k] for k in SAME if k != "config"},
        replicates=REPLICATES,
        bootstrap_seed=BOOTSTRAP_SEED,
        labels={s.name: label for s, label in LABELS.items()},
        planned_views=len(new["some"]["views"]),
        checks=checks,
        views={p: len(first.views[p]) for p in SETS},
        kept=dict(main=kept(main, alone)),
        ends=ends,
        end_scores={
            g.sampler.name: {
                p: {k: mean_of(g.end(p, k)) for k in SHOWN} | dict(seconds=g.seconds(p))
                for p in SETS
            }
            for g in (first, first_every, *made.values())
        },
        all_views=curves((main, alone, *made.values()), None),
        geometry_minus_main=against(alone, main, {p: [*first.views[p]] for p in SETS}),
    )
    verdict: Row = {}
    if WRITTEN in made:
        result["kept"]["written"] = kept(made[WRITTEN], made[ALONE])
        verdict["where_it_goes"] = where_it_goes(result["kept"]["written"])
    if some:
        names = {p: [*some.views[p]] for p in SETS}
        shown = [main, alone, some, *([made[LAST]] if LAST in made else [])]
        result |= dict(
            some_views={p: len(names[p]) for p in SETS},
            same_views=curves(shown, names),
            every_minus_main=against(some, main, names),
        )
        if sum(result["some_views"].values()) == result["planned_views"]:
            verdict["two_curves"] = two_curves(result["every_minus_main"])
    guesses = of_the_ends({REGISTERED: first, **made}, result)
    guesses += of_the_curves(result, some is not None)
    return result | dict(verdict=verdict, guesses=guesses)


# What is written


def percent(cell: Row) -> str:
    if cell["mean"] is None:
        return f"–（直後の改善が {100 * cell['gain']:.1f} cm で、割合にならない）"
    text = f"{100 * cell['mean']:.0f}%"
    if cell["ci95"]:
        low, high = cell["ci95"]
        return f"{text} [{100 * low:.0f}, {100 * high:.0f}]"
    if cell["draws_without_gain"]:
        return (
            f"{text}（{cell['draws_without_gain']} 回の再抽出で改善がなく、区間なし）"
        )
    return text


def verdicts(result: Row) -> list[str]:
    lines, found = [], result["verdict"]
    if "where_it_goes" in found:
        its = found["where_it_goes"]
        text = {
            None: "決められない（直後の改善がない）",
            "state": "「状態に少ししか書かれない」が主な原因",
            "taught": "「直した推定を信じる事を、学習で教えていない」が主な原因",
            "both": "両方",
        }[its["cause"]]
        parts = result["kept"]["written"]
        said = "、".join(
            f"{TITLES[p]} {percent(parts[p]['pelvis_m'][ALL])}" for p in SETS
        )
        lines.append(
            f"- **直しが戻る原因: {text}。** 「書き込み」で残った骨盤: {said}。"
        )
    else:
        lines.append("- 直しが戻る原因: 「書き込み」の生成がないので、判定しない。")
    if "two_curves" in found:
        words = {
            None: "決められない",
            "two": "2 本の曲線（±2 cm 以内）",
            "adds_up": "直しは積み上がる（2 cm より下）",
            "open": "どちらとも言えない",
        }
        lines.append("- **5・9・13 ステップ目で、「毎ステップ描く」は主と同じ所か:**")
        lines += [
            f"  - {TITLES[p]}、{name}: {words[found['two_curves'][p][key]]}"
            for p in SETS
            for name, key in (("球", "ball_m"), ("骨盤", "pelvis_m"))
        ]
    else:
        lines.append("- 2 本の曲線か: 59 視点がそろっていないので、判定しない。")
    return [*lines, ""]


def table(cells: Row, samplers: Sequence[str], labels: Row, key: str) -> list[str]:
    """The curves of one error, a row for every step."""
    digits = next(d for _, k, d in COLUMNS if k == key)
    lines: list[str] = grid(
        ["ステップ", *(labels[s] for s in samplers)],
        (
            [
                f"**{k}**" if k in READ else str(k),
                *(f"{cells[s][key][k - 1]['mean']:.{digits}f}" for s in samplers),
            ]
            for k in range(1, REGISTERED.steps + 1)
        ),
    )
    return lines


def of_set(part: str, result: Row) -> list[str]:
    labels, ends = result["labels"], result["end_scores"]
    clips = ends[REGISTERED.name][part]["pelvis_m"]["rallies"]
    heads = [head for head, _, _ in COLUMNS]

    def row(title: str, cells: Row, sign: bool = False) -> list[str]:
        return [title, *(number(cells[k], d, clips, sign) for _, k, d in COLUMNS)]

    lines = [f"## {TITLES[part]}（{clips} クリップ、{result['views'][part]} 視点）", ""]
    lines += ["### 残った割合", ""]
    kinds = dict(main="主と「Geometry だけ」", written="「書き込み」とその描画なし")
    lines += grid(
        ["", *(f"{k} → {k + 1}" for k in READ), "3 回の合計"],
        (
            [
                f"{title}、{name}",
                *(percent(result["kept"][kind][part][key][str(k)]) for k in READ),
                percent(result["kept"][kind][part][key][ALL]),
            ]
            for kind, title in kinds.items()
            if kind in result["kept"]
            for name, key in (("球", "ball_m"), ("骨盤", "pelvis_m"))
        ),
    )
    lines += ["### 最後の値", ""]
    lines += grid(
        ["生成", *heads, "秒／視点"],
        (
            [*row(labels[s], its[part]), f"{its[part]['seconds']:.1f}"]
            for s, its in ends.items()
        ),
    )
    names = dict(
        last_minus_main="最後に 1 回 − 主",
        written_minus_main="書き込み − 主",
        last_minus_every="最後に 1 回 − 毎ステップ描く",
    )
    lines += ["対の差（負なら前の方が良い）:", ""]
    lines += grid(
        ["", *heads],
        (row(names[k], its[part], sign=True) for k, its in result["ends"].items()),
    )
    for name, key, _ in COLUMNS[:3]:
        cells = result["all_views"][part]
        lines += [f"### ステップごとの{name}、全視点", ""]
        lines += table(cells, [*cells], labels, key)
        if "same_views" in result:
            cells = result["same_views"][part]
            count = result["some_views"][part]
            lines += [f"### ステップごとの{name}、同じ {count} 視点", ""]
            lines += table(cells, [*cells], labels, key)
    if "every_minus_main" in result:
        gap = result["every_minus_main"][part]
        lines += ["### 読むステップでの差（毎ステップ描く − 主、同じ視点）", ""]
        lines += grid(
            ["", *map(str, READ)],
            (
                [name, *(number(gap[key][k - 1], 3, clips, sign=True) for k in READ)]
                for name, key in (("球 m", "ball_m"), ("骨盤 m", "pelvis_m"))
            ),
        )
    return lines


def markdown(result: Row) -> str:
    lines = [
        "# 描き直しの直しが、次のステップで戻る原因",
        "",
        "- 平均は、クリップの中の視点を平均してから、クリップで平均した値。[ ] はクリップを"
        "再抽出した 95% 区間。2 つの試合は合わせて平均しない。",
        "- 残った割合: 読んだ次のステップの改善 ÷ 読んだステップの改善。改善は、同じ作りで"
        "描かない生成との差。平均の比で、比の平均ではない。",
        "- 主の最後の値は、先の評価のジョブの値。ステップごとの主と「Geometry だけ」は、描き直しだけを"
        "外したジョブの値。",
        "- 001 の val と 006 で見つけた事なので、良い生成があっても「検証で選んだ生成」。",
        "- 太字のステップで、主は描いた映像を読む。",
        "",
    ]
    if "some_views" in result:
        count = sum(result["some_views"].values())
        if count < result["planned_views"]:
            lines += [
                f"**「毎ステップ描く」は途中まで: {result['planned_views']} 視点のうち {count}。**",
                "",
            ]
    lines += ["## 登録した判定", "", *verdicts(result)]
    lines += ["## 予想が当たったか", ""]
    names = {key: head.split()[0] for head, key, _ in COLUMNS}
    lines += grid(
        ["予想", "試合", "指標", "値", ""],
        (
            [
                g["guess"],
                TITLES[g["set"]],
                names[g["metric"]],
                f"{g['value']:.3f}",
                "当たり" if g["right"] else "外れ",
            ]
            for g in result["guesses"]
        ),
    )
    for part in SETS:
        lines += of_set(part, result)
    lines += ["## 同じはずの生成の確かめ", ""]
    titles = {
        "main_again": "主、2 つのジョブ、全部のステップ",
        "before_any_drawing": "「書き込み」の 2 つ、描く前の 4 ステップ、同じジョブ",
        LAST.name: "「最後に 1 回」と「Geometry だけ」、1〜15 ステップ目",
        ALONE.name: "「書き込み、描画なし」と「Geometry だけ」、1〜5 ステップ目",
        WRITTEN.name: "「書き込み」と主、1〜5 ステップ目",
        EVERY.name: "「毎ステップ描く」の最後、2 つのジョブ",
    }
    for name, found in result["checks"].items():
        text = "全部同じ" if found["same"] else f"誤差の違いの最大は {gaps(found)}"
        lines.append(f"- {titles[name]}（{found['compared']} か所）: {text}。")
    return "\n".join([*lines, ""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--causes", type=Path, required=True)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.run, args.geometry, args.causes, partial=args.partial)
    with publish(args.output) as pending:
        save_json(result, pending / "causes.json")
        (pending / "causes.md").write_text(markdown(result))


if __name__ == "__main__":
    main()
