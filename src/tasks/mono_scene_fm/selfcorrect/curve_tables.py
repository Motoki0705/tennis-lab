"""The curves of ``curves.py`` over the updates, and what they say about E035. CPU only.

Views are averaged within their clip, and then the clips. A difference is that of the same
views with the same noise. ``REFERENCE`` is the number of updates that it is from. The four
sets are never averaged with one another.

``--geometry`` is the evaluation of the last weights with ``GEOMETRY_ONLY``. Its errors
have to be those of the last weights here within ``steps.ACROSS``, or nothing is written.

A job that has ended early needs ``--partial``: the tables say how many views they have,
and there is no verdict. E035.md has fixed the rules of the verdicts before the job.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.input_files import file_sha256, json_object
from src.utils.io import load_json, save_json

from ..evaluation.compare import BOOTSTRAP_SEED, REPLICATES
from ..evaluation.metrics import PRIMARY
from ..evaluation.report import aggregate
from ..features.inputs import Row
from ..generate_dataset.dataset import publish
from .curves import CHECK, TIMES, VIEWS
from .score import GEOMETRY_ONLY
from .steps import ACROSS, SIGHT, require_same
from .steps_summary import gaps
from .summary import grid

REFERENCE, LAST = "20000", "50000"
VAL, HELD_OUT = "match_001", "match_006"
TAUGHT = "taught_001", "taught_others"
TITLES = {
    VAL: "001 の val（検証に使った視点）",
    HELD_OUT: "006（学習にも検証にも使っていない試合）",
    TAUGHT[0]: "001 の学習に使った視点",
    TAUGHT[1]: "ほかの 5 試合の学習に使った視点",
}
# What the errors of the same scenes differ by, on the GPU and rounded here, and on the CPU
# there. No other generation comes so close in every view.
ROUNDING = dict(ball_m=1e-5, pelvis_m=1e-5, mpjpe_mm=1e-3)
LATE = (0.5, 0.75, 0.9)
NAMES = dict(
    first="1 回目の損失",
    second="2 回目の損失",
    ball_m="球",
    pelvis_m="骨盤",
    mpjpe_mm="MPJPE",
)
MEAN = "mean"  # over the times, of a view
STEPS = dict(first="1 ステップ目の推定", end="最後の 3D")
PREDICTIONS = dict(first="1 回目", second="戻した 2 回目")
KINDS = dict(raw="学習中の生の重み", ema="EMA 0.999")
ERRORS = (
    ("球 m", "ball_m", 3),
    ("球の視線方向 m", "ball_depth_m", 3),
    ("球の直交方向 m", "ball_across_m", 3),
    ("球 px", "ball_px", 1),
    ("骨盤 m", "pelvis_m", 3),
    ("骨盤の視線方向 m", "pelvis_depth_m", 3),
    ("骨盤の直交方向 m", "pelvis_across_m", 3),
    ("骨盤 px", "pelvis_px", 1),
    ("MPJPE mm", "mpjpe_mm", 1),
    ("教師の体型で mm", "mpjpe_teacher_shape_mm", 1),
    ("平均の体型で mm", "mpjpe_mean_shape_mm", 1),
    ("22関節 px", "smpl22_px", 1),
)
PARTS = (
    ("全体", "total", 3),
    ("球", "ball", 3),
    ("骨盤", "pelvis", 3),
    ("向き", "root", 3),
    ("体の姿勢", "body", 3),
    ("体型", "static", 3),
    ("投影、球", "projection_ball", 4),
    ("投影、骨盤", "projection_pelvis", 4),
    ("FK", "fk", 4),
)
NOTES = (
    "平均は、クリップの中の視点を平均してから、クリップで平均した値。"
    f"**太字**は、{int(REFERENCE):,} 更新との対応つきの差の 95% 区間が 0 を含まない値で、"
    "▲ は悪い、▽ は良い。",
    "多くの値を並べているので、印の一部は偶然でも付く。印の数で読まない。",
    "001 の val は、検証の損失を見て更新を選んだ視点と同じ。主の値は 50,000 更新のまま変えない。",
    f"{SIGHT}ここの表と `curves.json` も「視線方向」の値。",
    "損失の成分は、体型だけが 0.1 倍された後の値。投影と FK は掛ける前の値で、全体には 0.5 倍と 40 倍で入る。"
    "検証の記録とは時刻の引き方が違う。",
)


def times_of(name: str) -> tuple[float, ...]:
    """The second prediction needs a first one to look at."""
    times: tuple[float, ...] = TIMES if name == "first" else TIMES[1:]
    return times


def key_of(kind: str, name: str, what: str, value: str, time: float | str) -> str:
    return f"{kind}/{name}/{what}/{value}@{time}"


def flat(found: Row) -> Row:
    """All numbers of one view and one checkpoint by name. The mean over the times is
    missing where one of them is."""
    result = {
        f"generation/{step}/{key}": value
        for step, errors in found["generation"].items()
        for key, value in errors.items()
    }
    for kind in KINDS:
        for name in PREDICTIONS:
            for what, values in found[kind][name].items():
                for value, row in values.items():
                    for time, x in zip(times_of(name), row, strict=True):
                        result[key_of(kind, name, what, value, time)] = x
                    mean = None if None in row else float(np.mean(row))
                    result[key_of(kind, name, what, value, MEAN)] = mean
    return result


@lru_cache
def shares(clips: int) -> NDArray[np.float64]:
    """How much of a mean each clip is in the draws of ``compare.interval95``."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    index = rng.integers(0, clips, size=(REPLICATES, clips))
    count = np.zeros((REPLICATES, clips))
    np.add.at(count, (np.arange(REPLICATES)[:, None], index), 1)
    return count / clips


def interval(x: NDArray[np.float64]) -> list[float] | None:
    """``compare.interval95``, for some ten thousand means of as many clips."""
    if len(x) < 2:
        return None
    bounds = np.asarray(np.quantile(shares(len(x)) @ x, [0.025, 0.975]))
    return [float(q) for q in bounds]


def difference(left: Row, right: Row) -> Row:
    """Of every number, over the clips that have it in both."""
    if left.keys() != right.keys():
        raise ValueError("Expected the same clips with all weights")
    result = {}
    for key in next(iter(left.values())):
        both = [(left[c][key], right[c][key]) for c in left]
        x = np.array([a - b for a, b in both if None not in (a, b)], np.float64)
        mean = float(x.mean()) if len(x) else None
        result[key] = dict(mean=mean, ci95=interval(x), rallies=len(x))
    return result


def tabulate(rows: Sequence[Row], updates: Iterable[str]) -> Row:
    """One set. ``updates`` are those of every row."""
    scores: Row = {}
    for name in updates:
        found = [dict(clip=r["clip"], metrics=flat(r["updates"][name])) for r in rows]
        scores[name] = aggregate(found)
    against = scores[REFERENCE]["clips"]
    return dict(
        views=len(rows),
        clips=len(against),
        scores={k: v["mean"] for k, v in scores.items()},
        differences={
            name: difference(score["clips"], against)
            for name, score in scores.items()
            if name != REFERENCE
        },
    )


def worse(row: Row) -> bool:
    """Of an error or a loss: the whole interval is above zero."""
    return row["ci95"] is not None and row["ci95"][0] > 0


def better(row: Row) -> bool:
    return row["ci95"] is not None and row["ci95"][1] < 0


def not_seen_in_metres(change: Row) -> list[Row]:
    """The late times where the loss of a prediction has gone up, and whether an error of
    the same estimates in metres has."""
    found = []
    for name in PREDICTIONS:
        for time in LATE:
            if worse(change[key_of("raw", name, "loss", "total", time)]):
                errors = [
                    key
                    for key in PRIMARY
                    if worse(change[key_of("raw", name, "error", key, time)])
                ]
                found.append(dict(prediction=name, time=time, worse_errors=errors))
    return found


def decide(sets: Mapping[str, Row]) -> Row:
    """(a), (e) and the late times, by the rules of E035.md. The rest of its hypotheses
    needs the estimates of the main evaluation."""
    change = {name: found["differences"][LAST] for name, found in sets.items()}

    def loss(part: str, name: str, time: float | str) -> Row:
        row: Row = change[part][key_of("raw", name, "loss", "total", time)]
        return row

    learned = {
        part: {name: better(loss(part, name, MEAN)) for name in PREDICTIONS}
        | {key: better(change[part][f"generation/end/{key}"]) for key in PRIMARY}
        for part in TAUGHT
    }
    forgot = {name: worse(loss(VAL, name, MEAN)) for name in PREDICTIONS}
    start = loss(VAL, "first", 0.0)["mean"]
    late = {str(time): worse(loss(VAL, "first", time)) for time in LATE}
    guess = {key: worse(change[VAL][f"generation/first/{key}"]) for key in PRIMARY}
    return dict(
        a=dict(
            holds=all(all(x.values()) for x in learned.values())
            and any(forgot.values()),
            taught_better=learned,
            val_loss_worse=forgot,
        ),
        e=dict(
            holds=start <= 0 and all(late.values()) and not any(guess.values()),
            loss_at_0=start,
            late_loss_worse=late,
            first_estimate_worse=guess,
        ),
        late_times={part: not_seen_in_metres(change[part]) for part in change},
    )


def same_generation(rows: Sequence[Row], geometry: Path) -> Row:
    """The errors of the last weights, against those that another job has scored. This job
    keeps no scenes, so ``same`` can only say that the errors are."""
    apart = []
    for part in (VAL, HELD_OUT):
        views = load_json(geometry / GEOMETRY_ONLY.name / part / "views.json")
        scored = {f"{v['clip']}-{v['camera']}.npz": v for v in views}
        for row in (r for r in rows if r["set"] == part):
            its, own = scored[row["view"]], row["updates"][LAST]["generation"]
            scored_at = dict(first=its["steps"][0]["metrics"], end=its["metrics"])
            for step, errors in scored_at.items():
                pairs = {k: (own[step][k], errors[k]) for k in ACROSS}
                if any((a is None) != (b is None) for a, b in pairs.values()):
                    raise ValueError(f"{row['view']}: other labels than in {geometry}")
                view = f"{row['view'].removesuffix('.npz')}、{STEPS[step]}"
                apart.append(
                    dict(view=view)
                    | {
                        k: 0.0 if a is None else abs(a - b)
                        for k, (a, b) in pairs.items()
                    }
                )
    found = require_same(apart, f"The generation of {geometry}", ACROSS)
    return found | dict(
        same=all(found["largest"][k] <= limit for k, limit in ROUNDING.items())
    )


def read(directory: Path, partial: bool) -> tuple[list[Row], Row, Row]:
    """The rows of all views, what the job was and its check against the log."""
    about, check = (
        json_object((directory / name).read_bytes(), name)
        for name in ("about.json", CHECK)
    )
    if not check["passed"]:
        raise ValueError("The losses of this job are not those of the training's log")
    lines = (directory / VIEWS).read_text().split("\n")
    if lines[-1]:  # it was being written when the job ended
        if not partial:
            raise ValueError(f"The last line of {VIEWS} has no end")
        print("Left out: the line without an end")
    rows = [json_object(line.encode(), VIEWS) for line in lines[:-1]]
    if [r["view"] for r in rows] != about["order"][: len(rows)]:
        raise ValueError(f"{VIEWS} has other views than the job was to measure")
    if not partial and len(rows) != len(about["order"]):
        raise ValueError(f"Only {len(rows)} of {len(about['order'])} views: --partial?")
    updates = [str(w["updates"]) for w in about["plan"]["weights"]]
    if any([*r["updates"]] != updates for r in rows):
        raise ValueError("A view without some of the weights")
    return rows, about, check


def marked(found: Row, name: str, key: str, digits: int) -> str:
    value = found["scores"][name][key]
    if value is None:
        return "–"
    text = f"{value:.{digits}f}"
    if name == REFERENCE:
        return text
    change = found["differences"][name][key]
    sign = "▲" if worse(change) else "▽" if better(change) else ""
    return f"**{text}** {sign}" if sign else text


def curve(found: Row, columns: Sequence[tuple[str, str, int]]) -> list[str]:
    """A row for every checkpoint."""
    lines: list[str] = grid(
        ["更新", *(head for head, _, _ in columns)],
        (
            [
                f"{int(n):,}",
                *(marked(found, n, key, digits) for _, key, digits in columns),
            ]
            for n in found["scores"]
        ),
    )
    return lines


def signed(row: Row, digits: int, scale: float = 1) -> str:
    """A cell of a difference. It is bold where the interval leaves out zero."""
    if row["mean"] is None:
        return "–"
    low, high = row["ci95"] or (float("nan"),) * 2
    mean, low, high = (f"{scale * x:+.{digits}f}" for x in (row["mean"], low, high))
    text = f"{mean} [{low}, {high}]"
    return f"**{text}**" if worse(row) or better(row) else text


def changes(found: Row, name: str) -> list[str]:
    """From ``REFERENCE`` to ``LAST`` at every time, with the live weights."""
    change = found["differences"][LAST]
    shown = (("損失の全体", "loss", "total", 3),) + tuple(
        (head, "error", key, digits) for head, key, digits in ERRORS if key in PRIMARY
    )
    lines: list[str] = grid(
        ["`s`", *(head for head, *_ in shown)],
        (
            [
                f"{time:g}",
                *(
                    signed(change[key_of("raw", name, what, key, time)], digits)
                    for _, what, key, digits in shown
                ),
            ]
            for time in times_of(name)
        ),
    )
    return lines


def verdict(found: Row) -> list[str]:
    a, e = found["a"], found["e"]

    def listed(values: Mapping[str, bool]) -> str:
        return "、".join(
            f"{NAMES.get(k, k)} {'○' if v else '×'}" for k, v in values.items()
        )

    lines = [
        f"- **(a) 学習データを覚えた: {'合う' if a['holds'] else '合わない'}。**",
        *(
            f"  - {TITLES[part]}で 50,000 の方が良い: {listed(row)}"
            for part, row in a["taught_better"].items()
        ),
        f"  - 001 の val の損失が悪い: {listed(a['val_loss_worse'])}",
        f"- **(e) 悪くなったのは `s>0` だけ: {'合う' if e['holds'] else '合わない'}。**",
        f"  - 001 の val の `s=0` の損失の差: {e['loss_at_0']:+.4f}",
        f"  - `s` ごとの 1 回目の損失が悪い: {listed(e['late_loss_worse'])}",
        f"  - 1 ステップ目の推定の誤差が増えた: {listed(e['first_estimate_worse'])}",
        "- 損失が上がった大きい `s` で、同じ推定の誤差（m・mm）が増えたか:",
    ]
    for part, rows in found["late_times"].items():
        for row in rows:
            seen = "、".join(NAMES[key] for key in row["worse_errors"])
            text = (
                f"増えた（{seen}）"
                if seen
                else "損失の上昇は、位置の誤差としては見えない"
            )
            where = f"{PREDICTIONS[row['prediction']]}、`s`={row['time']:g}"
            lines.append(f"  - {TITLES[part]}、{where}: {text}")
        if not rows:
            lines.append(f"  - {TITLES[part]}: 損失が上がった点はない")
    return [*lines, ""]


def checked(result: Row) -> list[str]:
    log = result["log"]
    looser = "、".join(
        f"`{k}` は {100 * v:g}%" for k, v in log["limit"]["relative_of"].items()
    )
    lines = [
        f"- 学習の記録の損失: 差は、最大で許す差の {log['share_of_the_limit']:.2g} 倍"
        f"（{int(log['worst_in']):,} 更新の `{log['worst']}`）。許す差は、記録の値の "
        f"{100 * log['limit']['relative']:g}%（{looser}）。"
    ]
    last, found = f"{int(LAST):,}", result["generation"]
    text = "**していない**（`--geometry` を渡していない）。"
    if found is not None:
        text = f"視点の誤差の違いの最大は {gaps(found)}。"
        text = (
            f"同じ。{text}違いは計算の丸めの範囲"
            if found["same"]
            else f"**同じではない。** {text}許す差の中なので、続けた"
        ) + "。3D を残さないジョブなので、ビット単位ではなく誤差で比べた。"
    return [*lines, f"- {last} 更新の生成と、「Geometry だけ」の評価: {text}"]


def markdown(result: Row) -> str:
    planned = result["planned_views"]
    counted = sum(found["views"] for found in result["sets"].values())
    lines = ["# 5,000 更新ごとの重み 10 個の曲線", "", *(f"- {n}" for n in NOTES), ""]
    if counted < planned:
        lines += [f"**途中まで: {planned} 視点のうち {counted}。判定はしない。**", ""]
    lines += ["照合:", "", *checked(result), ""]
    if result["verdict"]:
        lines += ["## 登録した判定", "", *verdict(result["verdict"])]
    for part, found in result["sets"].items():
        size = f"{found['clips']} クリップ、{found['views']} 視点"
        lines += [f"## {TITLES[part]}（{size}）", ""]
        for step, title in STEPS.items():
            columns = [(h, f"generation/{step}/{k}", d) for h, k, d in ERRORS]
            lines += [f"### 生成、{title}（EMA 0.999）", "", *curve(found, columns)]
        for kind, weights in KINDS.items():
            for name, title in PREDICTIONS.items():
                columns = [
                    (h, key_of(kind, name, "loss", k, MEAN), d) for h, k, d in PARTS
                ] + [
                    (f"全体、`s`={t:g}", key_of(kind, name, "loss", "total", t), 3)
                    for t in times_of(name)
                ]
                head = f"### 損失、{title}（{weights}）。成分は `s` の平均"
                lines += [head, "", *curve(found, columns)]
        for name, title in PREDICTIONS.items():
            head = f"### 20,000 から 50,000 への変化、{title}（生の重み）"
            lines += [head, "", *changes(found, name)]
    return "\n".join(lines)


def summarize(directory: Path, geometry: Path | None, partial: bool) -> Row:
    rows, about, check = read(directory, partial)
    updates = [str(w["updates"]) for w in about["plan"]["weights"]]
    grouped: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        grouped[row["set"]].append(row)
    sets = {part: tabulate(grouped[part], updates) for part in TITLES if grouped[part]}
    whole = len(rows) == len(about["order"])
    logged = check["updates"]
    worst_in = max(logged, key=lambda n: float(logged[n]["share_of_the_limit"]))
    return dict(
        about={k: about[k] for k in ("commit", "job", "source_run", "training_commit")},
        views_sha256=file_sha256(directory / VIEWS),
        log=dict(
            share_of_the_limit=check["share_of_the_limit"],
            limit=check["limit"],
            worst_in=worst_in,
            worst=logged[worst_in]["worst"],
        ),
        generation=None if geometry is None else same_generation(rows, geometry),
        planned_views=len(about["order"]),
        reference=REFERENCE,
        sets=sets,
        verdict=decide(sets) if whole else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="the outputs of the job")
    parser.add_argument("output", type=Path)
    parser.add_argument("--geometry", type=Path, help="outputs of the evaluation")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    result = summarize(args.directory, args.geometry, args.partial)
    with publish(args.output) as pending:
        save_json(result, pending / "curves.json")
        (pending / "curves.md").write_text(markdown(result))


if __name__ == "__main__":
    main()
