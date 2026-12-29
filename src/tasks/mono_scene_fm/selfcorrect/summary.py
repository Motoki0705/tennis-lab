"""The numbers of ``tables.json`` that a person compares, as Markdown.

The two sets have their own tables and are never averaged. Every value has its 95%
interval over the clips. Where a clip has no such time, the number of clips is beside it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from functools import partial

from ..allmatch.tables import FAILURES, FAILURES_IN, MATCH001
from ..features.inputs import Row
from .schedule import FREQUENCIES
from .score import REGISTERED

Column = tuple[str, str, int]  # its head, the measure and the digits
ERRORS: tuple[Column, ...] = (
    ("球 m", "ball_m", 3),
    ("骨盤 m", "pelvis_m", 3),
    ("MPJPE mm", "mpjpe_mm", 1),
)
IN_THE_IMAGE: tuple[Column, ...] = (
    ("球 px", "ball_px", 1),
    ("骨盤 px", "pelvis_px", 1),
    ("22関節 px", "smpl22_px", 1),
)
MOTION: tuple[Column, ...] = (
    ("骨盤の加速度の誤差 mm/フレーム²", "pelvis_accel_mm", 1),
    ("22関節の加速度の誤差 mm/フレーム²", "smpl22_accel_mm", 1),
    ("加速度の大きさ、教師の何倍（22関節）", "smpl22_accel_ratio", 2),
    ("動画上の震え px", "shake_px", 2),
    ("教師の震え px", "shake_teacher_px", 2),
)
METRICS = {key: (head, digits) for head, key, digits in ERRORS}
TITLES = {MATCH001: "match_001 の val"}
ABSENT = "–"


def grid(heads: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    marks = ["---", *["---:"] * (len(heads) - 1)]
    return [f"| {' | '.join(r)} |" for r in (heads, marks, *rows)] + [""]


def number(value: Row, digits: int, clips: int, sign: bool = False) -> str:
    """A cell of the scores or of the differences, over ``clips`` clips."""
    if value["mean"] is None:
        return ABSENT
    form = f"{'+' if sign else ''}.{digits}f"
    text = f"{value['mean']:{form}}"
    if value["ci95"] is not None:
        low, high = value["ci95"]
        text += f" [{low:{form}}, {high:{form}}]"
    return text if value["rallies"] == clips else f"{text}（{value['rallies']}本）"


def numbers(
    scores: Row, columns: Sequence[Column], clips: int, sign: bool = False
) -> list[str]:
    return [number(scores[key], digits, clips, sign) for _, key, digits in columns]


def swaps(names: Row) -> list[str]:
    """A swap counts once, not for both partners as in ``names``."""
    if not names["doubles"]:
        return [ABSENT, ABSENT]
    return [
        f"{names['changes_inside'] / 2:g}",
        f"{names['views_with_changes_inside']} / {names['doubles']}",
    ]


def spent(cost: Row) -> list[str]:
    return [
        f"{cost['seconds']:.1f}",
        f"{1000 * cost['seconds_per_frame']:.1f}",
        f"{cost['peak_allocated'] / 1e9:.1f}",
    ]


SPENT = ("秒/視点", "ミリ秒/時刻", "最大メモリ GB")


def generated(result: Row) -> list[tuple[str, str]]:
    """The names of the generated runs and what to call them, in the order to read."""
    regular = REGISTERED.drawings
    order = [regular, *(d for d in FREQUENCIES if d != regular)]
    runs = {name: r for name, r in result["runs"].items() if "drawings" in r}
    names = sorted(
        runs, key=lambda n: (order.index(runs[n]["drawings"]), runs[n]["steps"])
    )
    main = result["main"]
    return [
        (n, f"{runs[n]['steps']}・{runs[n]['drawings']}" + "（主）" * (n == main))
        for n in names
    ]


def of_set(name: str, result: Row) -> list[str]:
    main, found = result["main"], result["sets"][name]
    scores, differences = found["scores"], found["differences"]["scores"]
    cost = {run: parts[name] for run, parts in result["cost"].items()}
    clips = max(cell["rallies"] for cell in scores[main].values())
    counted = {
        part: sum(
            found["coverage"][f"{part}/{side}"]["scored"] for side in ("near", "far")
        )
        for part in ("ball_m", "pelvis_m")
    }
    made = generated(result)
    others = dict(made).keys() - {main}
    # As they were made: E005, E029, E029 after post2 and the registered one.
    compared = [*(run for run in scores if run not in {main, *others}), main]
    cells: Callable[..., list[str]] = partial(numbers, clips=clips)

    def heads(first: str, columns: Sequence[Column], *more: str) -> list[str]:
        return [first, *(head for head, *_ in columns), *more]

    text = [
        f"## {TITLES.get(name, name)}",
        "",
        f"{clips} クリップ・{found['views']} 視点。採点した時刻は、球 {counted['ball_m']:,}、"
        f"選手 {counted['pelvis_m']:,}（人ごと）。",
        "",
        "### 誤差",
        "",
        *grid(
            heads("条件", ERRORS),
            ([run, *cells(scores[run], ERRORS)] for run in compared),
        ),
    ]
    if len(compared) > 1:
        text += [
            f"差（{main} − 相手。負なら {main} が良い）:",
            "",
            *grid(
                heads("相手", ERRORS),
                (
                    [run, *cells(differences[f"{main} minus {run}"], ERRORS, sign=True)]
                    for run in compared[:-1]
                ),
            ),
        ]
    text += [
        "### 再投影の誤差",
        "",
        *grid(
            heads("条件", IN_THE_IMAGE),
            ([run, *cells(scores[run], IN_THE_IMAGE)] for run in compared),
        ),
        "### 動きと名前",
        "",
        *grid(
            heads(
                "条件", MOTION, "ID の入れ替わり（回）", "あった視点 / ダブルスの視点"
            ),
            (
                [run, *cells(scores[run], MOTION), *swaps(found["names"][run])]
                for run in compared
            ),
        ),
        "### 歩数と描画の頻度",
        "",
        *grid(
            heads("歩数・描画", ERRORS, *SPENT),
            (
                [title, *cells(scores[run], ERRORS), *spent(cost[run])]
                for run, title in made
            ),
        ),
        "差（主 − 相手。負なら主が良い）:",
        "",
        *grid(
            heads("相手", ERRORS),
            (
                [
                    title,
                    *cells(differences[f"{main} minus {run}"], ERRORS, sign=True),
                ]
                for run, title in made
                if run != main
            ),
        ),
        "### 主の生成の、歩ごとの推定",
        "",
        *grid(
            ["歩", "s", *(head for head, *_ in ERRORS), "見たもの"],
            (
                [
                    str(step["step"]),
                    f"{step['s']:.3f}",
                    *(f"{step['errors'][key]:.{digits}f}" for _, key, digits in ERRORS),
                    "描いた映像と点"
                    if step["redrawn"]
                    else "点"
                    if step["projected"]
                    else "元の映像だけ",
                ]
                for step in cost[main]["steps"]
            ),
        ),
        "### 動画で見る視点",
        "",
        *grid(
            SHOWN,
            (
                shown(metric, view)
                for metric, views in found["shown"].items()
                for view in views
            ),
        ),
    ]
    return text


SHOWN = ("指標", "順位", "視点", "誤差", "誤差が最も大きい時刻（動画の秒）")


def shown(metric: str, view: Row) -> list[str]:
    """Why a view gets a movie, and where to look in it."""
    name, digits = METRICS[metric]
    role = "失敗例"
    if view["rank"] > FAILURES:
        role = "最小" if view["rank"] == view["of"] else "中央"
    times = [f"{t['time'] / 30:.2f}（{t['error']:.{digits}f}）" for t in view["times"]]
    return [
        name,
        f"{view['rank']} / {view['of']}（{role}）",
        f"{view['clip']}-{view['camera']}",
        f"{view['error']:.{digits}f}",
        "、".join(times),
    ]


def markdown(result: Row) -> str:
    main = result["main"]
    text = [f"# {main} の採点", ""]
    if result["smoke"]:
        text += [f"**{result['notes']['smoke']}**", ""]
    text += [
        "値はクリップの平均で、[ ] は 95% 区間。主は "
        f"{result['runs'][main]['sampler']}。2 つの試合は合わせて平均しない。",
        "",
    ]
    for name in FAILURES_IN:
        text += of_set(name, result)
    parts = [name for name in result["sets"] if name not in FAILURES_IN]
    if parts:
        rows = []
        for name in parts:
            found = result["sets"][name]
            scores = found["scores"][main]
            clips = max(cell["rallies"] for cell in scores.values())
            rows.append(
                [name, f"{clips}・{found['views']}", *numbers(scores, ERRORS, clips)]
            )
        text += [
            "## match_006 の内訳（主の生成）",
            "",
            *grid(["部分", "クリップ・視点", *(h for h, *_ in ERRORS)], rows),
        ]
    text += ["## 読み方", "", *(f"- {note}" for note in result["notes"].values()), ""]
    return "\n".join(text)
