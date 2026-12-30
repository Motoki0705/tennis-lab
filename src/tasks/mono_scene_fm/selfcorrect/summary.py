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
# Beside the other three in the tables of the compared runs.
LOCATED: Column = ("骨盤 m（位置だけの時刻も入れる）", "pelvis_located_m", 3)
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
PLACES = dict(ball="球", pelvis="骨盤", smpl22="22関節")
MEANINGS = dict(
    ball_m="球の3Dの誤差 m",
    ball_m_p90="その90%点（視点の中の時刻で）",
    ball_px="球の再投影の誤差 px",
    ball_height_m="球の高さの誤差の大きさ m",
    ball_depth_m="球の誤差の、カメラの光軸方向の大きさ m",
    ball_motion_m="球の誤差から、視点の中で一定のずれを引いた残り m",
    ball_velocity_mps="球の、次の時刻への速度の誤差 m/s",
    ball_over_70_fraction="予測した球が 70 m/s を超える時刻の割合",
    pelvis_m="骨盤の3Dの誤差 m。姿勢の教師がある時刻だけ",
    pelvis_m_p90="その90%点",
    pelvis_located_m="骨盤の3Dの誤差 m。位置の教師しかない時刻も入れる",
    pelvis_px="骨盤の再投影の誤差 px",
    pelvis_motion_m="骨盤の誤差から、視点の中で一定のずれを選手ごとに引いた残り m",
    pelvis_accel_mm="骨盤の加速度の誤差 mm/フレーム²",
    pelvis_accel_ratio="骨盤の加速度の大きさが、教師の何倍か",
    mpjpe_mm="骨盤を合わせた22関節の誤差 mm",
    mpjpe_mm_p90="その90%点",
    smpl22_px="22関節の再投影の誤差 px",
    smpl22_accel_mm="22関節の加速度の誤差 mm/フレーム²",
    smpl22_accel_ratio="22関節の加速度の大きさが、教師の何倍か",
    arm_motion_mm="肘と手首の、次の時刻への動きの誤差 mm（骨盤に対して）",
    id_switches="近い並びが替わった回数。2人分で数えた、1視点あたり",
    shake_px="投影した22関節の2階差分の大きさ px",
    shake_teacher_px="教師の同じ値",
    below_floor_mm="22関節が床より下に出た深さの平均 mm（出ない点は0）",
    below_floor_teacher_mm="教師の同じ値",
)
FIELDS = {
    "scores.<条件>.<指標>": "平均、95%区間、その値を持つクリップの数（rallies）",
    "differences.scores.<主 minus 相手>.<指標>": "差の平均と95%区間、クリップごとの差",
    "differences.strata.<主 minus 相手>.<内訳>": "内訳ごとの差",
    "strata.<条件>.<内訳>": "球は打点・バウンドの前後2フレーム（30 Hz）と手前・奥、選手は手前・奥",
    "coverage.<内訳>": "内訳ごとの、採点した時刻の数と、プレー中の時刻の数",
    "names.<条件>": "ダブルスで並べ替えた側と、入れ替わりの数",
    "projected.<条件>": "投影する点の数と、カメラの後ろに出て px に入らない点の数",
    "pelvis_times": "骨盤の教師の時刻。姿勢がある（posed）、位置だけ（only_located）",
    "failures": "誤差の大きい3視点",
    "shown": "動画で見る視点",
}
METRICS = {key: (head, digits) for head, key, digits in ERRORS}
TITLES = {MATCH001: "match_001 の val"}
ABSENT = "–"


def grid(
    heads: Sequence[str], rows: Iterable[Sequence[str]], cells: str = "---:"
) -> list[str]:
    marks = ["---", *[cells] * (len(heads) - 1)]
    return [f"| {' | '.join(r)} |" for r in (heads, marks, *rows)] + [""]


def plain(x: float | None, digits: int, sign: str = "") -> str:
    return ABSENT if x is None else f"{x:{sign}.{digits}f}"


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


def share(count: int, of: int) -> str:
    return f"{count:,} / {of:,}" + (f"（{100 * count / of:.2g}%）" if count else "")


def dropped(projected: Row, runs: Sequence[str]) -> list[str]:
    """How many points had no place in the image, and what that does to the errors."""
    text = [
        "カメラの後ろに出たので、px と震えに入れていない予測の点:",
        "",
        *grid(
            ["条件", *PLACES.values()],
            (
                [
                    run,
                    *(
                        share(projected[run][p]["behind"], projected[run][p]["points"])
                        for p in PLACES
                    ),
                ]
                for run in runs
            ),
        ),
    ]
    flattered = [
        run for run in runs if any(projected[run][p]["behind"] for p in PLACES)
    ]
    if flattered:
        text += [
            f"**外した点があるので、{'・'.join(flattered)} の px は実際より良く見える。**",
            "",
        ]
    # The same points for every run.
    teacher = {p: projected[runs[0]][p]["teacher_behind"] for p in PLACES}
    if any(teacher.values()):
        listed = "、".join(f"{PLACES[p]} {n:,}" for p, n in teacher.items())
        text += [f"教師の点がカメラの後ろにあり、どの条件でも外した数: {listed}。", ""]
    return text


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
    full, times = (*ERRORS, LOCATED), found["pelvis_times"]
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
            heads("条件", full),
            ([run, *cells(scores[run], full)] for run in compared),
        ),
        "骨盤 m は、姿勢の教師がある時刻だけの値。位置の教師しかない時刻がほかに "
        f"{times['only_located']:,}（人ごと、位置がある時刻の "
        f"{100 * times['only_located'] / sum(times.values()):.1f}%）あり、"
        "それも入れた値を右の列に置いた。",
        "",
    ]
    if len(compared) > 1:
        text += [
            f"差（{main} − 相手。負なら {main} が良い）:",
            "",
            *grid(
                heads("相手", full),
                (
                    [run, *cells(differences[f"{main} minus {run}"], full, sign=True)]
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
        *dropped(found["projected"], compared),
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
    ]
    if others:
        text += [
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
        ]
    text += [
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


def places(result: Row) -> list[str]:
    """Where the numbers are that no table here has. What has no meaning yet, or is
    explained but not there, is an error."""
    found = result["sets"][FAILURES_IN[0]]
    for there, explained in (
        (found["scores"][result["main"]].keys(), MEANINGS.keys()),
        (found.keys() - {"views"}, {name.split(".")[0] for name in FIELDS}),
    ):
        if there != explained:
            raise ValueError(f"To explain: {sorted(there ^ explained)}")
    here = {key for _, key, _ in (*ERRORS, LOCATED, *IN_THE_IMAGE, *MOTION)}
    return [
        "## ほかの値の場所",
        "",
        "同じフォルダーの `tables.json` の `sets.<集合>` に、次がある。集合は "
        f"{'・'.join(f'`{name}`' for name in result['sets'])}。視点ごとの値は `views.json`。",
        "",
        *grid(["場所", "中身"], ([f"`{k}`", v] for k, v in FIELDS.items()), "---"),
        "指標（`scores`・`differences.scores`・`views.json` の `metrics` で共通）:",
        "",
        *grid(
            ["指標", "中身", "この文書の表"],
            (
                [f"`{key}`", text, "ある" if key in here else "`tables.json` だけ"]
                for key, text in MEANINGS.items()
            ),
            "---",
        ),
    ]


def markdown(result: Row) -> str:
    main, job = result["main"], result["job"]
    text = [f"# {main} の採点", ""]
    if result["smoke"]:
        text += [f"**{result['notes']['smoke']}**", ""]
    text += [
        "値はクリップの平均で、[ ] は 95% 区間。主は "
        f"{result['runs'][main]['sampler']}。2 つの試合は合わせて平均しない。",
        "",
        f"評価のジョブが GPU で採点した値と {job['compared']} か所を比べ、差は相対で最大 "
        f"{job['largest']['relative']:.1g}（{job['limit']:g} を超えたら、この文書は作らない）。",
        "",
    ]
    for name in FAILURES_IN:
        text += of_set(name, result)
    parts = [name for name in result["sets"] if name not in FAILURES_IN]
    full = (*ERRORS, LOCATED)
    if parts:
        rows = []
        for name in parts:
            found = result["sets"][name]
            scores = found["scores"][main]
            clips = max(cell["rallies"] for cell in scores.values())
            rows.append(
                [name, f"{clips}・{found['views']}", *numbers(scores, full, clips)]
            )
        text += [
            "## match_006 の内訳（主の生成）",
            "",
            *grid(["部分", "クリップ・視点", *(h for h, *_ in full)], rows),
        ]
    text += places(result)
    text += ["## 読み方", "", *(f"- {note}" for note in result["notes"].values()), ""]
    return "\n".join(text)
