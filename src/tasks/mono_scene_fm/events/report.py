"""``compare.json`` as Markdown: for every group of measures the values and the
differences of two conditions, each with its 95% interval over the clips. And one picture.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..allmatch.tables import FAILURES_IN
from ..features.inputs import Row
from ..selfcorrect.summary import (
    ABSENT,
    ERRORS,
    IN_THE_IMAGE,
    MOTION,
    Column,
    grid,
    number,
)
from . import chosen
from .detections import SURE
from .scores import DEPTHS, DRAG, DRAG_OF, HEIGHTS, RADIUS, REACH, STRIDE
from .sources import KINDS
from .tables import GRID, INK, QUIET, SERIES, SURFACE

# What a loss computes in the same way, and the conditions that have this loss. The drag
# or the stride of the difference may be another one. The error of the acceleration is the
# difference of two residuals of the loss of the velocity over three frames.
TRAINED = {
    "D・E": (
        "reach_outside",
        "reach_beyond_m",
        "reach_outside_measured",
        "reach_beyond_m_measured",
    ),
    "E": (
        *(f"velocity_mps/{name}" for name in ("flight", *KINDS)),
        "acceleration_mps2",
        "motion_mps2",
        "motion_next_frame_mps2",
        "motion_own_drag_mps2",
        "gap_m/shot",
        "gap_m/bounce",
        "bounce_height_m",
        "bounce_off_floor_m",
        "under_floor",
    ),
}
MARKS = {key: f" ◆{who}" for who, keys in TRAINED.items() for key in keys}


class Group(NamedTuple):
    title: str
    part: str  # of a set in the result
    columns: tuple[Column, ...]
    notes: tuple[str, ...] = ()
    halves: bool = False  # whether the two parts of match_006 have it, too
    # What the teacher has under this key, if it is measured at the same times.
    teacher: Mapping[str, str] = {}
    by_threshold: bool = False


def of_teacher(*keys: str) -> dict[str, str]:
    return {key: f"{key.removesuffix('_measured')}_teacher" for key in keys}


def bands(name: str, edges: Sequence[float]) -> tuple[Column, ...]:
    ends = ["0", *(f"{e:g}" for e in edges), ""]
    return tuple(
        (f"{a}〜{b} m", f"ball_m/{name}_{i}", 3)
        for i, (a, b) in enumerate(zip(ends, ends[1:], strict=False))
    )


WHOSE_HAND: tuple[Column, ...] = (
    ("打った人の手首が一番近い打球の割合", "hitter_is_nearest", 3),
    ("ほかの選手の、一番近い手首と球 m", "others_m", 3),
    (f"ほかの選手の手首も {REACH[1]:.2f} m 以内の割合", "others_in_reach", 3),
)
GROUPS = (
    Group("主の 3 指標と再投影", "main", (*ERRORS, *IN_THE_IMAGE), halves=True),
    Group(
        "主の「球 m」の内訳 m",
        "around",
        (
            ("飛行中の分", "ball_part_m/flight", 3),
            ("接触の近くの分", "ball_part_m/contact", 3),
            ("最初の接触より前の分", "ball_part_m/before", 3),
            ("そのほかの分", "ball_part_m/other", 3),
        ),
        (
            "4 つを足すと、主の「球 m」になる。どの採点の時刻も、4 つのどれか 1 つに入る。",
            "次の表の「球の位置の誤差」に「測った数」の割合を掛けて足しても、主の値には戻らない。主の値は、視点、クリップの順に平均するので、時刻の少ない視点も同じ重みを持つ。",
            "最初の接触より前は、プレーごとの、サーブを打つ前（トスなど）。そのほかは、最後の接触より後と、教師の球が乱れている時刻。",
        ),
        halves=True,
    ),
    Group(
        "球の位置の誤差 m",
        "around",
        (
            ("飛行中", "ball_m/flight", 3),
            ("打点の近く", "ball_m/shot", 3),
            ("バウンドの近く", "ball_m/bounce", 3),
            ("ネットの近く", "ball_m/net", 3),
            ("最初の接触より前", "ball_m/before", 3),
        ),
        (
            "近くは、接触の前後 2 フレーム（30 Hz、67 ms）。飛行中は、接触から次の接触までのうち、どの接触の近くでもない時刻。",
        ),
        halves=True,
    ),
    Group(
        "球の速度の誤差 m/s",
        "around",
        (
            ("飛行中", "velocity_mps/flight", 2),
            ("打点の近く", "velocity_mps/shot", 2),
            ("バウンドの近く", "velocity_mps/bounce", 2),
            ("ネットの近く", "velocity_mps/net", 2),
        ),
        ("次のフレームまでの平均の速度。接触をまたぐ組は入れない。",),
        halves=True,
    ),
    Group(
        "接触の前後の変化",
        "around",
        (
            ("打点の速度変化の誤差 m/s", "change_mps/shot", 2),
            ("バウンドの速度変化の誤差 m/s", "change_mps/bounce", 2),
            ("残った変化、打点", "change_kept/shot", 2),
            ("残った変化、バウンド", "change_kept/bounce", 2),
            ("打点での球の飛び m", "gap_m/shot", 3),
            ("バウンドでの球の飛び m", "gap_m/bounce", 3),
        ),
        (
            "接触の時刻の位置と速度は、前後それぞれ 0.25 秒までの採点時刻に、重力と空気抵抗を入れた曲線を当てはめて求める。両側に 3 点以上ある接触だけ。",
            "「残った変化」は、予測した速度変化を教師の変化の向きに測った割合。1 なら同じ大きさ、0 なら急変が消えている。",
            "「飛び」は、前からと後からの位置のずれ。教師にも雑音の分がある。",
        ),
        halves=True,
        teacher=of_teacher("gap_m/shot", "gap_m/bounce"),
    ),
    Group(
        "バウンドの高さと床",
        "around",
        (
            ("バウンドの高さの誤差 m", "bounce_height_m", 3),
            (f"球の中心と {RADIUS} m の差 m", "bounce_off_floor_m", 3),
            (f"中心が {RADIUS} m より低い時刻の割合", "under_floor", 4),
        ),
        halves=True,
        teacher=of_teacher("bounce_off_floor_m", "under_floor"),
    ),
    Group(
        "飛行中の動き",
        "around",
        (
            ("加速度の誤差 m/s²", "acceleration_mps2", 2),
            ("jerk の大きさ m/s³", "jerk_mps3", 0),
            ("運動方程式の残差 m/s²", "motion_mps2", 2),
            ("同、1 フレームの差分", "motion_next_frame_mps2", 1),
            ("同、球の種類ごとの抗力", "motion_own_drag_mps2", 2),
        ),
        (
            f"加速度と残差は、前後 {STRIDE} フレーム（0.1 秒）の 2 階差分。接触から 17 ms 以上離れた、1 つの飛行の中だけ。",
            f"残差は、重力と空気抵抗（{DRAG} /m）で説明できない加速度の大きさ。回転の力も残差に入るので、正しい球でも 0 にはならない。教師の値と比べる。",
            f"参考の抗力は、ソフトテニス（001）{DRAG_OF['soft']}、硬式（006）{DRAG_OF['hard']} /m。",
            "jerk と 1 フレームの差分は、細かい震えを見るための値。教師の値は、ほとんどが測定の雑音。",
        ),
        teacher=of_teacher(
            "jerk_mps3", "motion_mps2", "motion_next_frame_mps2", "motion_own_drag_mps2"
        ),
    ),
    Group(
        "球の誤差の向き m",
        "main",
        (
            ("奥行きの向き", "ball_depth_m", 3),
            ("高さの向き", "ball_height_m", 3),
        ),
    ),
    Group("球の高さごとの、球の誤差 m", "around", bands("height", HEIGHTS)),
    Group(
        "カメラからの奥行きごとの、球の誤差 m",
        "around",
        bands("depth", DEPTHS),
        ("高さと奥行きの区切りは、学習の視点を 3 等分する値を丸めた物。",),
    ),
    Group(
        "打点での手と球、確認した打球の全部",
        "around",
        (
            ("許容帯の外の打球の割合", "reach_outside", 3),
            ("外れた量 m", "reach_beyond_m", 3),
            ("手首と球の距離 m", "reach_m", 3),
        ),
        (
            f"正解の打った人と時刻での、ラケットを持つ手の手首と球の距離。許容帯は {REACH[0]:.2f}〜{REACH[1]:.2f} m。外れた量は、帯の中を 0 とした平均。",
            "教師に球か姿勢がない打球も入るので、教師の値はない。教師と比べる時は、次の表を読む。",
        ),
    ),
    Group(
        "打点での手と球、教師に球と姿勢がある打球だけ",
        "around",
        (
            ("許容帯の外の打球の割合", "reach_outside_measured", 3),
            ("外れた量 m", "reach_beyond_m_measured", 3),
            ("手首と球の距離 m", "reach_m_measured", 3),
            ("教師の距離との差 m", "reach_wrong_m", 3),
            ("打った手の手首の誤差 m", "hit_wrist_m", 3),
        ),
        ("条件も教師も、同じ打球で測った値。",),
        teacher=of_teacher("reach_beyond_m_measured", "reach_m_measured")
        | dict(reach_outside_measured="reach_outside_measured_teacher"),
    ),
    Group(
        "手首の誤差",
        "around",
        (
            ("手首の誤差 m", "wrist_m", 3),
            ("骨盤を合わせた手首の誤差 mm", "wrist_relative_mm", 1),
        ),
    ),
    Group(
        "球に一番近いのは誰の手か、教師に球と姿勢がある打球だけ",
        "around",
        tuple((head, f"{key}_measured", digits) for head, key, digits in WHOSE_HAND),
        teacher=of_teacher(*(f"{key}_measured" for _, key, _ in WHOSE_HAND)),
    ),
    Group(
        "球に一番近いのは誰の手か、確認した打球の全部",
        "around",
        WHOSE_HAND,
        (
            "正解の打球の時刻に、予測した 3D だけから見た値。モデルが答えた打った人ではないので、A〜E の全部で測れる。両手の近い方で比べる。",
            "001（ダブルス）の打球ごとの値は hands.png。006 はシングルスで、ほかの選手はネットの向こうにいる。",
        ),
    ),
    Group(
        "選手の加速度と震え、並びの入れ替わり",
        "main",
        (*MOTION, ("近い並びが替わった回数、1 視点あたり", "id_switches", 2)),
    ),
    Group(
        "接触の検出（D・E）",
        "said",
        (
            ("macro F1 ±1", "macro_f1_1", 3),
            ("macro F1 ±2", "macro_f1_2", 3),
            *(
                (f"{name} F1 ±{n}", f"f1_{n}/{kind}", 3)
                for name, kind in (
                    ("打球", "shot"),
                    ("バウンド", "bounce"),
                    ("ネット", "net"),
                )
                for n in (1, 2)
            ),
        ),
        (
            "同じ種類の接触を 1 対 1 で組にする。±1・±2 は 30 Hz のフレーム（33・67 ms）。漏れなく確認した区間の外の検出は、組がなくても誤りに数えない。",
            "しきい値は、条件と種類ごとに、001 の val の ±2 フレームの F1 が最大の値。006 では選ばない。",
            "数は、視点をクリップの中で平均してから、クリップの合計で割る。区間はクリップの引き直しで、しきい値の選び直しは含まない。ネットの接触は少なく、macro F1 はその数回に左右される。",
        ),
        halves=True,
        by_threshold=True,
    ),
    Group(
        "検出の適合率・再現率と時刻（±2 フレーム）",
        "said",
        tuple(
            (f"{name} {what}", f"{key}/{kind}", digits)
            for name, kind in (
                ("打球", "shot"),
                ("バウンド", "bounce"),
                ("ネット", "net"),
            )
            for what, key, digits in (
                ("適合率", "precision_2", 3),
                ("再現率", "recall_2", 3),
                ("時刻の誤差 ms", "off_ms", 1),
            )
        ),
        by_threshold=True,
    ),
    Group(
        "打った人（D・E）",
        "said",
        (
            ("正解の時刻で、人が合う", "hitter", 3),
            ("同、側が合う", "hitter_side", 3),
            ("時刻と人が合う打球の F1 ±1", "hit_f1_1", 3),
            ("同 ±2", "hit_f1_2", 3),
        ),
        ("006 はシングルスなので、側が合えば人も合う。",),
        by_threshold=True,
    ),
    Group(
        "打った人の確信度（D・E）",
        "said",
        tuple(
            (f"{p:g} 以上で{what}", f"{key}/{p}", 3)
            for p in SURE
            for what, key in (
                ("人が合う", "hitter_sure"),
                ("ある打球の割合", "hitter_covers"),
            )
        ),
        ("確信度は、一番高い人の確率。正解の打球の時刻で読む。",),
    ),
)
NOTES = (
    "A・B・C・D・E は E036 の条件で、C は E035。条件の差は、同じクリップを組にした差の平均。区間が 0 をまたげば「差は見えない」と読み、効果がないとは読まない。",
    "◆ の付いた値は、その条件に足した損失と同じ計算（抗力か差分の幅だけが違う物と、損失の残差どうしの差も含む）。◆D・E は手の届く距離（Reach）、◆E は物理の損失。その条件が直接下げるように学習した量なので、良くなっても、それだけでは 3D が正しくなった証拠にならない。",
    "◆ のない値を先に読む。位置・骨盤・MPJPE は、A〜E が同じ損失で学習した。◆ のうち、速度・加速度・バウンドの高さの誤差は教師との差なので、下がれば教師には近づいている。",
    "◆ がなくても、足した損失の影響を直接受ける値がある。D・E の Reach からは、手首と球の距離、教師の距離との差、打った人の手首が一番近い打球の割合。E の速度の損失からは、jerk と打点の速度変化。E の反発の損失からは、バウンドの速度変化。",
    "学習は 1 seed。区間はクリップのばらつきだけで、学習のばらつきは含まない。",
    "球の値は、教師の球を直接測れた採点の時刻だけ。教師の球が乱れている時刻は、「球の位置の誤差」から下の値では除く。どの条件も同じ時刻・同じ接触で測る。",
    "接触は、イベント表（AI が映像で見た時刻。人の確認ではない）の物で、モデルが見つけた接触ではない。",
    "006 の前半 23 クリップの接触は、もともと 3D の球の折れ目から計算した物。時刻は映像で読み直したが、見つけ方が球の 3D に依るので、接触の近くの値を内訳で別に示す。",
    "接触の時刻が違うので、接触の近くの値は、条件ごとの採点（tables.json の strata）とは少し違う。",
)


# What the first one of a pair has and the second one has not.
SEEN = {
    "B − A": "描き直した映像を読み返す効果",
    "C − B": "元の映像との差も渡す効果",
    "C − A": "描き直した映像と、元の映像との差の特徴を合わせた効果。B があれば測れた上の 2 つの差の和で、どちらの効果かは分けられない",
    "D − C": "いつ・誰が打ったかと、手の届く距離を一緒に学ぶ効果",
    "E − D": "飛行と接触を物理で縛る効果",
}


def lacks(pair: Row) -> str:
    """Why there is no such difference."""
    if pair["untrained"]:
        return f"{'・'.join(pair['untrained'])} は学習していないので測れない"
    return f"{'・'.join(pair['not_given'])} の評価を渡していないので、ここにはない"


def pairs(lacking: Mapping[str, Row], known: Mapping[str, str]) -> list[str]:
    """All differences that E036 names, whether they are here or not. ``known`` is what
    to know of one that is here."""
    rows = (
        [pair, what, lacks(lacking[pair])]
        if pair in lacking
        else [pair, f"{what}。{known[pair]}" if pair in known else what, "下の表にある"]
        for pair, what in SEEN.items()
    )
    return ["## 条件の差", "", *grid(["差", "見る物", "値"], rows, "---")]


def title(run: str, letters: Mapping[str, str]) -> str:
    return f"{letters[run]}（{run}）" if run in letters else run


def values(
    group: Group,
    found: Row,
    clips: int,
    letters: Mapping[str, str],
    lacking: Mapping[str, Row],
) -> list[str]:
    """The values of every run and of the teacher, then the differences. Those that can
    never be had have a line of their own beside the main errors."""
    if not found[group.part]["scores"]:
        return []
    text = [f"### {group.title}", ""]
    if group.by_threshold and "said_left_out" in found:
        text += [
            "1 クリップ抜き: それぞれのクリップを、ほかのクリップで選んだしきい値で数えた値。**こちらを読む。**",
            "",
            *tables_of(group, found["said_left_out"], clips, letters, {}),
            "参考: 同じ 001 の全部で選んだしきい値での値。選んだ分だけ良く出る。",
            "",
        ]
    never = {pair: row for pair, row in lacking.items() if row["untrained"]}
    own = never if group is GROUPS[0] else {}
    text += tables_of(group, found[group.part], clips, letters, own)
    if group.part == "around":
        # The summands of an error are of all times. What counts is how many are theirs.
        counts = "、".join(
            f"{head} {found['counts'][key.replace('ball_part_m/', 'ball_m/')]:,}"
            for head, key, _ in group.columns
        )
        text += [f"測った数（視点の合計）: {counts}。", ""]
    return [*text, *(f"- {note}" for note in group.notes), ""]


def tables_of(
    group: Group,
    part: Row,
    clips: int,
    letters: Mapping[str, str],
    never: Mapping[str, Row],
) -> list[str]:
    heads = [head + MARKS.get(key, "") for head, key, _ in group.columns]

    def cells(row: Row, sign: bool = False) -> list[str]:
        return [
            number(row[key], digits, clips, sign) for _, key, digits in group.columns
        ]

    rows = [[title(run, letters), *cells(row)] for run, row in part["scores"].items()]
    first = next(iter(part["scores"].values()))
    if group.teacher:
        rows.append(
            [
                "教師",
                *(
                    number(first[group.teacher[key]], digits, clips)
                    if key in group.teacher
                    else ""
                    for _, key, digits in group.columns
                ),
            ]
        )
    text: list[str] = grid(["条件", *heads], rows)
    apart = part["differences"]
    differences = [
        [pair, *cells(apart[pair], True)]
        if pair in apart
        else [f"{pair}（{lacks(never[pair])}）", *[ABSENT] * len(heads)]
        for pair in SEEN
        if pair in apart or pair in never
    ]
    return text + (grid(["差", *heads], differences) if differences else [])


def of_set(
    name: str, found: Row, letters: Mapping[str, str], lacking: Mapping[str, Row]
) -> list[str]:
    kinds, recorded = found["contacts"]["kinds"], found["contacts"]["recorded_as"]
    text = [
        f"## {name}",
        "",
        f"{found['clips']} クリップ・{found['views']} 視点。接触は、打球 {kinds.get('shot', 0)}、"
        f"バウンド {kinds.get('bounce', 0)}、ネット {kinds.get('net', 0)}。もとの記録は、"
        f"映像の注釈 {recorded.get('ai', 0)}、3D の球からの計算 {recorded.get('computed', 0)}。",
        "",
    ]
    for group in GROUPS:
        if name in FAILURES_IN or group.halves:
            text += values(group, found, found["clips"], letters, lacking)
    return text


def hands(path: Path, runs: Mapping[str, Sequence[Row]]) -> None:
    """Every shot in every view: from the ball to the hitter, and to the nearest hand of
    anybody else. ``runs`` has the rows of ``score_contacts``."""
    columns = min(3, len(runs))
    lines = -(-len(runs) // columns)
    figure, axes = plt.subplots(
        lines,
        columns,
        figsize=(3.4 * columns, 0.8 + 3.2 * lines),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    figure.set_facecolor(SURFACE)
    low, high = 0.05, 30.0
    for axis in axes.flat[len(runs) :]:
        axis.set_visible(False)
    for axis, (name, rows) in zip(axes.flat, runs.items(), strict=False):
        shots = [r for r in rows if "reach_m" in r]
        own, others = (
            np.clip([r[key] for r in shots], low, high)
            for key in ("reach_m", "others_m")
        )
        axis.set_facecolor(SURFACE)
        axis.axvspan(*REACH, color=GRID, linewidth=0)
        axis.plot((low, high), (low, high), color=QUIET, linewidth=1)
        axis.scatter(own, others, s=16, color=SERIES[0], alpha=0.6, linewidth=0)
        axis.set(xscale="log", yscale="log", xlim=(low, high), ylim=(low, high))
        axis.set_xticks((0.1, 0.3, 1, 3, 10), ("0.1", "0.3", "1", "3", "10"))
        axis.set_yticks((0.1, 0.3, 1, 3, 10), ("0.1", "0.3", "1", "3", "10"))
        axis.minorticks_off()
        axis.tick_params(colors=QUIET, length=0, labelsize=8)
        for spine in axis.spines.values():
            spine.set_visible(False)
        axis.set_title(f"{name}  n={len(shots)}", loc="left", fontsize=9, color=QUIET)
    figure.supxlabel("ball to the wrist that hit, m", color=QUIET, fontsize=9)
    figure.supylabel("ball to the nearest other player, m", color=QUIET, fontsize=9)
    figure.suptitle(
        f"Hands at the true shots. Below the line another player is closer. "
        f"Grey: {REACH[0]:.2f}-{REACH[1]:.2f} m",
        x=0.01,
        ha="left",
        color=INK,
        fontsize=10,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def markdown(result: Row) -> str:
    lacking, letters = result["not_compared"], chosen.letters(result)
    text = ["# 条件の比較", ""]
    if "chosen" in result:
        text = ["# 条件の比較、選んだ生成", "", *chosen.markdown(result)]
        text += ["## 読み方", ""]
    text += [*(f"- {note}" for note in NOTES), ""]
    text += pairs(lacking, chosen.beside_the_pairs(result))
    if "job" in result:
        job = result["job"]
        text += [
            f"主の指標は、評価のジョブが GPU で採点した値と {job['compared']} か所を比べ、差は相対で最大 "
            f"{job['largest']['relative']:.1g}。",
            "",
        ]
    for run, at in result["thresholds"].items():
        listed = "、".join(f"{kind} {value:g}" for kind, value in at.items())
        text += [f"{title(run, letters)} の検出のしきい値: {listed}。", ""]
        without = result["thresholds_left_out"][run]
        ranges = "、".join(
            f"{kind} {min(v):g}〜{max(v):g}"
            for kind in (at if without else ())
            if (v := [own[kind] for own in without.values()])
        )
        text += [
            f"1 クリップ抜きで選ばれたしきい値: {ranges}。"
            if without
            else "001 が 1 クリップしかないので、1 クリップ抜きの値はない。",
            "",
        ]
    for name, found in result["sets"].items():
        text += of_set(name, found, letters, lacking)
    return "\n".join(text)
