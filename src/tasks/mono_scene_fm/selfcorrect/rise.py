"""Where the last weights are worse than those on the way, for the question of E035.md why
the loss of the validation rose. From the measures of ``steps``: ``rise.json`` and
``rise.md`` compare the same sampler with both weights, at its first and its last estimate.

What would confirm a guess was fixed in E035.md before any of these numbers. This judges
the parts that need no other generation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from src.utils.io import save_json

from ..allmatch.data import HELD_OUT
from ..allmatch.tables import FAILURES_IN, MATCH001, over_clips
from ..evaluation.common import over_rallies
from ..evaluation.metrics import PRIMARY
from ..evaluation.report import aggregate
from ..features.inputs import Row
from .steps import COUNT, ERRORS, MAIN, MEASURES, ON_THE_WAY, SHAPE, SIGHT, SPLIT
from .summary import ABSENT, TITLES, grid, number, plain

PLACES = {"last": COUNT - 1, "first": 0}
HEADS = dict(last="最後の推定（採点した予測）", first="1 歩目の推定（映像だけから）")
WITHOUT = 3  # clips, those that got worse the most
LITTLE = 2.0  # percent of the error of the pose
PLACED = "ball", "pelvis"


def by_clip(views: Sequence[Row], name: str, i: int) -> Row:
    rows = [
        dict(
            clip=v["clip"],
            metrics={k: v["scores"][name]["steps"][k][i] for k in (*ERRORS, *SPLIT)},
        )
        for v in views
    ]
    return aggregate(rows)


def compared(views: Sequence[Row]) -> Row:
    """The last weights minus those on the way, over the clips of a set."""
    result: Row = {}
    for place, i in PLACES.items():
        after, before = (by_clip(views, name, i) for name in (MAIN, ON_THE_WAY))
        gaps = over_rallies(after["clips"], before["clips"])
        for key, gap in gaps.items():
            changes = sorted(gap["clips"].values(), reverse=True)
            rest = changes[WITHOUT:]
            gap |= dict(
                before=before["mean"][key],
                after=after["mean"][key],
                worse=sum(x > 0 for x in changes),
                without_the_worst=float(np.mean(rest)) if rest else None,
            )
        result[place] = gaps
    return result


def deeper(gaps: Row) -> Row:
    """How much more the errors along the line of sight grew than those across it."""
    clips = {
        name: tuple(gaps[f"{name}_{part}_m"]["clips"] for part in ("depth", "across"))
        for name in PLACED
    }
    every = sorted({clip for depth, _ in clips.values() for clip in depth})
    result: Row = over_clips(
        {
            clip: {
                name: depth[clip] - across[clip] if clip in depth else None
                for name, (depth, across) in clips.items()
            }
            for clip in every
        }
    )
    return result


def worse(cell: Row) -> bool:
    return cell["ci95"] is not None and cell["ci95"][0] > 0


def judged(sets: Mapping[str, Row]) -> list[Row]:
    """The guesses of E035.md: what is asked, what was found, and whether it fits."""
    ours, other = sets[MATCH001]["last"], sets[HELD_OUT]["last"]
    share = 100 * ours[SHAPE]["mean"] / ours["mpjpe_mm"]["before"]
    depth = {
        name: (ours[f"{name}_depth_m"], ours[f"{name}_across_m"]) for name in PLACED
    }
    more = deeper(ours)
    first = sets[MATCH001]["first"]
    failed = [MEASURES[k].title for k in PRIMARY if worse(first[k])]

    def change(cell: Row) -> str:
        text: str = number(cell, 3, cell["rallies"], sign=True)
        return text

    return [
        dict(
            guess="(b) の後半: 体型の、MPJPE への影響は小さい",
            found=f"001 の値。体型の分の増え方は、20,000 の MPJPE の {share:+.2f}%（{LITTLE:g}% 未満なら合う）",
            right=share < LITTLE,
        ),
        dict(
            guess="(c) 残りは奥行きの誤差",
            found="001 の値。"
            + "、".join(
                f"{ERRORS[f'{name}_m'].title}は視線方向 {change(a)} m・直交方向 {change(b)} m（視線 − 直交 {change(more[name])} m）"
                for name, (a, b) in depth.items()
            ),
            right=all(worse(a) and a["mean"] > b["mean"] for a, b in depth.values()),
        ),
        dict(
            guess="(d) 006 でも、骨盤は 50,000 の方が悪い。差は 001 より小さい",
            found=f"006 は {change(other['pelvis_m'])} m、001 は {change(ours['pelvis_m'])} m",
            right=worse(other["pelvis_m"])
            and other["pelvis_m"]["mean"] < ours["pelvis_m"]["mean"],
        ),
        dict(
            guess="(e) の一部: 1 歩目の推定は悪くなっていない",
            found=f"001 の値。増えたと言えるもの: {'、'.join(failed) or 'なし'}（球・骨盤・MPJPE）",
            right=not failed,
        ),
    ]


def markdown(result: Row) -> str:
    text = [
        "# 50,000 更新の重みは、20,000 更新の重みより悪いか",
        "",
        "主と同じ生成（EMA 0.999）を、2 つの重みで比べる。差は 50,000 − 20,000 で、正なら 50,000 の方が悪い。"
        "[ ] はクリップ単位の対応つき 95% 区間。2 つの試合は合わせて平均しない。",
        "",
        "20,000 は、001 val の検証の損失を見て選んだ。001 では、選んだ分だけ 20,000 が良く出うる。"
        "主の値は 50,000 のまま変えない。",
        "",
        "50,000 の値は、描き直しだけを外すジョブの中でもう一度した主の生成のもの（`steps.md` と同じ）。"
        "主の値として報告するのは、先の評価のジョブの値（`visual.md`）。",
        "",
        SIGHT,
        "",
        "## 仮説と結果",
        "",
        "決まりは E035.md に、結果の前に書いた。(a) と (e) の残りは、更新数ごとの曲線で見る。",
        "",
        *grid(
            ["仮説", "結果", "合うか"],
            (
                [x["guess"], x["found"], "合う" if x["right"] else "合わない"]
                for x in result["judged"]
            ),
        ),
    ]
    for part, places in result["sets"].items():
        text += [f"## {TITLES.get(part, part)}", ""]
        for place, gaps in places.items():
            text += [f"### {HEADS[place]}", ""]
            text += grid(
                [
                    "値",
                    "20,000",
                    "50,000",
                    "差",
                    "割合",
                    "悪くなったクリップ",
                    f"悪い順に {WITHOUT} 本を除いた差",
                ],
                (_line(key, gaps[key]) for key in (*ERRORS, *SPLIT)),
            )
        text += ["### クリップごとの差（最後の推定）", ""]
        gaps = {key: places["last"][key]["clips"] for key in PRIMARY}
        order = sorted(gaps["pelvis_m"], key=lambda c: -gaps["pelvis_m"][c])
        text += grid(
            ["クリップ（骨盤の差の大きい順）", *(ERRORS[key].head for key in PRIMARY)],
            (
                [
                    clip,
                    *(
                        plain(gaps[key].get(clip), ERRORS[key].digits, "+")
                        for key in PRIMARY
                    ),
                ]
                for clip in order
            ),
        )
    return "\n".join(text)


def _line(key: str, gap: Row) -> list[str]:
    measure, clips = MEASURES[key], gap["rallies"]
    digits = measure.digits
    share = None
    if gap["before"] and key != SHAPE:
        share = 100 * gap["mean"] / gap["before"]
    return [
        measure.head,
        plain(gap["before"], digits),
        plain(gap["after"], digits),
        number(gap, digits, clips, sign=True),
        ABSENT if share is None else f"{share:+.1f}%",
        f"{gap['worse']} / {clips}",
        plain(gap["without_the_worst"], digits, "+"),
    ]


def write(directory: Path, views: Sequence[Row]) -> None:
    sets = {
        part: compared([v for v in views if v["set"] == part]) for part in FAILURES_IN
    }
    result = dict(sets=sets, judged=judged(sets))
    save_json(result, directory / "rise.json")
    (directory / "rise.md").write_text(markdown(result))
