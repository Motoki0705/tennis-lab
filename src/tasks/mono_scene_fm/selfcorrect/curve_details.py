"""What E035 cites of the curves beside the tables of ``curve_tables.py``. CPU only.

- The parts of the loss as they go into the whole, and the errors in m and mm of the same
  estimates and of the generation, from ``REFERENCE`` to ``LAST`` updates.
- The views that no weights have learned minus those that they have. These are other clips,
  so the clips of the two sides are drawn apart.
- The paired differences between neighbouring checkpoints after ``REFERENCE``.
- The loss and the errors at every time over the updates.
- What the shape has of the pose error.

Means, intervals and sets are those of ``curve_tables.py``, and nothing here has a verdict.
It needs the whole job.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import save_json

from ..evaluation.compare import BOOTSTRAP_SEED, REPLICATES
from ..evaluation.report import aggregate
from ..features.inputs import Row
from ..generate_dataset.dataset import publish
from . import curve_tables as curves
from .curve_tables import (
    ERRORS,
    HELD_OUT,
    KINDS,
    MEAN,
    PARTS,
    PREDICTIONS,
    STEPS,
    TAUGHT,
    VAL,
    VIEWS,
    difference,
    flat,
    key_of,
    signed,
    times_of,
)
from .summary import grid

SHORT = {
    VAL: "001 val",
    HELD_OUT: "006",
    TAUGHT[0]: "001 学習",
    TAUGHT[1]: "ほか学習",
}
GAPS = ((VAL, TAUGHT[0]), (HELD_OUT, TAUGHT[1]))
COMPARED = (
    ("1 回目の損失", key_of("raw", "first", "loss", "total", MEAN), 3),
    ("2 回目の損失", key_of("raw", "second", "loss", "total", MEAN), 3),
    ("体型、2 回目", key_of("raw", "second", "loss", "static", MEAN), 3),
    ("生成の球 m", "generation/end/ball_m", 3),
    ("生成の骨盤 m", "generation/end/pelvis_m", 3),
    ("生成の MPJPE mm", "generation/end/mpjpe_mm", 1),
)
CENTIMETRES = (
    ("球 cm", "ball_m", 100, 1),
    ("骨盤 cm", "pelvis_m", 100, 1),
    ("MPJPE mm", "mpjpe_mm", 1, 1),
)
OVER_TIME = (("損失の全体", "loss", "total", 1, 3),) + tuple(
    (head, "error", key, scale, digits) for head, key, scale, digits in CENTIMETRES
)
Scores = Mapping[str, Mapping[str, Row]]  # of a set and a checkpoint, ``aggregate``


def scored(rows: Sequence[Row]) -> dict[str, dict[str, Row]]:
    return {
        part: {
            name: aggregate(
                [
                    dict(clip=r["clip"], metrics=flat(r["updates"][name]))
                    for r in rows
                    if r["set"] == part
                ]
            )
            for name in rows[0]["updates"]
        }
        for part in SHORT
    }


def apart(left: Row, right: Row, key: str) -> Row:
    """``left`` minus ``right``, which have no clip in common."""
    x, y = (
        np.array([c[key] for c in side["clips"].values() if c[key] is not None])
        for side in (left, right)
    )
    if min(len(x), len(y)) < 2:
        return dict(mean=float(x.mean() - y.mean()), ci95=None)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    drawn = [z[rng.integers(0, len(z), (REPLICATES, len(z)))].mean(1) for z in (x, y)]
    bounds = np.asarray(np.quantile(drawn[0] - drawn[1], [0.025, 0.975]))
    return dict(mean=float(x.mean() - y.mean()), ci95=[float(q) for q in bounds])


def shape_share(scores: Mapping[str, Row]) -> Row:
    """How much more of the generation's pose error is the shape's."""
    error, taught = (
        f"generation/end/{key}" for key in ("mpjpe_mm", "mpjpe_teacher_shape_mm")
    )
    last, reference = (
        {c: dict(share=v[error] - v[taught]) for c, v in scores[name]["clips"].items()}
        for name in (curves.LAST, curves.REFERENCE)
    )
    change: Row = difference(last, reference)["share"]
    whole = scores[curves.REFERENCE]["mean"][error]
    return change | dict(percent_of_reference=100 * change["mean"] / whole)


def summarize(directory: Path) -> tuple[Row, Scores]:
    rows, about, _ = curves.read(directory, partial=False)
    scores = scored(rows)
    updates = [*rows[0]["updates"]]
    start = updates.index(curves.REFERENCE)
    weight = about["config"]["projection_weight"]
    return (
        dict(
            views_sha256=file_sha256(directory / VIEWS),
            # ``static`` already has its own.
            weights=dict(
                projection_ball=weight,
                projection_pelvis=weight,
                fk=about["config"]["fk_weight"],
            ),
            changes={
                part: difference(
                    found[curves.LAST]["clips"], found[curves.REFERENCE]["clips"]
                )
                for part, found in scores.items()
            },
            gaps={
                f"{a} - {b}": {
                    name: {
                        key: apart(scores[a][name], scores[b][name], key)
                        for _, key, _ in COMPARED
                    }
                    for name in updates
                }
                for a, b in GAPS
            },
            neighbours={
                part: {
                    f"{a}-{b}": difference(found[b]["clips"], found[a]["clips"])
                    for a, b in zip(updates[start:], updates[start + 1 :], strict=False)
                }
                for part, found in scores.items()
            },
            shape_share={part: shape_share(found) for part, found in scores.items()},
        ),
        scores,
    )


def losses_and_errors(result: Row) -> list[str]:
    """From ``REFERENCE`` to ``LAST``, a column for every set."""
    change, weights, heads = result["changes"], result["weights"], SHORT.values()
    lines = []
    for kind, live in KINDS.items():
        for name, title in PREDICTIONS.items():
            lines += [f"### 損失の成分、{title}（{live}、`s` の平均）", ""]
            rows = [
                (head, key_of(kind, name, "loss", k, MEAN), 3, weights.get(k, 1))
                for head, k, _ in PARTS
            ]
            lines += grid(["成分", *heads], cells(change, rows))
            lines += [f"### 同じ推定の誤差、{title}（{live}、`s` の平均）", ""]
            rows = [
                (head, key_of(kind, name, "error", k, MEAN), max(d, 2), 1)
                for head, k, d in ERRORS
            ]
            lines += grid(["誤差", *heads], cells(change, rows))
    for step, title in STEPS.items():
        lines += [f"### 生成の誤差、{title}（EMA 0.999）", ""]
        rows = [(h, f"generation/{step}/{k}", max(d, 2), 1) for h, k, d in ERRORS]
        lines += grid(["誤差", *heads], cells(change, rows))
    return lines


def cells(
    change: Mapping[str, Row], rows: Sequence[tuple[str, str, int, float]]
) -> list[list[str]]:
    return [
        [head, *(signed(change[part][key], digits, scale) for part in SHORT)]
        for head, key, digits, scale in rows
    ]


def over_time(part: str, scores: Scores, change: Row) -> list[str]:
    lines = []
    for kind, live in KINDS.items():
        for name, title in PREDICTIONS.items():
            for head, what, value, scale, digits in OVER_TIME:
                keys = {t: key_of(kind, name, what, value, t) for t in times_of(name)}
                lines += [f"### {SHORT[part]}、{title}、{live}: {head}", ""]
                lines += grid(
                    ["`s`", *(f"{int(n):,}" for n in scores[part]), "変化"],
                    [
                        [
                            f"{time:g}",
                            *(
                                f"{scale * found['mean'][key]:.{digits}f}"
                                for found in scores[part].values()
                            ),
                            signed(change[key], digits, scale),
                        ]
                        for time, key in keys.items()
                    ],
                )
    return lines


def markdown(result: Row, scores: Scores) -> str:
    span = f"{int(curves.REFERENCE):,} から {int(curves.LAST):,} 更新への変化"
    size = "、".join(
        f"{SHORT[part]} {found[curves.LAST]['views']} 視点・"
        f"{len(found[curves.LAST]['clips'])} クリップ"
        for part, found in scores.items()
    )
    lines = [
        "# 5,000 更新ごとの重み 10 個: 成分と誤差の内訳",
        "",
        f"- {size}。平均と区間は `curves.md` と同じ。**太字**は 95% 区間が 0 を含まない差。",
        "- 生成は「Geometry だけ」。どれも正の差が悪化。判定には使わない。",
        "",
        f"## {span}",
        "",
        "損失の成分は、全体に入る重みを掛けた値で、足すと全体になる。",
        "",
        *losses_and_errors(result),
        "## 学習に使っていない視点 − 学習に使った視点",
        "",
        "別のクリップどうしなので、対応はない。クリップは両側で別々に再抽出した。",
        "",
    ]
    for (a, b), found in zip(GAPS, result["gaps"].values(), strict=True):
        lines += [f"### {SHORT[a]} − {SHORT[b]}", ""]
        lines += grid(
            ["更新", *(head for head, _, _ in COMPARED)],
            [
                [f"{int(n):,}", *(signed(row[key], d) for _, key, d in COMPARED)]
                for n, row in found.items()
            ],
        )
    lines += ["## 隣どうしの重みの差（生成、EMA 0.999、対応つき）", ""]
    for step, title in STEPS.items():
        lines += [f"### {title}", ""]
        lines += grid(
            ["更新", "組", *(head for head, *_ in CENTIMETRES)],
            [
                [
                    " → ".join(f"{int(n):,}" for n in pair.split("-")),
                    SHORT[part],
                    *(
                        signed(found[pair][f"generation/{step}/{key}"], 2, scale)
                        for _, key, scale, _ in CENTIMETRES
                    ),
                ]
                for pair in result["neighbours"][VAL]
                for part, found in result["neighbours"].items()
            ],
        )
    lines += ["## `s` ごと、更新ごと", ""]
    for part in (VAL, HELD_OUT):
        lines += over_time(part, scores, result["changes"][part])
    lines += [f"## MPJPE のうち体型の分、{span}", ""]
    lines += ["そのままの MPJPE − 教師の体型を入れた MPJPE。", ""]
    lines += grid(
        ["組", "変化 mm", f"{int(curves.REFERENCE):,} 更新の MPJPE に対して"],
        [
            [SHORT[part], signed(row, 2), f"{row['percent_of_reference']:+.2f}%"]
            for part, row in result["shape_share"].items()
        ],
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="the outputs of the job")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result, scores = summarize(args.directory)
    with publish(args.output) as pending:
        save_json(result, pending / "details.json")
        (pending / "details.md").write_text(markdown(result, scores))


if __name__ == "__main__":
    main()
