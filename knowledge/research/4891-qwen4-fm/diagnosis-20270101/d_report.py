"""D (E036-D, LSF 4984 and 4986) beside C, from the output of ``events.compare``. CPU only.

d_report.py COMPARE     COMPARE has compare.json, said.json and views.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from figures import AQUA, BLUE, HERE, INK, ORANGE, SOFT, save
from matplotlib import pyplot as plt

C, D, PAIR = "e035-selfcorrect", "e036-d", "D − C"
KINDS = (("shot", "打球"), ("bounce", "バウンド"), ("net", "ネット接触"))
SETS = {
    "match_001": "001 val",
    "match_006": "006 全体",
    "match_006 first 23 clips": "006 前半23",
    "match_006 added 14 clips": "006 追加14",
}
MAIN = (
    ("ball_m", "球 cm", 100),
    ("pelvis_m", "骨盤 cm", 100),
    ("mpjpe_mm", "MPJPE mm", 1),
    ("smpl22_accel_mm", "関節の加速度の誤差 mm/f²", 1),
    ("pelvis_accel_mm", "骨盤の加速度の誤差 mm/f²", 1),
)
AROUND = (
    ("motion_mps2", "飛行の運動方程式の残差 m/s²", 1),
    ("ball_m/shot", "打球の前後の球 cm", 100),
    ("ball_m/bounce", "バウンドの前後の球 cm", 100),
    ("change_kept/shot", "打球の速度変化の残り", 1),
    ("change_kept/bounce", "バウンドの速度変化の残り", 1),
    ("reach_m", "打った手首と球 cm", 100),
    ("reach_wrong_m", "手首と球の距離の、教師との差 cm", 100),
    ("reach_outside", "届く範囲の外の割合", 1),
    ("hitter_is_nearest", "打者が最も近い割合", 1),
    ("bounce_off_floor_m", "バウンドで床から cm", 100),
)


def of(cell: dict | None, k: float = 1) -> tuple[float, float, float]:
    if not cell or cell["mean"] is None:
        return (np.nan,) * 3
    return cell["mean"] * k, *(x * k for x in cell["ci95"])


def text(v: tuple[float, float, float], digits: int = 2) -> str:
    return (
        "–"
        if not np.isfinite(v[0])
        else f"{v[0]:.{digits}f} [{v[1]:.{digits}f}, {v[2]:.{digits}f}]"
    )


def totals(said: dict, at: dict, without: dict, name: str) -> dict:
    """TP, FP and FN, summed over all views. As for F1, the threshold of a clip of
    match_001 is the one that the other clips choose (``without``)."""
    out = {}
    for kind, _ in KINDS:
        for n in (1, 2):
            rows = [
                r[f"{kind}/{without.get(f.rsplit('-', 1)[0], at)[kind]}"]
                for f, r in said[D].items()
                if belongs(f, name)
            ]
            tp, found, true = (
                sum(r[k] for r in rows) for k in (f"pairs_{n}", f"found_{n}", "true")
            )
            out[f"{kind}/{n}"] = dict(tp=int(tp), fp=int(found - tp), fn=int(true - tp))
    return out


def belongs(file: str, name: str) -> bool:
    if name == "match_001":
        return file.startswith("match_001")
    if file.startswith("match_001"):
        return False
    return name == "match_006" or file.startswith("video_002") == ("first" in name)


def main() -> None:
    place = Path(sys.argv[1])
    d = json.loads((place / "compare.json").read_text())
    said = json.loads((place / "said.json").read_text())
    at, without = d["thresholds"][D], d["thresholds_left_out"][D]
    print("thresholds", at)
    for name, title in SETS.items():
        s = d["sets"][name]
        print(
            f"\n### {title}（{s['views']}視点・{s['clips']}クリップ、{s['contacts']}）"
        )
        for part, keys in (("main", MAIN), ("around", AROUND)):
            for key, what, k in keys:
                a, b = (s[part]["scores"][r].get(key) for r in (C, D))
                print(
                    f"{what:20}",
                    "C",
                    text(of(a, k)),
                    " D",
                    text(of(b, k)),
                    " D−C",
                    text(of(s[part]["differences"][PAIR].get(key), k)),
                )
        for where in ("said_left_out", "said"):
            if where in s:
                x = s[where]["scores"][D]
                print(
                    where,
                    {
                        k: text(of(v), 3)
                        for k, v in x.items()
                        if k.startswith(
                            (
                                "f1_",
                                "macro",
                                "hit",
                                "precision_2",
                                "recall_2",
                                "off_ms",
                                "late_ms",
                            )
                        )
                    },
                )
        print("TP/FP/FN", totals(said, at, without, name))
    differences(d)
    contacts(d, said, at, without)


def differences(d: dict) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharey=True, layout="constrained")
    panels = [
        ("main", *MAIN[0]),
        ("main", *MAIN[1]),
        ("main", *MAIN[2]),
        ("main", *MAIN[3]),
        ("around", *AROUND[0]),
        ("around", "reach_wrong_m", "手首と球の距離の、教師との差 cm", 100),
    ]
    for ax, (part, key, what, k) in zip(axes.flat, panels, strict=True):
        ax.axvline(0, color=INK, lw=1)
        for i, name in enumerate(SETS):
            v = of(d["sets"][name][part]["differences"][PAIR].get(key), k)
            color = BLUE if i < 2 else SOFT
            ax.plot(v[1:], [-i, -i], color=color, lw=2, alpha=0.5)
            ax.scatter(v[0], -i, s=48, color=color, zorder=3)
            ax.annotate(
                f"{v[0]:+.1f}",
                (v[0], -i),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=9.5,
            )
        ax.set_title(what, fontsize=11)
        ax.set_ylim(-3.5, 0.6)
        ax.grid(axis="y", visible=False)
    axes[0, 0].set_yticks([0, -1, -2, -3], list(SETS.values()))
    fig.supxlabel(
        "D − C。左ほど D が良い。横線はクリップの再抽出95%区間", fontsize=10, color=SOFT
    )
    save(
        fig, "12-d-minus-c", "イベント・打者・届く距離の学習を足すと、3D はどう変わるか"
    )


def contacts(d: dict, said: dict, at: dict, without: dict) -> None:
    fig, axes = plt.subplots(
        1, 3, figsize=(14, 4.2), layout="constrained", width_ratios=(1.2, 1.2, 1)
    )
    for ax, name in zip(axes[:2], ("match_001", "match_006"), strict=True):
        t = totals(said, at, without, name)
        for i, (kind, _) in enumerate(KINDS):
            row, left = t[f"{kind}/2"], 0
            whole = sum(row.values())
            for part, color in (("tp", BLUE), ("fn", SOFT), ("fp", ORANGE)):
                share = 100 * row[part] / whole if whole else 0
                ax.barh(
                    -i,
                    share,
                    left=left,
                    color=color,
                    height=0.6,
                    edgecolor="white",
                    lw=2,
                )
                if share > 4:
                    ax.text(
                        left + share / 2,
                        -i,
                        str(row[part]),
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=10,
                    )
                left += share
        ax.set_yticks([0, -1, -2], [n for _, n in KINDS])
        ax.set_title(f"{SETS[name]}：±2フレーム（全視点の合計）")
        ax.set_xlabel("%")
        ax.grid(visible=False)
    axes[0].legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=c, label=n)
            for c, n in ((BLUE, "当たり"), (SOFT, "見逃し"), (ORANGE, "余分な検出"))
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncols=3,
        fontsize=9.5,
    )
    ax = axes[2]
    rows = [
        ("f1_2/shot", "打球 F1"),
        ("f1_2/bounce", "バウンド F1"),
        ("f1_2/net", "ネット接触 F1"),
        ("hitter", "打者の正解率"),
        ("hitter_side", "打った側の正解率"),
    ]
    for name, where, color, dy in (
        ("match_001", "said_left_out", BLUE, 0.15),
        ("match_006", "said", AQUA, -0.15),
    ):
        s = d["sets"][name].get(where) or d["sets"][name]["said"]
        for i, (key, _) in enumerate(rows):
            v = of(s["scores"][D].get(key))
            ax.plot(v[1:], [-i + dy] * 2, color=color, lw=2, alpha=0.5)
            ax.scatter(
                v[0],
                -i + dy,
                s=44,
                color=color,
                zorder=3,
                label=SETS[name] if i == 0 else None,
            )
    ax.set_yticks([-i for i in range(len(rows))], [n for _, n in rows])
    ax.set_xlim(0, 1.02)
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=9.5, loc="lower left")
    ax.set_title("D のイベント出力")
    HERE.mkdir(exist_ok=True)
    save(fig, "13-d-events", "D は接触の時刻と打者をどこまで当てるか")


if __name__ == "__main__":
    main()
