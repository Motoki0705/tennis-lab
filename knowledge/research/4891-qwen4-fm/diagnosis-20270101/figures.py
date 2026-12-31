"""The figures of the report, from the JSON files of the other scripts. CPU only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
from common import OUT, READ, SETS
from matplotlib import pyplot as plt

HERE = Path(__file__).parent / "figures"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
)
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
NAME = {
    "match_001": "001 val（ダブルス・44視点）",
    "match_006": "006（シングルス・111視点）",
}
mpl.rcParams.update(
    {
        "font.family": "Noto Sans CJK JP",
        "font.size": 11,
        "text.color": INK,
        "axes.edgecolor": "#bbbbbb",
        "axes.labelcolor": SOFT,
        "xtick.color": SOFT,
        "ytick.color": SOFT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def read(name: str) -> dict:
    return json.loads((OUT / name).read_text())


def save(fig, name: str, title: str) -> None:
    fig.suptitle(
        title, x=0.01, y=1.0, ha="left", va="bottom", fontsize=14, fontweight="bold"
    )
    fig.savefig(HERE / f"{name}.png")
    plt.close(fig)


def curves() -> None:
    """What every step says, with and without the drawing, and what the state holds."""
    r = read("transfer.json")
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7), sharex=True, layout="constrained")
    for row, part in zip(axes, SETS, strict=True):
        for ax, (thing, name) in zip(
            row, (("pelvis", "骨盤"), ("ball", "球")), strict=True
        ):
            m = r[part]["means"]
            steps = np.arange(1, 17)
            y = {
                g: [100 * m[f"{thing}/{g}/{i}"][0] for i in steps]
                for g in ("main", "geometry")
            }
            held = [100 * m[f"{thing}/main/state/{i}"][0] for i in range(2, 18)]
            for k in READ:
                ax.axvspan(k - 0.4, k + 0.4, color="#cce3fd", alpha=0.55, lw=0)
            ax.plot(
                steps,
                y["geometry"],
                color=ORANGE,
                lw=2,
                marker="o",
                ms=4,
                label="Geometryだけ",
            )
            ax.plot(
                steps,
                y["main"],
                color=BLUE,
                lw=2,
                marker="o",
                ms=4,
                label="主（5・9・13で描いた映像を読む）",
            )
            ax.plot(
                np.arange(2, 18),
                held,
                color=SOFT,
                lw=1.6,
                ls=(0, (4, 2)),
                label="主の状態に入っている答え",
            )
            ax.set_title(f"{NAME[part]}　{name}の誤差 cm")
            ax.set_xticks([1, 5, 9, 13, 16])
            ax.set_ylim(0.9 * min(y["main"]), 1.03 * max(y["main"]))
    axes[1, 0].set_xlabel(
        "生成のステップ（水色＝描いた映像を読む。縦軸は0から始まらない）"
    )
    axes[1, 1].set_xlabel("生成のステップ")
    axes[0, 0].legend(loc="upper right", fontsize=9.5)
    save(fig, "1-steps", "読んだステップだけ良くなり、次のステップで元の線へ戻る")


def kept() -> None:
    """The whole path of a correction, and its relation to the noise of the state."""
    t, n = read("transfer.json"), read("against-noise.json")["rows"]
    fig, axes = plt.subplots(
        1, 2, figsize=(11.5, 4.6), layout="constrained", width_ratios=(1, 1.15)
    )
    ax = axes[0]
    for thing, color, name in (("pelvis", BLUE, "骨盤"), ("ball", ORANGE, "球")):
        for part, style in zip(SETS, ("-", (0, (3, 2))), strict=True):
            y, xs = [], []
            for a, k in enumerate(READ):
                y.append(100)
                xs.append(5.6 * a)
                for j in range(1, 5):
                    y.append(100 * t[part]["kept"][f"{thing}/all/{k}/{j}"][0])
                    xs.append(5.6 * a + j)
                y.append(np.nan)
                xs.append(5.6 * a + 4.5)
            ax.plot(
                xs,
                y,
                color=color,
                ls=style,
                lw=2,
                marker="o",
                ms=5,
                label=f"{name} {part[-3:]}",
            )
    ax.axhline(0, color=INK, lw=1)
    ax.axhline(100, color=SOFT, lw=0.8, ls=":")
    ax.set_xticks(
        [0, 1, 4, 5.6, 6.6, 9.6, 11.2, 12.2, 15.2],
        ["5", "6", "9", "9", "10", "13", "13", "14", "出力"],
    )
    ax.set_ylim(-30, 150)
    ax.set_ylabel("同じ向きに残っている直し %")
    ax.set_xlabel("ステップ。5・9・13で読んだ直しを100%として、次に読むまでを追う")
    ax.set_title("同じ直しを毎回言い直している")
    ax.legend(fontsize=9.5, loc="upper center", ncols=4)
    ax = axes[1]
    for r in n:
        color = BLUE if r["thing"] == "pelvis" else ORANGE
        full = r["path"] == "main"
        v = r["kept"][str(r["step"])]
        lo, hi = (100 * q for q in v["ci95"])
        y = 100 * v["mean"]
        ax.plot([r["signal"]] * 2, [lo, hi], color=color, lw=1.2, alpha=0.5)
        ax.scatter(
            r["signal"],
            y,
            s=62,
            color=color if full else "white",
            edgecolor=color,
            lw=1.8,
            zorder=3,
            marker={5: "o", 9: "s", 13: "^"}[r["step"]],
        )
    ax.set_xscale("log")
    ax.axhline(0, color=INK, lw=1)
    ax.set_xticks(
        [0.003, 0.01, 0.03, 0.1, 0.2], ["0.003", "0.01", "0.03", "0.1", "0.2"]
    )
    ax.set_xlabel("状態に書かれた直し ÷ 状態のノイズ（1フレームあたり、対数）")
    ax.set_ylabel("次のステップに残った改善 %")
    ax.set_title("残るのは、書いた量がノイズに見合う時だけ")
    marks = [
        ax.scatter([], [], s=50, color=BLUE, label="骨盤"),
        ax.scatter([], [], s=50, color=ORANGE, label="球"),
        ax.scatter([], [], s=50, color=SOFT, label="通常のEuler更新"),
        ax.scatter(
            [],
            [],
            s=50,
            color="white",
            edgecolor=SOFT,
            lw=1.8,
            label="推定を全部書き込む（G2）",
        ),
        ax.scatter([], [], s=50, color=SOFT, marker="o", label="5→6"),
        ax.scatter([], [], s=50, color=SOFT, marker="s", label="9→10"),
        ax.scatter([], [], s=50, color=SOFT, marker="^", label="13→14"),
    ]
    ax.legend(handles=marks, fontsize=9.5, loc="upper left")
    save(fig, "2-kept", "直しが消える場合・残る場合")


def parts() -> None:
    e = read("errors.json")
    fig, axes = plt.subplots(
        1, 2, figsize=(11.5, 3.6), layout="constrained", width_ratios=(1.5, 1)
    )
    ax = axes[0]
    rows = [(p, t) for t in ("ball", "pelvis") for p in SETS]
    names = {
        "ball": (
            ("shift", "飛行ごとの一定のずれ"),
            ("tilt", "傾き"),
            ("rest", "揺れ・残り"),
        ),
        "pelvis": (
            ("pelvis_shift", "クリップを通した一定のずれ"),
            ("pelvis_slow", "ゆっくりしたずれ"),
            ("pelvis_rest", "速い揺れ"),
        ),
    }
    colors = (BLUE, "#84b9f3", ORANGE)
    for i, (part, thing) in enumerate(rows):
        left = 0.0
        total = sum(e[part][f"main/{k}"][0] for k, _ in names[thing])
        for (k, _), c in zip(names[thing], colors, strict=True):
            v = 100 * e[part][f"main/{k}"][0] / total
            ax.barh(-i, v, left=left, color=c, height=0.62, edgecolor="white", lw=2)
            if v > 8:
                ax.text(
                    left + v / 2,
                    -i,
                    f"{v:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="white" if c != "#84b9f3" else INK,
                )
            else:
                ax.text(
                    left + v + 1, -i, f"{v:.0f}%", ha="left", va="center", fontsize=10
                )
            left += v
    ax.set_yticks(
        [0, -1, -2, -3],
        [f"{'球（飛行中）' if t == 'ball' else '骨盤'} {p[-3:]}" for p, t in rows],
    )
    ax.set_xlim(0, 106)
    ax.grid(visible=False)
    ax.set_xlabel("最後の出力の二乗誤差の内訳 %")
    ax.set_title("誤差の正体は、丸ごとのずれ")
    ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=c, label=n)
            for c, n in zip(
                colors, ("一定のずれ", "傾き・ゆっくりしたずれ", "揺れ"), strict=True
            )
        ],
        loc="upper center",
        bbox_to_anchor=(0.45, -0.2),
        ncols=3,
        fontsize=9.5,
    )
    ax = axes[1]
    s = json.loads(Path(__import__("common").STEPS).read_text())["sets"]
    lines = []
    for part in SETS:
        lines += [
            (
                f"奥行きのずれが\n重力に出す差 {part[-3:]}",
                e[part]["main/gravity_mps2"][0],
                BLUE,
            ),
            (f"教師の残差 {part[-3:]}", s[part]["teacher"]["motion_mps2"], SOFT),
            (
                f"Cの残差 {part[-3:]}",
                s[part]["scores"]["main"]["motion_mps2"]["mean"][16],
                ORANGE,
            ),
        ]
    for i, (_, v, c) in enumerate(lines):
        ax.barh(-i, v, color=c, height=0.62)
        ax.text(v + 0.2, -i, f"{v:.1f}", va="center", fontsize=10)
    ax.set_yticks([-i for i in range(6)], [n for n, *_ in lines], fontsize=9.5)
    ax.set_xlim(0, 13)
    ax.set_xlabel("飛行中の運動方程式から見える大きさ m/s²")
    ax.set_title("飛行の物理では見えにくい")
    ax.grid(axis="y", visible=False)
    save(fig, "3-parts", "球の誤差の96%以上は、1本の飛行が丸ごとずれる形")


def balance() -> None:
    p = read("peaks.json")
    fig, axes = plt.subplots(
        1, 3, figsize=(12.5, 4.3), layout="constrained", width_ratios=(1, 1, 0.9)
    )
    for ax, thing, name in ((axes[0], "pelvis", "骨盤"), (axes[1], "ball", "球")):
        for part, color in zip(SETS, (BLUE, ORANGE), strict=True):
            r = p[part]
            xy = [
                (r[f"{thing}_accel/{n}"][0], r[f"{thing}/{n}"][0])
                for n in ("2", "4", "8", "16 (C)", "32")
            ]
            ax.plot(
                *zip(*xy, strict=True),
                color=color,
                lw=2,
                marker="o",
                ms=6,
                label=f"{part[-3:]}：ステップ数 2→32",
            )
            for (a, b), n in zip(xy, ("2", "4", "8", "16", "32"), strict=True):
                ax.annotate(
                    n,
                    (a, b),
                    xytext=(0, 7),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                )
            a, b = r[f"{thing}_accel/16 every"][0], r[f"{thing}/16 every"][0]
            ax.scatter(a, b, s=85, marker="*", color=color, zorder=4)
            ax.annotate(
                "毎ステップ描く",
                (a, b),
                xytext=(8, -4),
                textcoords="offset points",
                fontsize=9,
            )
        ax.set_xlabel(f"{name}の加速度の誤差 mm/フレーム²（揺れ）")
        ax.set_title(f"{name}の位置の誤差 cm")
        ax.set_xscale("log")
        ax.set_xticks(
            [40, 60, 100, 200] if thing == "pelvis" else [60, 100, 200],
            ["40", "60", "100", "200"] if thing == "pelvis" else ["60", "100", "200"],
        )
        ax.minorticks_off()
    axes[0].set_ylim(23, 47)
    axes[1].set_ylim(38, 77)
    axes[0].legend(fontsize=9.5, loc="upper right", ncols=1, bbox_to_anchor=(1, 0.74))
    ax = axes[2]
    names = ("1", "2", "4", "8", "16 (C)", "32", "16 every")
    for part, color, dx in zip(SETS, (BLUE, ORANGE), (-0.12, 0.12), strict=True):
        for i, n in enumerate(names):
            v = p[part][f"peak_ratio/{n}"]
            ax.plot([i + dx] * 2, v[1:], color=color, lw=1.5, alpha=0.6)
            ax.scatter(i + dx, v[0], s=45, color=color, zorder=3)
    ax.axhline(1, color=INK, lw=1)
    ax.set_xticks(range(7), ["1", "2", "4", "8", "16", "32", "毎回\n描く"])
    ax.set_ylim(0.85, 1.25)
    ax.set_xlabel("ステップ数")
    ax.set_title("打球後の最高速度、教師の何倍")
    save(
        fig,
        "4-balance",
        "ステップ数は揺れを、描き直しは位置を直す。速度のピークは鈍らない",
    )


def where() -> None:
    r = read("transfer.json")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), layout="constrained")
    ball = (
        ("shot", "打球の前後2コマ"),
        ("bounce", "バウンドの前後2コマ"),
        ("net", "ネット接触の前後2コマ"),
        ("flight", "飛行中"),
        ("low", "高さ1 m未満"),
        ("high", "高さ2 m以上"),
        ("behind_player", "選手の後ろ"),
        ("close", "カメラから16 m未満"),
        ("far", "カメラから23 m以上"),
    )
    pelvis = (
        ("near", "手前の選手"),
        ("far", "奥の選手"),
        ("clear", "隠れなし"),
        ("covered", "他の選手に3割以上隠れる"),
        ("crossing", "画像で他の選手と40 px以内"),
        ("still", "1 m/s未満"),
        ("fast", "3 m/s以上"),
        ("at_shot", "打球の前後2コマ"),
    )
    for ax, thing, names, title in (
        (axes[0], "ball", ball, "球の誤差 cm"),
        (axes[1], "pelvis", pelvis, "骨盤の誤差 cm"),
    ):
        for i, (key, _) in enumerate(names):
            for part, color, dy in zip(
                SETS, (BLUE, ORANGE), (0.17, -0.17), strict=True
            ):
                m, c = r[part]["means"], r[part]["counts"]
                name = f"{thing}/where/{key}/main"
                if c[f"{name}/17"] < 150 and not (thing == "ball" and key == "net"):
                    continue
                end, read13, blind = (
                    100 * m[n][0]
                    for n in (
                        f"{name}/17",
                        f"{name}/13",
                        f"{thing}/where/{key}/geometry/13",
                    )
                )
                ax.plot([read13, blind], [-i + dy] * 2, color=color, lw=2, alpha=0.45)
                ax.scatter(
                    read13,
                    -i + dy,
                    s=38,
                    color="white",
                    edgecolor=color,
                    lw=1.8,
                    zorder=3,
                )
                ax.scatter(end, -i + dy, s=46, color=color, zorder=4)
        ax.set_yticks([-i for i in range(len(names))], [n for _, n in names])
        ax.set_xlim(0)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[1].legend(
        handles=[
            axes[1].scatter([], [], s=46, color=BLUE, label="001 最後の出力"),
            axes[1].scatter([], [], s=46, color=ORANGE, label="006 最後の出力"),
            axes[1].scatter(
                [],
                [],
                s=38,
                color="white",
                edgecolor=SOFT,
                lw=1.8,
                label="13ステップ目（読んだ直後）。線の右端は読まない時",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.4, -0.08),
        fontsize=9.5,
        ncols=1,
    )
    save(fig, "5-where", "どの場面でも読んだ直後は良いが、最後にはほとんど戻る")


def rules() -> None:
    r = read("rules.json")["rows"]
    names = (
        ("ab2", "2次の多段法（AB2）", 1),
        ("ema", "速度の指数平均 β=0.5", 1),
        ("anchor", "行き先を固定", 1),
        ("anchor-slow", "行き先の遅い成分だけ固定", 1),
        ("last", "描くのは最後の1回だけ", 1),
        ("spread", "描く位置を 5・10・15 に", 1),
        ("late", "描く位置を 13・14・15 に", 1),
        ("P1 carried", "P1 差を出力に足す", 0),
        ("P1, slow part", "P1 遅い成分だけ足す", 0),
        ("P2a held", "P2a 絵を持ち続ける", 0),
        ("P2b held, moving", "P2b 同、投影は今の推定", 0),
        ("P3 4 steps", "P3 4ステップで毎回読む", 0),
    )
    panels = (
        ("pelvis_cm-main", "骨盤 cm"),
        ("ball_cm-main", "球 cm"),
        ("mpjpe_mm-main", "MPJPE mm"),
        ("joints_accel_mm/main", "関節の揺れ、主の何倍"),
        ("ball_accel_mm/main", "球の揺れ、主の何倍"),
    )
    fig, axes = plt.subplots(1, 5, figsize=(14, 5.6), sharey=True, layout="constrained")
    for ax, (key, title) in zip(axes, panels, strict=True):
        ax.axvline(1 if key.endswith("/main") else 0, color=INK, lw=1)
        for i, (n, _, new) in enumerate(names):
            if n not in r:
                continue
            mean, lo, hi = r[n][key]
            color = BLUE if new else SOFT
            ax.plot([lo, hi], [-i, -i], color=color, lw=2, alpha=0.5)
            ax.scatter(mean, -i, s=48, color=color, zorder=3)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks([-i for i in range(len(names))], [t for _, t, _ in names])
    fig.supxlabel(
        "主（Euler）との差。骨盤・球・MPJPE は左ほど良い。青＝今夜、灰＝12月31日の結果と、その計算し直し。横線は9視点の95%区間",
        fontsize=10,
        color=SOFT,
    )
    save(
        fig,
        "6-rules",
        "同じ重みで、更新則・描く位置・絵の持ち方だけを変えた時（001 valの9視点）",
    )


def failures() -> None:
    """The registered worst views: the error along the video, with contacts and hidden players."""
    from common import CACHE

    shown = (
        ("match_001-clip_002-cam1", "ball", "001 clip_002 cam1：球が最悪の視点"),
        ("match_006-clip_035-cam2", "ball", "006 clip_035 cam2：球が最悪の視点"),
        ("match_001-clip_002-cam2", "pelvis", "001 clip_002 cam2：骨盤が最悪の視点"),
        ("match_006-clip_031-cam1", "pelvis", "006 clip_031 cam1：骨盤が最悪の視点"),
    )
    fig, axes = plt.subplots(4, 1, figsize=(13, 11.5), layout="constrained")
    for ax, (view, thing, title) in zip(axes, shown, strict=True):
        z = dict(np.load(CACHE / f"{view}.npz"))
        t = z["seconds"] - z["seconds"][0]
        use = z["ball_use"] if thing == "ball" else z["posed"]
        if thing == "pelvis":  # the one player with the largest mean error
            each = np.linalg.norm(
                z["pelvis_main"][16].astype(float) - z["pelvis"], axis=-1
            )
            player = int(
                np.argmax(
                    [
                        each[:, p][use[:, p]].mean() if use[:, p].any() else 0
                        for p in range(4)
                    ]
                )
            )
        for g, step, color, name, lw in (
            ("geometry", 16, ORANGE, "Geometryだけ", 1.4),
            ("main", 16, BLUE, "主（最後の出力）", 1.8),
            ("main", 12, AQUA, "主（13ステップ目）", 1.2),
        ):
            e = 100 * np.linalg.norm(
                z[f"{thing}_{g}"][step].astype(float) - z[thing], axis=-1
            )
            e = np.where(use, e, np.nan)
            if thing == "pelvis":
                e = e[:, player]
            ax.plot(t, e, color=color, lw=lw, label=name)
        top = ax.get_ylim()[1]
        for s, k in zip(
            z["contact_seconds"] - z["seconds"][0], z["contact_kind"], strict=True
        ):
            ax.scatter(
                s,
                -0.05 * top,
                marker="v^s"[int(k)],
                s=34,
                color=INK,
                clip_on=False,
                zorder=5,
            )
        if thing == "ball":
            hidden = z["ball_behind"] | z["ball_outside"]
            what = "球が選手の後ろ・画面の外"
        else:
            hidden = z["posed"][:, player] & (z["covered"][:, player] >= 0.3)
            what = "この選手が3割以上隠れる"
        ax.fill_between(
            t,
            0,
            1,
            where=hidden,
            transform=ax.get_xaxis_transform(),
            color="#f2a600",
            alpha=0.25,
            lw=0,
            label=what,
        )
        ax.set_ylim(-0.1 * top, 1.18 * top)
        ax.set_xlim(t[0], t[-1])
        ax.set_title(
            f"{title}（{'球' if thing == 'ball' else '奥の選手1人の骨盤'}の誤差 cm）"
        )
        ax.legend(fontsize=9, loc="upper right", ncols=4)
    axes[-1].set_xlabel("秒。下の印は接触：▼打球　▲バウンド　■ネット")
    save(
        fig,
        "7-failures",
        "大きな失敗は、飛行の間じゅう、または数秒続く。描いた映像を読んでもほぼ変わらない",
    )


def training() -> None:
    """20,000 updates beside 50,000."""
    r = read("transfer.json")
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.9), layout="constrained")
    steps = np.arange(1, 17)
    for ax, (part, thing) in zip(
        axes, [(p, t) for t in ("pelvis", "ball") for p in SETS], strict=True
    ):
        m = r[part]["means"]
        for g, color, name in (
            ("halfway", SOFT, "20,000 更新"),
            ("main", BLUE, "50,000 更新"),
        ):
            ax.plot(
                steps,
                [100 * m[f"{thing}/{g}/{i}"][0] for i in steps],
                color=color,
                lw=2,
                marker="o",
                ms=4,
                label=name,
            )
        for k in READ:
            ax.axvspan(k - 0.4, k + 0.4, color="#cce3fd", alpha=0.55, lw=0)
        ax.set_title(f"{'骨盤' if thing == 'pelvis' else '球'} {part[-3:]} cm")
        ax.set_xticks([1, 5, 9, 13, 16])
    axes[0].legend(fontsize=9.5)
    fig.supxlabel(
        "生成のステップ（水色＝描いた映像を読む。縦軸は0から始まらない）",
        fontsize=10,
        color=SOFT,
    )
    save(
        fig,
        "8-training",
        "学習を続けると線全体が下がるが、「次で戻る」形は20,000更新でも同じ",
    )


def capture() -> None:
    """How much one reading takes away, by the size of the error; and a pixel in metres."""
    c, px = read("capture.json"), read("pixels.json")
    names = ("〜10", "10〜20", "20〜40", "40〜80", "80〜160", "160〜")
    fig, axes = plt.subplots(
        1, 3, figsize=(14, 4.4), layout="constrained", width_ratios=(1.1, 1.1, 0.8)
    )
    ax = axes[0]
    for thing, color, name in (("pelvis", BLUE, "骨盤"), ("ball", ORANGE, "球")):
        for part, style in zip(SETS, ("-", (0, (3, 2))), strict=True):
            r = [c["sets"][part][f"{thing}/{i}"] for i in range(6)]
            ax.plot(
                range(6),
                [v["without"] - v["with"] if v["n"] >= 150 else np.nan for v in r],
                color=color,
                ls=style,
                lw=2,
                marker="o",
                ms=5,
                label=f"{name} {part[-3:]}",
            )
    ax.set_ylim(0, 12)
    ax.set_title("1回読んで減る誤差 cm")
    ax.legend(fontsize=9.5, ncols=2, loc="upper left")
    ax = axes[1]
    for thing, color, name in (("pelvis", BLUE, "骨盤"), ("ball", ORANGE, "球")):
        for way, style, what in (
            ("across", "-", "視線に垂直"),
            ("depth", (0, (3, 2)), "奥行き"),
        ):
            y = [100 * c["sets"]["match_001"][f"{thing}/{i}"][way][0] for i in range(6)]
            ax.plot(
                range(6),
                y,
                color=color,
                ls=style,
                lw=2,
                marker="o",
                ms=5,
                label=f"{name}・{what}",
            )
    ax.set_ylim(0, 60)
    ax.set_title("直した割合 %（001）")
    ax.legend(fontsize=9.5, ncols=2, loc="upper right")
    for ax in axes[:2]:
        ax.set_xticks(range(6), names, fontsize=9.5)
        ax.set_xlabel("読まない時の誤差 cm（13ステップ目）")
    ax = axes[2]
    rows = [("手前 〜16 m", 0), ("中間 16〜23 m", 1), ("奥 23 m〜", 2)]
    for i, (_, b) in enumerate(rows):
        for part, color, dy in zip(SETS, (BLUE, ORANGE), (0.2, -0.2), strict=True):
            v = 100 / px[part][b]["px_per_metre"]
            ax.barh(
                -i + dy,
                v,
                color=color,
                height=0.36,
                label=part[-3:] if i == 0 else None,
            )
            ax.text(v + 3, -i + dy, f"{v:.0f}", va="center", fontsize=10)
    ax.set_yticks([0, -1, -2], [n for n, _ in rows])
    ax.set_xlim(0, 145)
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=9.5, loc="upper right")
    ax.set_title("画像の1 pxは、奥行き何cmか")
    ax.set_xlabel("入力 768×448 px。地面に沿って遠ざかる時")
    save(
        fig,
        "9-capture",
        "描いた映像が直せるのは大きさによらず数cm。奥行きの大きなずれには届かない",
    )


def cost() -> None:
    """Where the time goes, and what a drawing buys. LSF 4976, and G1 of 4983."""
    c = read("cost.json")
    fig, axes = plt.subplots(
        1, 3, figsize=(14, 4.4), layout="constrained", width_ratios=(0.75, 1, 1)
    )
    ax = axes[0]
    fit = {k: np.mean([c["fit"][p][k] for p in SETS]) for k in ("step", "drawing")}
    parts = (
        ("予測 16 回", 16 * fit["step"], BLUE),
        ("描画と読み直し 3 回", 3 * fit["drawing"], ORANGE),
    )
    for i, (_, v, color) in enumerate(parts):
        ax.barh(-i, v, color=color, height=0.55)
        ax.text(v + 0.4, -i, f"{v:.1f} ms", va="center", fontsize=11)
    ax.set_yticks([0, -1], [n for n, *_ in parts])
    ax.set_xlim(0, 28)
    ax.set_ylim(-1.6, 0.6)
    ax.set_xlabel("映像1フレームあたり（A100）")
    ax.set_title("主の生成の時間")
    ax.grid(axis="y", visible=False)
    last = {"match_001": (67.3, 41.9), "match_006": (44.1, 29.6)}  # E035, G1
    for ax, key, name, at in (
        (axes[1], "pelvis_cm", "骨盤", 1),
        (axes[2], "ball_cm", "球", 0),
    ):
        for p, color in zip(SETS, (BLUE, ORANGE), strict=True):
            rows = {r["name"]: r for r in c["samplers"]}
            pick = (
                "steps-16-draw-none",
                "steps-16-draw-every-4",
                "steps-16-draw-every",
            )
            xy = [(rows[n]["drawings"], rows[n][p][key]) for n in pick]
            ax.plot(
                *zip(*xy, strict=True),
                color=color,
                lw=2,
                marker="o",
                ms=7,
                label=f"{p[-3:]}：16ステップ",
            )
            two = rows["steps-2-draw-every-4"][p][key]
            ax.scatter(
                0,
                two,
                s=60,
                marker="D",
                color="white",
                edgecolor=color,
                lw=2,
                zorder=4,
                label=f"{p[-3:]}：2ステップ、描画なし",
            )
            ax.scatter(
                1,
                last[p][at],
                s=80,
                marker="^",
                color=color,
                zorder=4,
                label=f"{p[-3:]}：最後だけ描く（G1）",
            )
        ax.set_xticks([0, 1, 3, 15])
        ax.set_xlabel("描画の回数（ほぼ時間に比例）")
        ax.set_title(f"{name}の誤差 cm")
    axes[1].set_ylim(23, 58)
    axes[1].legend(fontsize=9, loc="upper right", ncols=2)
    save(fig, "10-cost", "時間の97%は描画。同じ計算量とは、同じ描画の回数のこと")


def follow() -> None:
    """The network's own prediction, while the state and the projection are held corrected.
    The step right after a reading has the inputs of ``euler`` and says nothing."""
    r = read("follow.json")["anchor-slow"]
    fig, ax = plt.subplots(figsize=(8.5, 4.2), layout="constrained")
    for thing, color, name in (("pelvis", BLUE, "骨盤"), ("ball", ORANGE, "球")):
        for a, k in enumerate(READ):
            y = [100 * r[f"{thing}/{k}+{j}"] for j in (2, 3)]
            ax.plot(
                [4 * a + j for j in (2, 3)],
                y,
                color=color,
                lw=2,
                marker="o",
                ms=6,
                label=name if a == 0 else None,
            )
    ax.axhline(0, color=INK, lw=1)
    ax.axhline(100, color=SOFT, lw=0.8, ls=":")
    ax.set_ylim(-25, 110)
    ax.set_xticks(
        [4 * a + j for a in range(3) for j in (2, 3)],
        [str(k + j) for k in READ for j in (2, 3)],
    )
    ax.set_xlabel("ステップ（5・9・13で読んだ直しに、状態と投影を固定し続けている）")
    ax.set_ylabel("ネットワーク自身の予測がついてきた割合 %")
    ax.legend(fontsize=10, loc="upper left")
    save(fig, "11-follow", "前半は、直した位置を与え続けても、予測はついてこない")


if __name__ == "__main__":
    HERE.mkdir(exist_ok=True)
    for name in sys.argv[1:] or (
        "curves",
        "kept",
        "parts",
        "balance",
        "where",
        "failures",
        "training",
        "capture",
        "cost",
        "follow",
        "rules",
    ):
        globals()[name]()
