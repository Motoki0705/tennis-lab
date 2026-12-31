"""The error of every step of D beside that of C, and what the step after a reading takes
back. D has no generation without the drawing, so this is only what the path itself shows.

d_steps.py ESTIMATES     the directory with match_001 and match_006. Writes d-steps.json

What is given back is (e[k+1] - e[k]) / (e[k-1] - e[k]) at a read step k: 1 if the next
step is as wrong as the one before the reading. CPU only, C from ``collect.py``.
"""

from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from common import CACHE, CKPT, FRAMES, INPUTS, OUT, READ, K, boot
from figures import BLUE, ORANGE, SETS, SOFT, save
from matplotlib import pyplot as plt

from src.tasks.mono_scene_fm.allmatch.inputs import AllMatchInputs, occupied
from src.tasks.mono_scene_fm.evaluation.body import Body
from src.tasks.mono_scene_fm.evaluation.metrics import correspondence, present_slots
from src.tasks.mono_scene_fm.selfcorrect import estimates
from src.tasks.mono_scene_fm.selfcorrect.data import Views
from src.tasks.mono_scene_fm.training.data import Example

THINGS = (("ball", "球"), ("pelvis", "骨盤"))


def begin(root: Path) -> None:
    global data, body, place
    torch.set_num_threads(1)
    data = Views(INPUTS, AllMatchInputs(INPUTS / "inputs"), frames=FRAMES)
    body, _ = Body.load(CKPT, torch.device("cpu"))
    place = root


def one(job: tuple[str, dict]) -> dict:
    part, row = job
    z = np.load(CACHE / row["file"])
    slots = occupied(row)
    seen = estimates.load(place / part / row["file"])
    if seen.slots != slots or len(seen.scenes) != K + 1:
        raise ValueError(f"{row['file']}: other players or steps")
    table = data.source.read(row)
    e = Example(row, table, data.teacher.read(row, table), (), player_slots=slots)
    truth, posed = z["pelvis"], z["posed"]
    motions = [body.skeleton(s) for s in seen.scenes]
    order, _ = correspondence(motions[-1].pelvis, truth, posed, present_slots(e))
    pelvis = np.stack([m.ordered(order).pelvis for m in motions])
    ball = np.stack([m.ball for m in motions])
    out = {}
    for letter, x, y in (("C", z["ball_main"], z["pelvis_main"]), ("D", ball, pelvis)):
        for name, a, b, use in (
            ("ball", x, z["ball"], z["ball_use"]),
            ("pelvis", y, truth, posed),
        ):
            wrong = np.linalg.norm(a.astype(np.float64) - b, axis=-1)
            out[f"{letter}/{name}"] = [
                100 * float(w[use].mean()) if use.any() else np.nan for w in wrong
            ]
    return dict(part=part, clip=row["clip"], values=out)


def over_clips(rows: list[dict], key: str) -> np.ndarray:
    """[clips, steps] in a fixed order of the clips."""
    clips = sorted({r["clip"] for r in rows})
    return np.array(
        [
            np.nanmean([r["values"][key] for r in rows if r["clip"] == c], axis=0)
            for c in clips
        ]
    )


def given_back(x: np.ndarray, k: int) -> list[float]:
    """Of the means over the clips, the clips drawn again."""
    before, at, after = x[:, k - 2], x[:, k - 1], x[:, k]
    draw = np.random.default_rng(42).integers(0, len(x), (10_000, len(x)))

    def share(b, a, n):
        return (n - a) / (b - a)

    again = share(*(v[draw].mean(1) for v in (before, at, after)))
    return [
        float(share(before.mean(), at.mean(), after.mean())),
        *(float(q) for q in np.percentile(again, [2.5, 97.5])),
    ]


def main() -> None:
    views = Views(INPUTS, AllMatchInputs(INPUTS / "inputs"), frames=FRAMES)
    jobs = [(p, r) for p, rows in views.scored_rows().items() for r in rows]
    with Pool(8, begin, (Path(sys.argv[1]),)) as pool:
        rows = pool.map(one, jobs, chunksize=2)
    result: dict = {}
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7), sharex=True, layout="constrained")
    for line, part in zip(axes, SETS, strict=True):
        some = [r for r in rows if r["part"] == part]
        for ax, (thing, name) in zip(line, THINGS, strict=True):
            for letter, color in (("C", SOFT), ("D", BLUE)):
                x = over_clips(some, f"{letter}/{thing}")
                x = x[np.isfinite(x).all(1)]
                own = result[f"{part}/{thing}/{letter}"] = dict(
                    steps=x.mean(0).tolist(),
                    given_back={k: given_back(x, k) for k in READ},
                    gain={k: boot(list(x[:, k - 2] - x[:, k - 1])) for k in READ},
                    from_13_to_end=boot(list(x[:, K] - x[:, 12])),
                )
                print(
                    part, thing, letter, "4 5 6 | 12 13 14 | 16 end",
                    np.round(np.array(own["steps"])[[3, 4, 5, 11, 12, 13, 15, 16]], 1),
                    "back", {k: np.round(v, 2).tolist() for k, v in own["given_back"].items()},
                    "13→end", np.round(own["from_13_to_end"], 2),
                )  # fmt: skip
                y = own["steps"][:K]
                ax.plot(range(1, K + 1), y, color=color, lw=2, label=letter)
                ax.scatter(READ, [y[k - 1] for k in READ], s=52, color=color, zorder=3)
                ax.annotate(
                    letter, (K, y[-1]), xytext=(8, -4), textcoords="offset points"
                )
            for k in READ:
                ax.axvline(k, color=ORANGE, lw=1, ls=":", alpha=0.7)
            ax.set_title(f"{'001 val' if part == 'match_001' else '006'}：{name}")
            ax.set_ylabel("誤差 cm")
    for ax in axes[1]:
        ax.set_xlabel("ステップ（点線と丸＝描いた映像を読んだ 5・9・13）")
    axes[0, 0].legend(fontsize=9.5)
    save(fig, "14-d-steps", "D でも、読んだ直しは次のステップで消えるか")
    (OUT / "d-steps.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
