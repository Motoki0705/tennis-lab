"""Contacts that are read from the 3D scene alone, scored like those that D names itself.

scene_events.py COMPARE [D_RESULT_FILES]     writes COMPARE/../scene-events.json

The rule was fixed on 1 January 2027 before any result of D was seen, and without trying
other numbers. The size of a turn is the change of the velocity of the ball that gravity
does not explain. Its kind comes from the scene:

    bounce   lower than 0.35 m, upwards, and the ball keeps its way along the court
    net      within 0.5 m of the net, and lower than 1.2 m
    shot     any other turn with a wrist within 1.5 m; the nearest one is of the hitter

Peaks, times, thresholds (match_001, for its own clips without the clip) and pairs are
those of ``events.detections``. The scene of the teacher is read by the same rule, but it is
no upper bound: its ball and players are not measured at every time. CPU only.
"""

from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from common import CKPT, EVALUATE, EVENTS, FRAMES, INPUTS
from figures import AQUA, BLUE, ORANGE, save
from matplotlib import pyplot as plt

from src.tasks.mono_scene_fm.allmatch.inputs import AllMatchInputs, occupied
from src.tasks.mono_scene_fm.evaluation.body import Body
from src.tasks.mono_scene_fm.events import detections as T
from src.tasks.mono_scene_fm.events.compare import (
    left_out,
    of_kinds,
    sets_of,
    thresholds,
)
from src.tasks.mono_scene_fm.events.scores import FPS, hands, known_in
from src.tasks.mono_scene_fm.events.sources import KINDS
from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.selfcorrect.data import Views
from src.tasks.mono_scene_fm.training.data import Example

C, D = "e035-selfcorrect", "e036-d"
MAIN = "steps-16-draw-every-4"
LOW, NET, TAPE, ARM = 0.35, 0.5, 1.2, 1.5  # metres
HALF = 10.0  # m/s: a turn that gets the probability 0.5. Only the order matters
GRAVITY = np.array([0, 0, -9.81])


def heard_in(
    time: np.ndarray, ball: np.ndarray, wrists: np.ndarray, present: np.ndarray
) -> T.Said:
    dt = np.gradient(time)[:, None]
    bend = np.zeros_like(ball)
    bend[1:-1] = np.diff(ball, 2, axis=0) / dt[1:-1] - GRAVITY * dt[1:-1]
    # A contact between two frames bends the path at both of them.
    change = bend.copy()
    change[1:-1] += (bend[:-2] + bend[2:]) / 2
    size = np.linalg.norm(change, axis=-1)
    before = np.zeros(len(ball))
    after = np.zeros(len(ball))
    before[2:] = ball[1:-1, 1] - ball[:-2, 1]
    after[:-2] = ball[2:, 1] - ball[1:-1, 1]
    apart = np.linalg.norm(wrists - ball[:, None, None], axis=-1).min(2)
    apart = np.where(present, apart, np.inf)
    bounce = (ball[:, 2] <= LOW) & (change[:, 2] > 0) & (before * after > 0)
    net = ~bounce & (np.abs(ball[:, 1]) <= NET) & (ball[:, 2] <= TAPE)
    shot = ~bounce & ~net & (apart.min(1) <= ARM)
    logits = np.full((len(ball), 3), -20.0)
    for k, here in enumerate((shot, bounce, net)):
        logits[here, k] = np.log(np.maximum(size[here], 1e-6) / HALF)
    return T.Said(time, logits, -apart)


def begin(place: Path, d: Path | None) -> None:
    global data, body, clips, order, roots
    torch.set_num_threads(1)
    data = Views(INPUTS, AllMatchInputs(INPUTS / "inputs"), frames=FRAMES)
    body, _ = Body.load(CKPT, torch.device("cpu"))
    clips = json.loads(EVENTS.read_text())["clips"]
    rows = json.loads((place / "views.json").read_text())
    order = {
        (r["condition"], f"{r['clip']}-{r['camera']}.npz"): r["order"] for r in rows
    }
    roots = {C: EVALUATE / MAIN} | ({D: d / MAIN} if d else {})


def one(job: tuple[str, dict]) -> tuple[str, dict]:
    part, row = job
    table, file = data.source.read(row), row["file"]
    e = Example(row, table, data.teacher.read(row, table), ())
    known = known_in(clips[row["clip"]], e)
    time = e.teacher["cam0_frame"].astype(np.float64) / FPS
    # A predicted scene has its players at every time, the teacher only where it saw them.
    posed = e.teacher["player_smpl_valid"]
    everyone = np.broadcast_to(np.array(occupied(row)), posed.shape)
    scenes = {"teacher": body.skeleton(e.target())}
    for name, root in roots.items():
        with np.load(root / part / "predictions" / file, allow_pickle=False) as z:
            scenes[name] = body.skeleton(Scene.from_arrays(dict(z))).ordered(
                order[name, file]
            )
    found = {}
    for name, m in scenes.items():
        present = posed if name == "teacher" else everyone
        said = heard_in(time, m.ball.astype(np.float64), hands(m), present)
        found[name] = {
            f"{kind}/{t}": T.count(said, known, k, t)
            for k, kind in enumerate(KINDS)
            for t in T.THRESHOLDS
        } | dict(hitter=T.hitters(said, known))
    return file, found


def picture(result: dict, runs: list[str]) -> None:
    """F1 of the contacts, and who hit, for each way to get them."""
    rows = [
        ("f1_2/shot", "打球 F1"),
        ("f1_2/bounce", "バウンド F1"),
        ("f1_2/net", "ネット接触 F1"),
        ("hit_f1_2", "打球と打者 F1"),
    ]
    look = {
        f"scene of {C}": (ORANGE, "C の 3D を規則で読む"),
        f"scene of {D}": (AQUA, "D の 3D を規則で読む"),
        "said by D": (BLUE, "D のイベント出力"),
    }
    here = [r for r in runs if r in look]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, layout="constrained")
    for ax, name in zip(axes, ("match_001", "match_006"), strict=True):
        for j, run in enumerate(here):
            color, title = look[run]
            for i, (key, _) in enumerate(rows):
                v = result[name][run]["scores"][key]
                y = -i + 0.22 * ((len(here) - 1) / 2 - j)
                ax.plot(v["ci95"], [y, y], color=color, lw=2, alpha=0.5)
                ax.scatter(
                    v["mean"],
                    y,
                    s=44,
                    color=color,
                    label=None if i else title,
                    zorder=3,
                )
                ax.annotate(
                    f"{v['mean']:.2f}",
                    (v["ci95"][1], y),
                    xytext=(5, -3.5),
                    textcoords="offset points",
                    fontsize=9,
                )
        ax.set_xlim(0, 1.08)
        ax.set_yticks([-i for i in range(len(rows))], [n for _, n in rows])
        ax.grid(axis="y", visible=False)
        ax.set_title("001 val" if name == "match_001" else "006")
    axes[0].set_xlabel("±2フレーム。横線はクリップの再抽出95%区間")
    axes[0].legend(fontsize=9.5, loc="lower left")
    save(fig, "15-scene-events", "接触は、3D の場面を読むだけでどこまで分かるか")


def main() -> None:
    place = Path(sys.argv[1])
    d = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    source = Views(INPUTS, AllMatchInputs(INPUTS / "inputs"), frames=FRAMES)
    jobs = [(p, r) for p, rows in source.scored_rows().items() for r in rows]
    views = {r["file"]: r for _, r in jobs}
    with Pool(8, begin, (place, d)) as pool:
        found = dict(pool.map(one, jobs, chunksize=2))
    counted = {
        f"scene of {n}": {f: x[n] for f, x in found.items()}
        for n in next(iter(found.values()))
    }
    if d:
        counted["said by D"] = json.loads((place / "said.json").read_text())[D]
    names = sorted({s for r in views.values() for s in sets_of(r)})
    result: dict = {}
    kept: dict = {}
    for run, own in counted.items():
        at, without = thresholds(own, views), left_out(own, views)
        print(f"\n## {run}: thresholds {at}")
        for name in names:
            files = [f for f, r in views.items() if name in sets_of(r)]
            choice = {views[f]["clip"]: at for f in files}
            if name == "match_001":
                choice = without
            kinds = of_kinds(own, files, views, choice)
            s = T.scores(kinds)
            kept[name, run] = kinds
            total = {
                k: dict(
                    tp=int(
                        sum(
                            own[f][f"{k}/{choice[views[f]['clip']][k]}"]["pairs_2"]
                            for f in files
                        )
                    ),
                    found=int(
                        sum(
                            own[f][f"{k}/{choice[views[f]['clip']][k]}"]["found_2"]
                            for f in files
                        )
                    ),
                    true=int(sum(own[f][f"{k}/0.5"]["true"] for f in files)),
                )
                for k in KINDS
            }
            result.setdefault(name, {})[run] = dict(scores=s, total=total)
            print(
                f"{name:26}",
                *(
                    f"{k} {s[f'f1_2/{k}']['mean']:.3f} {np.round(s[f'f1_2/{k}']['ci95'], 2)}"
                    if s[f"f1_2/{k}"]["mean"] is not None
                    else f"{k} –"
                    for k in KINDS
                ),
                f"hit+who {s['hit_f1_2']['mean']:.3f} hitter {s['hitter']['mean']:.3f}",
                f"off ms {s['off_ms/shot']['mean']:.0f}/{s['off_ms/bounce']['mean']:.0f}",
                {k: tuple(v.values()) for k, v in total.items()},
            )
    # The same clips, so the interval is that of the difference.
    for a, b in (("said by D", f"scene of {C}"), ("said by D", f"scene of {D}"),
                 (f"scene of {D}", f"scene of {C}")):  # fmt: skip
        if not {a, b} <= counted.keys():
            continue
        print(f"\n## {a} − {b}")
        for name in names:
            s = result[name][f"{a} − {b}"] = T.scores(kept[name, a], kept[name, b])
            print(
                f"{name:26}",
                *(
                    f"{k} {s[k]['mean']:+.3f} {np.round(s[k]['ci95'], 3)}"
                    for k in (
                        *(f"f1_{n}/{kind}" for n in (2, 1) for kind in KINDS),
                        "hit_f1_2",
                        "off_ms/shot",
                        "off_ms/bounce",
                    )
                ),
            )
    picture(result, list(counted))
    (place.parent / "scene-events.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
