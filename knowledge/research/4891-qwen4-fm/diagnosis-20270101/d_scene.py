"""Does the scene of D agree with the contacts that D itself names? And what are the
contacts that it misses or adds? CPU only.

d_scene.py COMPARE D_RESULT_FILES [C_RESULT_FILES]     writes COMPARE/../d-scene.json

``logits`` and ``hitter`` are what the last step of the network said: one number for each
frame. A contact is only made of them by ``events.detections``: a peak, no two peaks close
together, its time from a parabola, and the threshold that match_001 has chosen. For a clip
of match_001 it is the one that the other clips choose.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from common import CKPT, EVALUATE, EVENTS, FRAMES, INPUTS, boot
from figures import AQUA, BLUE, INK, ORANGE, SOFT, save
from matplotlib import pyplot as plt

from src.tasks.mono_scene_fm.allmatch.inputs import AllMatchInputs
from src.tasks.mono_scene_fm.evaluation.body import Body
from src.tasks.mono_scene_fm.events import detections as T
from src.tasks.mono_scene_fm.events.scores import FPS, hands, known_in
from src.tasks.mono_scene_fm.events.sources import KINDS
from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.selfcorrect.contacts import SHOT, inside
from src.tasks.mono_scene_fm.selfcorrect.data import Views
from src.tasks.mono_scene_fm.training.data import Example

C, D = "e035-selfcorrect", "e036-d"
MAIN = "steps-16-draw-every-4"
AROUND = 5  # frames on both sides, in which the turn of a path is looked for
WIDE = 6  # frames: a found contact of the same kind, but too early or too late
HAND = 0.90  # metres, REACH of the scores


def turn(time: np.ndarray, ball: np.ndarray, at: float) -> float:
    """When the velocity of the path changes most, near ``at``. Seconds, or nan."""
    size = np.linalg.norm(np.diff(ball, 2, axis=0), axis=-1)  # of frame i + 1
    middle = time[1:-1]
    here = np.flatnonzero(np.abs(middle - at) <= AROUND / FRAMES_PER_SECOND + 1e-3)
    if len(here) < 2 * AROUND:
        return np.nan
    i = int(here[size[here].argmax()])
    return T.summit(middle, np.log(size + 1e-9), i)


FRAMES_PER_SECOND = 30000 / 1001


def begin(place: Path, d: Path, c: Path) -> None:
    global data, body, clips, at, without, order, roots, contacts
    torch.set_num_threads(1)
    data = Views(INPUTS, AllMatchInputs(INPUTS / "inputs"), frames=FRAMES)
    body, _ = Body.load(CKPT, torch.device("cpu"))
    clips = json.loads(EVENTS.read_text())["clips"]
    found = json.loads((place / "compare.json").read_text())
    at, without = found["thresholds"][D], found["thresholds_left_out"][D]
    rows = json.loads((place / "views.json").read_text())
    order, contacts = {}, {}
    for r in rows:
        key = r["condition"], f"{r['clip']}-{r['camera']}.npz"
        order[key] = r["order"]
        contacts[key] = {k["id"]: k for k in r["contacts"]}
    roots = {D: d / MAIN, C: c / MAIN}


def one(job: tuple[str, dict]) -> dict:
    part, row = job
    table, file = data.source.read(row), row["file"]
    e = Example(row, table, data.teacher.read(row, table), ())
    known = known_in(clips[row["clip"]], e)
    time = e.teacher["cam0_frame"].astype(np.float64) / FPS
    truth = body.skeleton(e.target()).ball.astype(np.float64)
    use = e.teacher["ball_weight"] > 0
    scene, near = {}, {}
    for name, root in roots.items():
        with np.load(root / part / "predictions" / file, allow_pickle=False) as z:
            m = body.skeleton(Scene.from_arrays(dict(z))).ordered(order[name, file])
        scene[name] = m.ball.astype(np.float64)
        near[name] = np.linalg.norm(hands(m) - scene[name][:, None, None], axis=-1).min(
            2
        )
    said = T.read(roots[D] / part / "events" / file, time, order[D, file])
    choice = without.get(row["clip"], at)
    raw = 1 / (1 + np.exp(-said.logits))
    peaks, true, times = {}, {}, {}
    for k, kind in enumerate(KINDS):
        peaks[k] = [p for p in T.peaks(said, k) if p.probability >= choice[kind]]
        true[k] = [c for c in known.contacts if c.kind == k]
        times[k] = np.array([c.seconds for c in true[k]])
    rows, extra = [], []
    for k, kind in enumerate(KINDS):
        found = np.array([p.seconds for p in peaks[k]])
        matched = {b: a for a, b in T.pairs(found, times[k], 2 * T.FRAME)}
        taken = set(matched.values())
        for b, c in enumerate(true[k]):
            f = int(np.abs(time - c.seconds).argmin())
            others = [p.seconds for j in peaks if j != k for p in peaks[j]]
            if b in matched:
                state = "found"
            elif any(
                abs(s - c.seconds) <= WIDE * T.FRAME
                for a, s in enumerate(found)
                if a not in taken
            ):
                state = "shifted"
            elif any(abs(s - c.seconds) <= 2 * T.FRAME for s in others):
                state = "other_kind"
            else:
                state = "silent"
            here = np.abs(time - c.seconds) <= AROUND * T.FRAME + 1e-3
            entry = dict(
                kind=kind,
                state=state,
                probability=float(
                    raw[max(0, f - 2) : f + 3, k].max()
                ),  # before any decoding
                late=1000 * float(found[matched[b]] - c.seconds)
                if b in matched
                else np.nan,
                labelled=bool(use[here].all()),
            )
            for name in (C, D):
                v = contacts[name, file].get(c.name, {})
                letter = "C" if name == C else "D"
                entry[f"change_kept_{letter}"] = v.get("change_kept", np.nan)
                entry[f"reach_{letter}"] = v.get("reach_m", np.nan)
                entry[f"nearest_{letter}"] = (
                    float(v["reach_m"] < v["others_m"]) if "reach_m" in v else np.nan
                )
                entry[f"turn_{letter}"] = 1000 * (
                    turn(time, scene[name], c.seconds) - c.seconds
                )
                entry[f"ball_{letter}"] = (
                    100 * float(np.linalg.norm(scene[name][f] - truth[f]))
                    if use[f]
                    else np.nan
                )
            entry["turn_teacher"] = 1000 * (turn(time, truth, c.seconds) - c.seconds)
            if b in matched:
                own = found[matched[b]]
                entry["turn_said"] = 1000 * (turn(time, scene[D], own) - own)
            if k == SHOT and len(c.who) == 1:
                named = int(said.hitter[f].argmax())
                entry["hitter"] = float(named == c.who[0])
                gap = near[D][f]
                present = np.isfinite(said.hitter[f])
                entry["agree"] = float(
                    named == int(np.where(present, gap, np.inf).argmin())
                )
            rows.append(entry)
        sure = inside(found, known.known[k]) >= 0
        for a, p in enumerate(peaks[k]):
            if a in taken or not sure[a]:
                continue
            left = [t for b, t in enumerate(times[k]) if b not in matched]
            rest = [t for j in times if j != k for t in times[j]]
            if any(abs(t - p.seconds) <= WIDE * T.FRAME for t in left):
                why = "shifted"
            elif any(abs(t - p.seconds) <= 2 * T.FRAME for t in rest):
                why = "other_kind"
            elif any(abs(t - p.seconds) <= WIDE * T.FRAME for t in times[k]):
                why = "twice"
            else:
                why = "nothing"
            extra.append(
                dict(
                    kind=kind,
                    why=why,
                    probability=p.probability,
                    hand=float(np.nanmin(near[D][p.frame])),
                    height=float(scene[D][p.frame, 2]),
                )
            )
    return dict(part=part, clip=row["clip"], file=file, true=rows, extra=extra)


def by_clip(views: list[dict], key: str, keep=lambda r: True) -> dict[str, float]:
    """The mean of the contacts of a view, then of the views of a clip."""
    clips = defaultdict(list)
    for v in views:
        x = np.array([r.get(key, np.nan) for r in v["true"] if keep(r)], float)
        x = x[np.isfinite(x)]
        if len(x):
            clips[v["clip"]].append(x.mean())
    return {c: float(np.mean(x)) for c, x in sorted(clips.items())}


def show(v: tuple[float, float, float], n: int = 2) -> str:
    return f"{v[0]:.{n}f} [{v[1]:.{n}f}, {v[2]:.{n}f}]" if np.isfinite(v[0]) else "–"


def sets_of(views: list[dict]) -> dict[str, list[dict]]:
    first = [v for v in views if v["file"].startswith("video_002")]
    added = [v for v in views if v["file"].startswith("match_006")]
    return {
        "001": [v for v in views if v["part"] == "match_001"],
        "006": first + added,
        "006 前半23": first,
        "006 追加14": added,
    }


def report(views: list[dict]) -> dict:
    out = {}
    for name, some in sets_of(views).items():
        print(f"\n### {name}: {len(some)} views")
        own = out[name] = {}
        for kind in KINDS:
            rows = [r for v in some for r in v["true"] if r["kind"] == kind]
            extra = [r for v in some for r in v["extra"] if r["kind"] == kind]
            if not rows:
                continue
            states = {
                s: sum(r["state"] == s for r in rows)
                for s in ("found", "shifted", "other_kind", "silent")
            }
            why = {
                s: sum(r["why"] == s for r in extra)
                for s in ("shifted", "other_kind", "twice", "nothing")
            }
            own[kind] = dict(true=len(rows), states=states, extra=why)
            print(f"{kind}: true {len(rows)} {states}  extra {len(extra)} {why}")
            if extra:
                hand = np.array([r["hand"] for r in extra if r["why"] == "nothing"])
                height = np.array([r["height"] for r in extra if r["why"] == "nothing"])
                if len(hand):
                    own[kind]["extra_near_a_hand"] = float((hand <= HAND).mean())
                    own[kind]["extra_near_the_floor"] = float((height <= 0.3).mean())
                    print(
                        "  extra ones at nothing: a hand within reach",
                        f"{(hand <= HAND).mean():.2f}, ball below 30 cm {(height <= 0.3).mean():.2f}",
                    )
            for state in ("found", "missed"):

                def keep(r, state=state, kind=kind):
                    return r["kind"] == kind and (r["state"] == "found") == (
                        state == "found"
                    )

                cell = own[kind][state] = {}
                for key in ("probability", "change_kept", "ball", "reach", "nearest"):
                    if key == "probability":
                        cell[key] = boot(by_clip(some, key, keep))
                        continue
                    c, d = (by_clip(some, f"{key}_{x}", keep) for x in "CD")
                    cell[key] = dict(
                        C=boot(c), D=boot(d), diff=boot({k: d[k] - c[k] for k in c})
                    )
                print(
                    f"  {state}: p {show(cell['probability'])}",
                    *(
                        f"\n    {k:12} C {show(cell[k]['C'])}  D {show(cell[k]['D'])}  D−C {show(cell[k]['diff'])}"
                        for k in ("change_kept", "ball", "reach", "nearest")
                    ),
                )
            # Time of the turn of the path against the time of the contact, ms.
            clear = [
                r
                for r in rows
                if r["labelled"]
                and np.isfinite([r["turn_C"], r["turn_D"], r["turn_teacher"]]).all()
            ]
            if clear:
                times = own[kind]["turn_ms"] = {
                    w: [
                        float(np.median(np.abs([r[f"turn_{w}"] for r in clear]))),
                        float(np.mean(np.abs([r[f"turn_{w}"] for r in clear]) <= 67)),
                    ]
                    for w in ("teacher", "C", "D")
                }
                both = np.array([r.get("turn_said", np.nan) for r in clear], float)
                both = np.abs(both[np.isfinite(both)])
                if len(both):
                    times["D_said"] = [
                        float(np.median(both)),
                        float((both <= 67).mean()),
                    ]
                print(
                    f"  turn of the path, |ms| median and share within 2 frames, n={len(clear)}:",
                    {k: [round(x, 2) for x in v] for k, v in times.items()},
                )
        asked = [r for v in some for r in v["true"] if "hitter" in r]
        if asked:
            grid = {
                f"said_{a}_scene_{b}": sum(
                    r["hitter"] == a and r["nearest_D"] == b for r in asked
                )
                for a in (1, 0)
                for b in (1, 0)
            }
            own["hitter"] = grid | dict(
                agree=float(np.mean([r["agree"] for r in asked]))
            )
            print("hitter, said right / nearest in the scene:", own["hitter"])
    return out


def together(views: list[dict], kind: str) -> np.ndarray:
    """[contacts, 3]: how late D said it, and where the paths of D and C turn. ms. Only
    found contacts of which the teacher has the ball, and no turn beyond three frames."""
    rows = [
        (r["late"], r["turn_D"], r["turn_C"])
        for v in views
        for r in v["true"]
        if r["kind"] == kind and r["state"] == "found" and r["labelled"]
    ]
    x = np.array(rows, float)
    return x[(np.abs(x) <= 100).all(1)]


def picture(views: list[dict]) -> dict:
    out = {}
    fig, axes = plt.subplots(
        1, 3, figsize=(13, 4.3), layout="constrained", width_ratios=(1, 1, 1.1)
    )
    parts = {
        n: [v for v in views if v["part"] == n] for n in ("match_001", "match_006")
    }
    for ax, (part, some) in zip(axes, parts.items(), strict=False):
        for kind, color, name in (
            ("shot", BLUE, "打球"),
            ("bounce", ORANGE, "バウンド"),
        ):
            x = together(some, kind)
            r = [float(np.corrcoef(x[:, 0], x[:, i])[0, 1]) for i in (1, 2)]
            out[f"{part}/{kind}"] = dict(n=len(x), with_turn_D=r[0], with_turn_C=r[1])
            print(part, kind, out[f"{part}/{kind}"])
            ax.scatter(
                x[:, 1], x[:, 0], s=16, color=color, alpha=0.55, lw=0,
                label=f"{name}（{len(x)}、相関 {r[0]:.2f}）",
            )  # fmt: skip
        ax.plot([-75, 75], [-75, 75], color=INK, lw=1, alpha=0.5)
        ax.set_xlim(-80, 80)
        ax.set_ylim(-80, 80)
        ax.set_xlabel("D の 3D で、球の軌道が折れる時刻のずれ ms")
        ax.set_title("001 val" if part == "match_001" else "006")
        ax.legend(fontsize=9, loc="upper left", handletextpad=0.2)
    axes[0].set_ylabel("D が言った時刻のずれ ms")
    ax, ticks = axes[2], []
    for i, (part, kind, name) in enumerate(
        (p, k, f"{a} {b}")
        for p, a in (("match_001", "001"), ("match_006", "006"))
        for k, b in (("shot", "打球"), ("bounce", "バウンド"))
    ):
        ticks.append(name)
        for found, color, dy in ((True, AQUA, 0.17), (False, SOFT, -0.17)):
            v = boot(
                by_clip(
                    parts[part],
                    "ball_D",
                    lambda r, k=kind, f=found: (
                        r["kind"] == k and (r["state"] == "found") == f
                    ),
                )
            )
            out[f"{part}/{kind}/ball_cm/{'found' if found else 'missed'}"] = v
            ax.plot(v[1:], [-i + dy] * 2, color=color, lw=2, alpha=0.5)
            ax.scatter(
                v[0], -i + dy, s=44, color=color, zorder=3,
                label=("当てた接触" if found else "見逃した接触") if i == 0 else None,
            )  # fmt: skip
    ax.set_yticks([-i for i in range(4)], ticks)
    ax.set_xlim(left=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("その時刻の、D の 3D の球の誤差 cm")
    ax.legend(fontsize=9, loc="lower right")
    save(
        fig,
        "16-said-and-scene",
        "D のイベント出力と D の 3D は、同じ所で同じ向きに外れる",
    )
    return out


def main() -> None:
    place, d = Path(sys.argv[1]), Path(sys.argv[2])
    c = Path(sys.argv[3]) if len(sys.argv) > 3 else EVALUATE
    views = Views(INPUTS, AllMatchInputs(INPUTS / "inputs"), frames=FRAMES)
    jobs = [(p, r) for p, rows in views.scored_rows().items() for r in rows]
    with Pool(8, begin, (place, d, c)) as pool:
        found = pool.map(one, jobs, chunksize=2)
    result = dict(sets=report(found), together=picture(found), views=found)
    (place.parent / "d-scene.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
