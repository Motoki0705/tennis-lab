"""The four update rules beside P1, P2a, P2b and P3 of 20261231-1, paired by view. CPU only."""

from __future__ import annotations

import json
import sys

import numpy as np
import torch
from common import CACHE, CKPT, FRAMES, INPUTS, MAIN, OUT, boot
from peaks import peaks
from transfer import accel, norm, slow

from src.tasks.mono_scene_fm.allmatch.inputs import AllMatchInputs, occupied
from src.tasks.mono_scene_fm.evaluation.body import Body
from src.tasks.mono_scene_fm.evaluation.metrics import correspondence, present_slots
from src.tasks.mono_scene_fm.selfcorrect import estimates
from src.tasks.mono_scene_fm.selfcorrect.data import Views
from src.tasks.mono_scene_fm.training.data import Example

BEFORE = MAIN / "issue-4891-carry/mono_scene_fm/local/runs/20261231-1/estimates"
OLD = {
    "P1 carried": "steps-16-draw-every-4-carried/match_001",
    "P2a held": "steps-16-draw-every-4-held-drawn/match_001",
    "P2b held, moving": "steps-16-draw-every-4-held-moving/match_001",
    "P3 4 steps": "steps-4-draw-every/match_001",
}
RULES = ("ab2", "ema", "anchor", "anchor-slow", "late", "spread", "last", "euler")


def main() -> None:
    torch.set_num_threads(2)
    local = MAIN / "issue-4891-cd-diagnosis/mono_scene_fm/local"
    data = Views(INPUTS, AllMatchInputs(INPUTS / "inputs"), frames=FRAMES)
    body, _ = Body.load(CKPT, torch.device("cpu"))
    rows = {r["file"]: r for rs in data.scored_rows().values() for r in rs}
    places = {"main": BEFORE / "steps-16-draw-every-4-carried/match_001/before"}
    places |= {n: BEFORE / p for n, p in OLD.items()}
    for run in sys.argv[1:]:  # ``euler`` is that of the last one that has it
        made_by = {n: local / run / "estimates" / n / "used" for n in RULES}
        places |= {n: p for n, p in made_by.items() if p.exists()}
    table: dict[str, dict] = {}
    same = []
    for path in sorted(places["main"].glob("*.npz")):
        row = rows[path.name]
        t = data.source.read(row)
        e = Example(row, t, data.teacher.read(row, t), (), player_slots=occupied(row))
        truth, posed, use = (
            body.skeleton(e.target()),
            e.teacher["player_smpl_valid"],
            e.teacher["ball_weight"] > 0,
        )
        z = dict(np.load(CACHE / path.name))
        scenes = {}
        for name, place in places.items():
            if not (place / path.name).exists():
                continue
            seen = estimates.load(place / path.name).scenes
            curve = []
            for scene in seen:
                m = body.skeleton(scene)
                order, _ = correspondence(
                    m.pelvis, truth.pelvis, posed, present_slots(e)
                )
                m = m.ordered(order)
                curve.append(
                    (
                        100 * norm(m.ball - truth.ball)[use].mean(),
                        100 * norm(m.pelvis - truth.pelvis)[posed].mean(),
                    )
                )
            scenes[name] = (seen, m, curve)
        base = scenes["main"][1]
        if "euler" in scenes:
            a, b = (scenes[n][0] for n in ("euler", "main"))
            same.append(
                dict(
                    view=path.stem,
                    bits=all(
                        p.equal(q)
                        for x, y in zip(a, b, strict=True)
                        for p, q in zip(x, y, strict=True)
                    ),
                    largest_m=max(
                        float((x.players[..., :3] - y.players[..., :3]).abs().max())
                        for x, y in zip(a, b, strict=True)
                    ),
                )
            )
        made = {n: (m.ball, m.pelvis, m.relative, c) for n, (_, m, c) in scenes.items()}
        # The slow part of what P1 adds, without any new generation.
        p1 = scenes["P1 carried"][1]
        every = np.ones(len(use), bool)
        made["P1, slow part"] = (
            base.ball + slow(p1.ball - base.ball, every, 8.0),
            base.pelvis + slow(p1.pelvis - base.pelvis, np.ones_like(posed), 8.0),
            base.relative,
            [],
        )
        right = peaks(truth.ball.astype(np.float64), z, use)
        for name, (ball, pelvis, relative, curve) in made.items():
            joints, theirs = (
                relative + pelvis[..., None, :],
                truth.relative + truth.pelvis[..., None, :],
            )
            keep = posed[:-2] & posed[1:-1] & posed[2:]
            second = np.diff(joints.astype(float), 2, axis=0) - np.diff(
                theirs.astype(float), 2, axis=0
            )
            mine = peaks(ball.astype(np.float64), z, use)
            table.setdefault(name, {})[path.stem] = dict(
                ball_cm=float(100 * norm(ball - truth.ball)[use].mean()),
                pelvis_cm=float(100 * norm(pelvis - truth.pelvis)[posed].mean()),
                mpjpe_mm=float(
                    1000 * norm(relative - truth.relative).mean(-1)[posed].mean()
                ),
                joints_accel_mm=float(1000 * norm(second)[keep].mean()),
                ball_accel_mm=accel(
                    ball.astype(np.float64),
                    truth.ball.astype(np.float64),
                    use & z["free"],
                ),
                peak_ratio=float(np.mean(np.divide(mine, right))) if right else np.nan,
                curve=[[float(v) for v in c] for c in curve],
            )
    out: dict = dict(same=same, rows={}, curves={})
    print("euler as before:", same)
    base = table["main"]
    for name, by_view in table.items():
        views = sorted(set(by_view) & set(base))
        line = dict(views=len(views))
        for key in (
            "ball_cm",
            "pelvis_cm",
            "mpjpe_mm",
            "joints_accel_mm",
            "ball_accel_mm",
            "peak_ratio",
        ):
            line[key] = boot([by_view[v][key] for v in views])
            if key.endswith("accel_mm"):
                line[f"{key}/main"] = boot(
                    [by_view[v][key] / base[v][key] for v in views]
                )
            else:
                line[f"{key}-main"] = boot(
                    [by_view[v][key] - base[v][key] for v in views]
                )
        out["rows"][name] = line
        curves = [by_view[v]["curve"] for v in views]
        if curves[0]:
            out["curves"][name] = np.mean(curves, 0).tolist()
        f = lambda k, line=line: "{:.2f} [{:.2f}, {:.2f}]".format(*line[k])  # noqa: E731
        print(
            f"{name:18}{len(views)}",
            "ball",
            f("ball_cm-main"),
            "pelvis",
            f("pelvis_cm-main"),
            "mpjpe",
            f("mpjpe_mm-main"),
            "joints x",
            f("joints_accel_mm/main"),
            "ball x",
            f("ball_accel_mm/main"),
            "peak",
            round(line["peak_ratio"][0], 3),
        )
    (OUT / "rules.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
