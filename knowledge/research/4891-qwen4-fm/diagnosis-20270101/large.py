"""How often the ball and a pelvis are far off, for the samplers of the nine views. CPU only.

The players keep the slots of the main path: correspondence is that of ``rules_table``.
"""

from __future__ import annotations

import json

import numpy as np
from common import CACHE, MAIN, OUT
from rules_table import BEFORE, OLD
from transfer import norm

from src.tasks.mono_scene_fm.selfcorrect import estimates

FAR = (0.7, 1.6)  # metres
RUNS = MAIN / "issue-4891-cd-diagnosis/mono_scene_fm/local"


def main() -> None:
    main_run = BEFORE / "steps-16-draw-every-4-carried/match_001/before"
    places = {
        "main": main_run,
        "P2a held": BEFORE / OLD["P2a held"],
        "P2b held, moving": BEFORE / OLD["P2b held, moving"],
        "anchor-slow": RUNS / "rules-20270101-1/estimates/anchor-slow/used",
        "late": RUNS / "schedules-20270101-1/estimates/late/used",
    }
    out = {}
    for name, place in places.items():
        ball, pelvis = [], []
        for path in sorted(main_run.glob("*.npz")):
            z = dict(np.load(CACHE / path.name))
            last = estimates.load(place / path.name).scenes[-1]
            ball.append(norm(last.ball.numpy() - z["ball"])[z["ball_use"]])
            found, true, use = last.players[..., :3].numpy(), z["pelvis"], z["posed"]
            # Slots of one side can be swapped as a whole; take the better of the two.
            best = min(
                (
                    norm(found[:, o] - true)[use]
                    for o in ([0, 1, 2, 3], [1, 0, 2, 3], [0, 1, 3, 2], [1, 0, 3, 2])
                ),
                key=np.mean,
            )
            pelvis.append(best)
        b, p = np.concatenate(ball), np.concatenate(pelvis)
        out[name] = dict(n=[len(b), len(p)])
        for far in FAR:
            out[name][f"ball>{far}"] = float((b > far).mean())
            out[name][f"pelvis>{far}"] = float((p > far).mean())
        print(
            name,
            len(b),
            len(p),
            "median",
            round(100 * np.median(b)),
            round(100 * np.median(p)),
            {k: round(100 * v, 1) for k, v in out[name].items() if k != "n"},
        )
    (OUT / "large.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
