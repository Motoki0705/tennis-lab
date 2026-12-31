"""Does the network's own x_hat follow a state that is driven to a fixed correction? CPU.

For ``anchor`` and ``anchor-slow``: d = (target - x_hat of euler) at the last reading step,
and the share of d that the network's own prediction (``raw``) has moved to, against euler.
"""

from __future__ import annotations

import json
import sys

import numpy as np
from common import MAIN, OUT, READ

from src.tasks.mono_scene_fm.selfcorrect import estimates


def load(path):
    """Ball [17,F,3] and pelvises [17,F,4,3], in metres."""
    s = estimates.load(path).scenes
    return np.stack([x.ball.numpy() for x in s]).astype(float), np.stack(
        [x.players[..., :3].numpy() for x in s]
    ).astype(float)


def main() -> None:
    run = (
        MAIN / "issue-4891-cd-diagnosis/mono_scene_fm/local" / sys.argv[1] / "estimates"
    )
    base = (
        MAIN
        / "issue-4891-carry/mono_scene_fm/local/runs/20261231-1/estimates/steps-16-draw-every-4-carried/match_001/before"
    )
    out = {}
    for rule in ("anchor", "anchor-slow"):
        rows = {}
        for p in sorted((run / rule / "raw").glob("*.npz")):
            raw, used, main = (
                load(p),
                load(run / rule / "used" / p.name),
                load(base / p.name),
            )
            for i, thing in enumerate(("ball", "pelvis")):
                for k in READ:
                    for j in range(1, 4):
                        at = k - 1 + j
                        if at > 15:
                            continue
                        goal = (
                            used[i][at] - main[i][at]
                        )  # how far the anchored estimate is from euler's
                        got = raw[i][at] - main[i][at]
                        a, b = float((got * goal).sum()), float((goal * goal).sum())
                        rows.setdefault(f"{thing}/{k}+{j}", []).append((a, b))
        out[rule] = {
            q: sum(a for a, _ in v) / sum(b for _, b in v) for q, v in rows.items()
        }
        print(
            rule,
            len(rows["ball/5+1"]),
            {q: round(100 * v) for q, v in out[rule].items()},
        )
    (OUT / "follow.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
