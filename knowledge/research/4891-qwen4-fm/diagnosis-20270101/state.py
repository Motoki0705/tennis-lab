"""How much of what is in the state comes out again, and against how much noise. CPU only.

``geometry`` and ``main`` have the same first noise, so the difference of their states is
s times the difference of ``held``. ``through`` is the part of that difference that the
next estimate shows: 1 if the network believes the state, 0 if it ignores it.
"""

from __future__ import annotations

import json
from multiprocessing import Pool

import numpy as np
import torch
from common import MAIN, OUT, READ, SETS, K, boot, views
from transfer import by_clip, held, norm, ratio, sets_of

LIGHT = (
    MAIN
    / "issue-4891-selfcorrect/mono_scene_fm/kept-checkpoints/e035-light/step-25000.ckpt"
)


def one(path) -> dict:
    z = dict(np.load(path))
    out: dict[str, float] = {}
    for thing, use in (("ball", z["ball_use"]), ("pelvis", z["posed"])):
        a, b = (z[f"{thing}_{g}"].astype(np.float64) for g in ("main", "geometry"))
        d, m = a - b, held(a) - held(b)  # m[i] is of the state that step i + 2 reads
        for k in range(6, K + 1):
            x, y = m[k - 2][use], d[k - 1][use]
            out[f"{thing}/dot/{k}"] = float((x * y).sum())
            out[f"{thing}/size/{k}"] = float(np.square(x).sum())
            out[f"{thing}/state_cm/{k}"] = (
                float(100 * norm(x).mean()) if len(x) else np.nan
            )
        for k in READ:
            x, y = m[k - 1][use], d[k - 1][use]  # right after the read step
            out[f"{thing}/written/{k}"] = float((x * y).sum())
            out[f"{thing}/correction/{k}"] = float(np.square(y).sum())
            out[f"{thing}/correction_cm/{k}"] = (
                float(100 * norm(y).mean()) if len(y) else np.nan
            )
    return dict(
        part=str(z["part"]), clip=str(z["clip"]), values=out, frames=len(z["ball"])
    )


def main() -> None:
    with Pool(10) as pool:
        rows = pool.map(one, views(), chunksize=4)
    saved = torch.load(LIGHT, map_location="cpu", weights_only=False, mmap=True)
    stats = saved.get("statistics")
    print("keys", list(saved)[:20])
    result: dict = {}
    for part, some in sets_of(rows).items():
        if part not in SETS:
            continue
        result[part] = dict(
            through={
                f"{t}/{k}": ratio(some, f"{t}/dot/{k}", f"{t}/size/{k}")
                for t in ("ball", "pelvis")
                for k in range(6, K + 1)
            },
            written={
                f"{t}/{k}": ratio(some, f"{t}/written/{k}", f"{t}/correction/{k}")
                for t in ("ball", "pelvis")
                for k in READ
            },
            cm={
                f"{t}/{n}/{k}": boot(by_clip(some, f"{t}/{n}/{k}"))
                for t in ("ball", "pelvis")
                for n, ks in (("state_cm", range(6, K + 1)), ("correction_cm", READ))
                for k in ks
            },
        )
        print(part)
        for name in ("through", "written", "cm"):
            print(name, {k: round(v[0], 2) for k, v in result[part][name].items()})
    if stats is not None:
        print(stats)
    (OUT / "state.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
