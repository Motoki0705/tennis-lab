"""The correction in the state against the noise of the state, and what the next step keeps.

What was kept is of E035 (``causes.json``): the gain of the next step over that of the read
step. In the registered path the shift of the state is measured. For G2, which writes the
whole estimate, it is s' times the correction of the registered path: its own estimates
are on the server, and only the first read step is the very same one. CPU only.
"""

from __future__ import annotations

import json
from multiprocessing import Pool

import numpy as np
import torch
from common import MAIN, OUT, READ, SETS, K, boot, views
from state import LIGHT
from transfer import by_clip, held

CAUSES = (
    MAIN
    / "issue-4891-curves/mono_scene_fm/analyze/e035-causes/20261230T095131Z-489c/causes.json"
)
STD = None


def one(path) -> dict:
    z, out = dict(np.load(path)), {}
    for thing, use in (("ball", z["ball_use"]), ("pelvis", z["posed"])):
        a, b = (z[f"{thing}_{g}"].astype(np.float64) for g in ("main", "geometry"))
        std = STD[thing]
        for k in READ:
            s = k / K
            for name, shift in (
                ("main", s * (held(a)[k - 1] - held(b)[k - 1])),
                ("written", s * (a - b)[k - 1]),
            ):
                size = np.square(shift / std).sum(-1)[use]
                out[f"{thing}/{name}/{k}"] = (
                    float(np.sqrt(size.mean()) / (1 - s)) if size.size else np.nan
                )
    return dict(part=str(z["part"]), clip=str(z["clip"]), values=out)


def begin(std) -> None:
    global STD
    STD = std


def main() -> None:
    saved = torch.load(LIGHT, map_location="cpu", weights_only=False, mmap=True)
    ball, players = (np.array(x.flatten()[:3].tolist()) for x in saved["std"][:2])
    std = dict(ball=ball, pelvis=players)
    with Pool(10, begin, (std,)) as pool:
        rows = pool.map(one, views(), chunksize=4)
    kept = json.loads(CAUSES.read_text())["kept"]
    result = []
    for part in SETS:
        some = [r for r in rows if r["part"] == part]
        for thing in ("ball", "pelvis"):
            for name in ("main", "written"):
                for k in READ:
                    noise = boot(by_clip(some, f"{thing}/{name}/{k}"))[0]
                    left = kept[name][part][f"{thing}_m"]
                    result.append(
                        dict(
                            set=part,
                            thing=thing,
                            path=name,
                            step=k,
                            signal=noise,
                            kept=left,
                        )
                    )
    (OUT / "against-noise.json").write_text(
        json.dumps(dict(std={k: v.tolist() for k, v in std.items()}, rows=result))
    )
    print({k: v.round(2) for k, v in std.items()})
    print(json.dumps(result[0]["kept"])[:600])
    for r in result:
        print(r["set"], r["thing"], r["path"], r["step"], round(r["signal"], 4))


if __name__ == "__main__":
    main()
