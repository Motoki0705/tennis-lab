"""How much of an error the drawing takes away, by the size of the error. CPU only.

D = x_hat(main) - x_hat(geometry only) at the 13th step, e = error without the drawing.
The share is sum(-D . e) / sum(e . e): 1 would be a perfect correction. It is done for
the direction of the camera's ray and across it as well.
"""

from __future__ import annotations

import json
from multiprocessing import Pool

import numpy as np
from common import OUT, SETS, views
from transfer import norm, ratio, sets_of

EDGES = np.array([0, 0.1, 0.2, 0.4, 0.8, 1.6, 20])


def one(path) -> dict:
    z, out = dict(np.load(path)), {}
    for thing, use in (("ball", z["ball_use"]), ("pelvis", z["posed"])):
        true = z[thing].astype(np.float64)
        way = true - z["center"]
        way /= norm(way)[..., None]
        e, d = (
            z[f"{thing}_geometry"][12] - true,
            z[f"{thing}_main"][12] - z[f"{thing}_geometry"][12],
        )
        last = z[f"{thing}_main"][16] - z[f"{thing}_geometry"][16]
        e_last = z[f"{thing}_geometry"][16] - true
        deep = lambda x, way=way: (x * way).sum(-1)[..., None] * way  # noqa: E731
        size = np.digitize(norm(e), EDGES) - 1
        for b in [*range(len(EDGES) - 1), "all"]:
            here = use if b == "all" else use & (size == b)
            q = f"{thing}/{b}"
            out[f"{q}/n"] = float(here.sum())
            for name, x, y in (
                ("both", d, e),
                ("depth", deep(d), deep(e)),
                ("across", d - deep(d), e - deep(e)),
                ("last", last, e_last),
            ):
                out[f"{q}/{name}/got"] = float(-(x * y).sum(-1)[here].sum())
                out[f"{q}/{name}/of"] = float(np.square(y).sum(-1)[here].sum())
            out[f"{q}/without"] = float(norm(e)[here].sum())
            out[f"{q}/with"] = float(norm(e + d)[here].sum())
    return dict(part=str(z["part"]), clip=str(z["clip"]), values=out)


def main() -> None:
    with Pool(10) as pool:
        rows = pool.map(one, views(), chunksize=4)
    result = {}
    for part, some in sets_of(rows).items():
        result[part] = r = {}
        for thing in ("ball", "pelvis"):
            for b in [*range(len(EDGES) - 1), "all"]:
                q = f"{thing}/{b}"
                n = sum(x["values"][f"{q}/n"] for x in some)
                r[q] = dict(n=n)
                if n < 30:
                    continue
                for name in ("both", "depth", "across", "last"):
                    r[q][name] = ratio(some, f"{q}/{name}/got", f"{q}/{name}/of")
                for name in ("without", "with"):
                    r[q][name] = 100 * sum(x["values"][f"{q}/{name}"] for x in some) / n
    (OUT / "capture.json").write_text(
        json.dumps(dict(edges_m=EDGES.tolist(), sets=result))
    )
    for part in SETS:
        for q, v in result[part].items():
            if "both" in v:
                f = lambda k: "{:.0f}% [{:.0f},{:.0f}]".format(*(100 * x for x in v[k]))  # noqa: E731, B023
                print(
                    part,
                    f"{q:10}",
                    f"{v['n']:6.0f}",
                    f"{v['without']:.0f}->{v['with']:.0f} cm",
                    *(f"{k} {f(k)}" for k in ("both", "depth", "across", "last")),
                )


if __name__ == "__main__":
    main()
