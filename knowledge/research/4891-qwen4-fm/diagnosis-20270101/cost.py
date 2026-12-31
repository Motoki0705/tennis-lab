"""The time of a step and of a drawing, from the nine samplers of LSF 4976. CPU only."""

from __future__ import annotations

import json
import re

import numpy as np
from common import EVALUATE, OUT, SETS


def drawings(name: str) -> int:
    k, found = int(name.split("-")[1]), re.search(r"every(?:-(\d+))?$", name)
    if name.endswith("middle"):
        return 1
    if found is None:
        return 0
    every = int(found.group(1) or 1)
    return sum(i % every == 0 for i in range(1, k))


def main() -> None:
    seen = json.loads((EVALUATE / "samplers.json").read_text())
    counts = {n: (int(n.split("-")[1]), drawings(n)) for n in seen}
    out: dict = dict(samplers=[], fit={})
    for n, (k, d) in counts.items():
        row = dict(name=n, steps=k, drawings=d)
        for p in SETS:
            e = seen[n][p]
            row[p] = dict(
                ms=1000 * e["seconds_per_frame"],
                ball_cm=100 * e["errors"]["ball_m"],
                pelvis_cm=100 * e["errors"]["pelvis_m"],
                mpjpe_mm=e["errors"]["mpjpe_mm"],
            )
        out["samplers"].append(row)
        print(n, k, d, {p: {a: round(b, 1) for a, b in row[p].items()} for p in SETS})
    a = np.array([[1, k, d] for k, d in counts.values()], float)
    for p in SETS:
        y = np.array([r[p]["ms"] for r in out["samplers"]])
        c = np.linalg.lstsq(a, y, rcond=None)[0]
        out["fit"][p] = dict(
            zip(("fixed", "step", "drawing"), c.tolist(), strict=True),
            worst=float(np.abs(a @ c - y).max()),
        )
        print(p, "ms per frame", {k: round(v, 3) for k, v in out["fit"][p].items()})
    (OUT / "cost.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
