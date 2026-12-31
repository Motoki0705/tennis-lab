"""Place, steadiness and the speed after a shot, of every sampler of C. CPU only.

The peak is the highest speed of the ball in the first 0.3 s of the flight after a shot,
from places three frames apart (100 ms), so that the noise of single frames counts less. A
shot counts if the teacher has the ball at all times of this window.
"""

from __future__ import annotations

import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from common import ESTIMATES, EVALUATE, OUT, SETS, K, boot, views
from transfer import accel, by_clip, norm, sets_of

SAMPLERS = {
    "1": "steps-1-draw-every-4",
    "2": "steps-2-draw-every-4",
    "4": "steps-4-draw-every-4",
    "8": "steps-8-draw-every-4",
    "16 (C)": "steps-16-draw-every-4",
    "32": "steps-32-draw-every-4",
    "16 none": "steps-16-draw-none",
    "16 middle": "steps-16-draw-middle",
    "16 every": "steps-16-draw-every",
}
STRIDE, WINDOW = 3, 9


def peaks(ball: np.ndarray, z: dict, use: np.ndarray) -> list[float]:
    found = []
    for t in z["contact_seconds"][z["contact_kind"] == 0]:
        first = int(np.searchsorted(z["seconds"], t + 0.017))
        here = slice(first, first + WINDOW + 1)
        if first + WINDOW >= len(use) or not use[here].all():
            continue
        if (z["flight"][here] != z["flight"][first]).any() or z["flight"][first] < 0:
            continue
        x = ball[here]
        found.append(float(norm(x[STRIDE:] - x[:-STRIDE]).max() * 30 / STRIDE))
    return found


def one(path: Path) -> dict:
    z = dict(np.load(path))
    part, use = str(z["part"]), z["ball_use"]
    truth, posed = z["ball"].astype(np.float64), z["posed"]
    out: dict[str, float] = {}
    shots = []
    right = peaks(truth, z, use)

    def add(name: str, ball: np.ndarray, pelvis: np.ndarray | None) -> None:
        ball = ball.astype(np.float64)
        out[f"ball/{name}"] = float(100 * norm(ball - truth)[use].mean())
        out[f"ball_accel/{name}"] = accel(ball, truth, use & z["free"])
        mine = peaks(ball, z, use)
        for i, (a, b) in enumerate(zip(mine, right, strict=True)):
            shots.append(
                dict(name=name, clip=str(z["clip"]), shot=i, mine=a, teacher=b)
            )
        if right:
            out[f"peak_ratio/{name}"] = float(np.mean(np.divide(mine, right)))
            out[f"peak_wrong/{name}"] = float(np.abs(np.subtract(mine, right)).mean())
        if pelvis is not None:
            out[f"pelvis/{name}"] = float(
                100 * norm(pelvis - z["pelvis"])[posed].mean()
            )
            out[f"pelvis_accel/{name}"] = accel(
                pelvis.astype(np.float64), z["pelvis"], posed
            )

    for name, folder in SAMPLERS.items():
        with np.load(EVALUATE / folder / part / "predictions" / path.name) as p:
            pelvis = p["player_position"]
            # The slots of a side in the order that is closer to the teacher.
            for a in (0, 2):
                pair = pelvis[:, a : a + 2]
                keep = posed[:, a : a + 2]
                if z["slots"][a : a + 2].all():
                    d = [
                        norm(q - z["pelvis"][:, a : a + 2])[keep].sum()
                        for q in (pair, pair[:, ::-1])
                    ]
                    if d[1] < d[0]:
                        pelvis[:, a : a + 2] = pair[:, ::-1].copy()
            add(name, p["ball_3d"], pelvis)
    for g in ESTIMATES:
        for i in range(K + 1) if g == "main" else (K,):
            add(f"{g}@{i + 1}", z[f"ball_{g}"][i], z[f"pelvis_{g}"][i])
    return dict(part=part, clip=str(z["clip"]), values=out, shots=shots)


def main() -> None:
    with Pool(10) as pool:
        rows = pool.map(one, views(), chunksize=4)
    result = {}
    for part, some in sets_of(rows).items():
        names = sorted({n for r in some for n in r["values"]})
        result[part] = {n: boot(by_clip(some, n)) for n in names}
        result[part]["shots"] = [s for r in some for s in r["shots"]]
    (OUT / "peaks.json").write_text(json.dumps(result))
    for part in SETS:
        r = result[part]
        print(
            part,
            "shots x views:",
            len([s for s in r["shots"] if s["name"] == "16 (C)"]),
        )
        for n in (
            *SAMPLERS,
            "geometry@17",
            "halfway@17",
            "main@5",
            "main@9",
            "main@13",
            "main@17",
        ):
            print(
                f"{n:12}",
                " ".join(
                    f"{q} {r[f'{q}/{n}'][0]:.2f}[{r[f'{q}/{n}'][1]:.2f},{r[f'{q}/{n}'][2]:.2f}]"
                    for q in (
                        "ball",
                        "pelvis",
                        "ball_accel",
                        "pelvis_accel",
                        "peak_ratio",
                        "peak_wrong",
                    )
                ),
            )


if __name__ == "__main__":
    main()
