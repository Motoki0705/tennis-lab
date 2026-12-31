"""One small file per view with every step of the three generations. CPU only.

python collect.py I N    # the I-th of N shares of the views
"""

from __future__ import annotations

import json
import sys

import numpy as np
import torch
from common import CACHE, CKPT, ESTIMATES, EVENTS, FRAMES, INPUTS

from src.tasks.mono_scene_fm.allmatch.inputs import AllMatchInputs, occupied
from src.tasks.mono_scene_fm.evaluation.body import Body
from src.tasks.mono_scene_fm.evaluation.metrics import correspondence, present_slots
from src.tasks.mono_scene_fm.events.scores import Around, known_in
from src.tasks.mono_scene_fm.selfcorrect import estimates
from src.tasks.mono_scene_fm.selfcorrect.data import Views
from src.tasks.mono_scene_fm.training.data import Example

WRISTS = [20, 21]


def shapes(e: Example, joints: np.ndarray, ball: np.ndarray) -> dict[str, np.ndarray]:
    """What the teacher hides or lets cross in the image of this camera."""
    camera, posed = e.camera(), e.teacher["player_smpl_valid"]
    px, front = camera.project(joints)  # F,4,22,2
    here = posed & front.all(-1)
    low = np.where(here[..., None], px.min(2), np.nan) - 8  # the skin is wider
    high = np.where(here[..., None], px.max(2), np.nan) + 8
    size = np.clip(high - low, 0, None)
    area = size.prod(-1)
    depth = (joints[:, :, 0] @ camera.rotation[2]) + camera.translation[2]
    covered = np.zeros(posed.shape)  # the share of the box behind a nearer player
    for a in range(4):
        for b in range(4):
            if a == b:
                continue
            both = np.clip(
                np.minimum(high[:, a], high[:, b]) - np.maximum(low[:, a], low[:, b]),
                0,
                None,
            ).prod(-1)
            share = np.nan_to_num(both / area[:, a]) * (depth[:, b] < depth[:, a])
            covered[:, a] = np.maximum(covered[:, a], share)
    spot, seen = camera.project(ball)
    far = ball @ camera.rotation[2] + camera.translation[2]
    inside = ((spot[:, None] >= low) & (spot[:, None] <= high)).all(-1)
    behind = (inside & (depth < far[:, None])).any(1)
    outside = ~seen | (spot < 0).any(-1) | (spot >= [768, 448]).any(-1)
    return dict(
        covered=covered,
        ball_px=spot,
        ball_depth=far,
        ball_behind=behind,
        ball_on_player=inside.any(1),
        ball_outside=outside,
        pelvis_px=px[:, :, 0],
    )


def main() -> None:
    share, shares = int(sys.argv[1]), int(sys.argv[2])
    torch.set_num_threads(1)
    CACHE.mkdir(parents=True, exist_ok=True)
    data = Views(INPUTS, AllMatchInputs(INPUTS / "inputs"), frames=FRAMES)
    body, _ = Body.load(CKPT, torch.device("cpu"))
    clips = json.loads(EVENTS.read_text())["clips"]
    rows = [(p, r) for p, rs in data.scored_rows().items() for r in rs]
    for part, row in rows[share::shares]:
        goal = CACHE / row["file"]
        if goal.exists():
            continue
        table = data.source.read(row)
        slots = occupied(row)
        e = Example(row, table, data.teacher.read(row, table), (), player_slots=slots)
        truth = body.skeleton(e.target())
        posed, camera = e.teacher["player_smpl_valid"], e.camera()
        known = known_in(clips[row["clip"]], e)
        around = Around.of(e, known)
        found: dict[str, np.ndarray] = {}
        poses = {}
        for name, root in ESTIMATES.items():
            seen = estimates.load(root / part / row["file"])
            if seen.slots != slots:
                raise ValueError(f"{row['file']}: other players")
            motions = [body.skeleton(s) for s in seen.scenes]
            order, _ = correspondence(
                motions[-1].pelvis, truth.pelvis, posed, present_slots(e)
            )
            motions = [m.ordered(order) for m in motions]
            found[f"ball_{name}"] = np.stack([m.ball for m in motions])
            found[f"pelvis_{name}"] = np.stack([m.pelvis for m in motions])
            relative = np.stack([m.relative for m in motions])
            wrong = np.linalg.norm(relative - truth.relative, axis=-1).mean(-1)
            found[f"mpjpe_{name}"] = (1000 * wrong).astype(np.float32)
            found[f"wrist_{name}"] = relative[:, :, :, WRISTS]
            poses[name] = relative
        moved = poses["main"] - poses["geometry"]
        found["pose_moved"] = np.square(moved).sum(-1).mean(-1)
        found["pose_kept"] = (moved[1:] * moved[:-1]).sum(-1).mean(-1)
        joints = truth.relative + truth.pelvis[..., None, :]
        goal_tmp = goal.with_suffix(".tmp.npz")
        np.savez(
            goal_tmp,
            part=part,
            clip=row["clip"],
            camera=row["camera"],
            slots=slots,
            ball=truth.ball,
            pelvis=truth.pelvis,
            wrist=truth.relative[:, :, WRISTS],
            ball_use=e.teacher["ball_weight"] > 0,
            posed=posed,
            seconds=around.seconds,
            flight=around.flight,
            free=around.free,
            nearest=around.nearest,
            between=around.between,
            **{f"near_{k}": v for k, v in around.near.items()},
            contact_seconds=np.array([c.seconds for c in known.contacts]),
            contact_kind=np.array([c.kind for c in known.contacts]),
            center=camera.center,
            rotation=camera.rotation,
            translation=camera.translation,
            **shapes(e, joints, truth.ball),
            **found,
        )
        goal_tmp.rename(goal)
    print("done", share, flush=True)


if __name__ == "__main__":
    main()
