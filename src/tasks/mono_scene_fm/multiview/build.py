"""Stages: stills, paint, check (held-out errors), publish. Sources are never written."""

from __future__ import annotations

import argparse
import subprocess
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.geometry.triangulation import PointRejection
from src.utils.io import save_json
from src.utils.paths import PROJECT_ROOT

from ..generate_dataset.dataset import publish
from . import observe, report, validate
from .ball3d import CONFIG, reconstruct
from .lens import LensCamera
from .paint import Paint, draw
from .solve import Rig, aligned, fit
from .source import CAMERAS, HASHES_SHA, RECORDINGS, Clip, load

VERSION = "meiji3-ball3d-v1"
# One camera set per recording. The held-out comparison with shared sets is in E028.
GROUPS = tuple((r,) for r in RECORDINGS)
MIN_VALID = 0.5  # share of frames with a point; the 57 clips have 3% or 50% and more


def seed(root: Path) -> list[LensCamera]:
    return observe.rough_cameras(observe.manual_points(root))


def adopt(
    clips: Sequence[Clip], paint: Paint, start: Sequence[LensCamera]
) -> tuple[dict[str, Rig], dict[str, Any]]:
    """Refit each group on all of its clips once the held-out errors are known."""
    rigs, info = {}, {}
    for group in GROUPS:
        own = [c for c in clips if c.recording in group]
        rig, info["+".join(group)] = fit(own, validate.pooled(paint, own), start)
        rigs.update(dict.fromkeys(group, rig))
    return rigs, info


def calibration(rigs: dict[str, Rig]) -> dict[str, Any]:
    result = {}
    for recording, rig in rigs.items():
        views = {}
        for camera, clock in zip(rig.cameras, rig.clocks[recording], strict=True):
            p = camera.pinhole
            views[p.camera_id] = dict(
                lens=camera.model,
                k=camera.k,
                K=p.intrinsic.tolist(),
                R=p.rotation.tolist(),
                t=p.translation.tolist(),
                center=p.center.tolist(),
                clock=asdict(clock),
            )
        result[recording] = views
    return result


def save_clip(rigs: dict[str, Rig], output: Path, clip: Clip) -> dict[str, Any]:
    """Axes: time base (camera whose frames index the row), view, frame."""
    rig = rigs[clip.recording]
    fields: dict[str, list[np.ndarray]] = {}
    for base in range(len(CAMERAS)):
        result, error = reconstruct(rig, clip, base)
        observed = np.isfinite(aligned(rig, clip, base)).all(-1)
        row = dict(
            ball_3d=result.positions,
            valid=result.valid,
            reason=result.reasons,
            observed=observed,
            used=result.inliers,
            reprojection_px=error.astype(np.float32),
            view_frame=rig.times(clip, base),
        )
        for key, value in row.items():
            fields.setdefault(key, []).append(value)
    path = output / f"{clip.name.replace('/', '-')}.npz"
    np.savez(
        path,
        raw_frame=np.add.outer(clip.start, np.arange(clip.uv.shape[1])),
        **{key: np.stack(value) for key, value in fields.items()},
    )
    valid = np.stack(fields["valid"])
    return dict(
        clip=clip.name,
        file=path.name,
        sha256=file_sha256(path),
        frames=clip.uv.shape[1],
        valid=dict(zip(CAMERAS, valid.sum(1).tolist(), strict=True)),
        media_sha256=[m.sha256 for m in clip.media],
        annotation_sha256=[a.sha256 for a in clip.annotations],
    )


def publish_version(
    root: Path, work: Path, output: Path, clips: Sequence[Clip], paint: Paint
) -> dict[str, Any]:
    check = work / "check"
    rigs, info = adopt(clips, paint, seed(root))
    validation = dict(
        held_out=report.held_out(check, clips),
        omitted_line=report.omitted_lines(check, rigs, paint),
        saved_per_clip=report.saved(root, check, clips, paint),
        net_tape_error_m=report.tape(rigs, work, clips),
        camera_geometry=report.geometry(rigs),
        clock_continuity_frames=report.continuity(rigs),
        two_view_error_m=report.pairs(rigs, clips),
    )
    tables = validation["held_out"]["recording"]
    with publish(output) as pending:
        save_json(calibration(rigs), pending / "calibration.json")
        save_json(validation, pending / "validation.json")
        observe.save_paint(paint, pending / "paint.npz")
        (pending / "overlays").mkdir()
        for recording, rig in rigs.items():
            names = [c.name for c in clips if c.recording == recording]
            for name in (names[0], names[len(names) // 2], names[-1]):
                for camera, lens in zip(CAMERAS, rig.cameras, strict=True):
                    image = draw(observe.load_still(work, name, camera), lens)
                    file = f"{name.replace('/', '-')}-{camera}.jpg"
                    cv2.imwrite(str(pending / "overlays" / file), image)
        with ProcessPoolExecutor(4) as pool:
            rows = list(pool.map(partial(save_clip, rigs, pending), clips))
        for row in rows:
            recording = row["clip"].split("/")[0]
            row["held_out_px"] = tables[recording]["clips"][row["clip"]]
            row["usable"] = row["valid"]["cam0"] >= MIN_VALID * row["frames"]
        code = {
            p.name: file_sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))
        }
        commit = subprocess.check_output(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
        save_json(
            dict(
                schema_version=1,
                version=output.name,
                base_commit=commit,  # the code hashes identify uncommitted modules
                code_sha256=code,
                source_sha256=dict(ball_hashes=HASHES_SHA, manual=observe.MANUAL_SHA),
                settings=dict(ball=asdict(CONFIG), min_valid=MIN_VALID, groups=GROUPS),
                reasons={r.name: int(r) for r in PointRejection},
                cameras=CAMERAS,
                fit=info,
                files={
                    name: file_sha256(pending / name)
                    for name in ("calibration.json", "validation.json", "paint.npz")
                },
                clips=rows,
            ),
            pending / "manifest.json",
        )
    return dict(sha256=file_sha256(output / "manifest.json"), clips=len(rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("stills", "paint", "check", "publish"))
    parser.add_argument(
        "--root", type=Path, required=True, help="has data/ and archive/"
    )
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="parent of the published version")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    clips = load(args.root)
    paint_file = args.work / "paint.npz"
    if args.stage == "stills":
        print(observe.make_stills(args.work, clips, args.workers))
        return
    if args.stage == "paint":
        if paint_file.exists():
            raise FileExistsError(paint_file)
        observe.save_paint(
            observe.observe(args.root, args.work, clips, args.workers), paint_file
        )
        return
    paint = observe.load_paint(paint_file)
    if args.stage == "check":
        directory = args.work / "check"
        start = seed(args.root)
        print(validate.run_missing(clips, paint, start, directory, args.workers))
    elif args.output is None:
        parser.error("publish needs --output")
    else:
        output = args.output / VERSION
        print(publish_version(args.root, args.work, output, clips, paint))


if __name__ == "__main__":
    main()
