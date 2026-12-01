"""Read back the public exports and draw a few original Meiji source frames."""

import argparse
import runpy
import sys
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import patch

import cv2
import numpy as np
from audit_display import (
    BUNDLE,
    FACES,
    MESH_EQUAL_ATOL_M,
    REGRESSOR,
    SMPLX,
    make_renderer,
)
from geometry import render_rotation
from inputs import BENCHMARK, check_hash, json_bytes, read_json, sha256
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from src.tennis_scene.archive import load_scene_result
from src.tennis_scene.visualization.blender.export.gaps import fill_short_gaps
from src.tennis_scene.visualization.blender.export.pointcache import read_pc2
from src.tennis_scene.visualization.player_view.bundle import (
    PlayerViewBundleConfig,
    export_player_view_bundle,
)
from src.tennis_scene.visualization.rendering.multiview import MultiviewSceneRenderer
from src.tennis_scene.visualization.rendering.smpl_court import (
    load_smpl_joint_regressor,
)
from src.utils.rendering.mesh_renderer import MeshRenderer

GAP_CLIP = "video_000/clip_024"
GAP_PLAYER = 1
GAP_FRAME = 229
JUMP_CLIP = "video_000/clip_012"
COMMON_SHOT = Path("src/tennis_scene/visualization/blender/shots/common.py")


class VisibilityKeys:
    def __init__(self) -> None:
        self.keys: dict[str, dict[int, bool]] = {"hide_render": {}, "hide_viewport": {}}
        self.hide_render = self.hide_viewport = False

    def keyframe_insert(self, name: str, *, frame: int) -> None:
        self.keys[name][frame] = getattr(self, name)


def shot_visibility() -> Any:
    """Load the repo's bpy-free visibility helper with stand-ins for imports."""
    mathutils = ModuleType("mathutils")
    mathutils.Vector = mathutils.Quaternion = object
    with patch.dict(sys.modules, {"bpy": ModuleType("bpy"), "mathutils": mathutils}):
        return runpy.run_path(str(COMMON_SHOT))["_key_visibility"]


def verify_blender(
    bundle: Path, expected_cap: int, scene: Any, world: np.ndarray, wanted_player: int
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    manifest = read_json(bundle / "manifest.json")
    if (
        manifest["player_max_gap_frames"] != expected_cap
        or manifest["fps"] != scene.fps
        or manifest["num_frames"] != scene.num_frames
    ):
        raise ValueError("Unexpected Blender CLI export configuration")
    valid = np.load(bundle / manifest["player_valid"], allow_pickle=False)
    key_visibility = shot_visibility()
    hashes: dict[str, str] = {}
    player_vertices = None
    for i, entry in enumerate(manifest["players"]):
        assert entry["track_id"] == scene.player_track_ids[i]
        pc2 = bundle / entry["pc2"]
        values, start, step = read_pc2(pc2)
        assert (start, step) == (0, 1)
        fill = fill_short_gaps(
            world[i], scene.player_smpl_valid[i], max_gap_frames=expected_cap
        )
        np.testing.assert_array_equal(valid[i], fill.valid)
        assert entry["filled_frames"] == list(fill.filled_frames)
        np.testing.assert_allclose(
            values,
            np.where(valid[i, :, None, None], fill.values, 0),
            rtol=0,
            atol=MESH_EQUAL_ATOL_M,
        )
        keys = VisibilityKeys()
        key_visibility(keys, valid[i])
        for channel in ("hide_render", "hide_viewport"):
            expected_changes = np.flatnonzero(
                np.r_[True, valid[i, 1:] != valid[i, :-1]]
            )
            assert list(keys.keys[channel]) == expected_changes.tolist()
            assert (
                list(keys.keys[channel].values())
                == (~valid[i, expected_changes]).tolist()
            )
        hashes[entry["pc2"]] = sha256(pc2)
        if entry["track_id"] == wanted_player:
            player_vertices = values[GAP_FRAME - 1 : GAP_FRAME + 2].copy()
    assert player_vertices is not None
    return (
        valid,
        player_vertices,
        {
            "frames": scene.num_frames,
            "players": len(manifest["players"]),
            "fps": scene.fps,
            "player_max_gap_frames": expected_cap,
            "added_mesh_frames": int((valid & ~scene.player_smpl_valid).sum()),
            "lost_mesh_frames": int((~valid & scene.player_smpl_valid).sum()),
            "pc2_sha256": hashes,
            "manifest_sha256": sha256(bundle / "manifest.json"),
            "visibility_keys_match": True,
        },
    )


def verify_player_view(
    scene_path: Path,
    output: Path,
    scene: Any,
    world: np.ndarray,
    start: int,
    stop: int,
    players: tuple[int, ...],
) -> dict[str, Any]:
    path = export_player_view_bundle(
        scene_path=scene_path,
        smpl_faces_path=FACES.resolve(),
        smpl_joint_regressor_path=REGRESSOR.resolve(),
        smplx_model_path=SMPLX.resolve(),
        output_dir=output,
        config=PlayerViewBundleConfig((start, stop), players),
    )
    manifest = read_json(path)
    f = range(start, stop)
    np.testing.assert_array_equal(np.load(output / "source_frames.npy"), f)
    np.testing.assert_array_equal(
        np.load(output / "source_time_seconds.npy"), np.arange(start, stop) / scene.fps
    )
    rows = [scene.player_track_ids.tolist().index(p) for p in players]
    mask = scene.player_smpl_valid[rows, start:stop]
    for name in (
        "player_smpl_valid",
        "player_observed",
        "player_valid",
        "player_heading_valid",
    ):
        np.testing.assert_array_equal(
            np.load(output / f"{name}.npy"), getattr(scene, name)[rows, start:stop]
        )
    mats = np.load(output / "body_to_court_rotation.npy")
    reference = render_rotation(
        scene.player_yaw[rows, start:stop][mask],
        scene.smpl_global_orient[rows, start:stop][mask],
    )
    np.testing.assert_allclose(mats[mask], reference, rtol=0, atol=2e-6)
    assert np.all(mats[~mask] == 0)
    for j, r in enumerate(rows):
        values, origin, step = read_pc2(output / manifest["players"][j]["pc2"])
        assert (origin, step) == (0, 1)
        np.testing.assert_allclose(
            values[mask[j]],
            world[r, start:stop][mask[j]],
            rtol=0,
            atol=MESH_EQUAL_ATOL_M,
        )
        assert np.all(values[~mask[j]] == 0)
    return {
        "clip_frames_half_open": [start, stop],
        "player_ids": list(players),
        "valid_mesh_frames": int(mask.sum()),
        "missing_mesh_frames": int((~mask).sum()),
        "fps": manifest["fps"],
        "manifest_sha256": sha256(path),
    }


def pc2_figure(
    output: Path, frames: np.ndarray, mask: np.ndarray, faces: np.ndarray
) -> None:
    fig = Figure(figsize=(9, 3.4), dpi=128, facecolor="white")
    FigureCanvasAgg(fig)
    mesh = MeshRenderer(faces)
    root_reg = load_smpl_joint_regressor(REGRESSOR.resolve())[0]
    for col, (vertices, visible) in enumerate(zip(frames, mask, strict=True)):
        ax = fig.add_subplot(1, len(frames), col + 1, projection="3d")
        ax.view_init(elev=13, azim=-42)
        ax.set(xlim=(-0.65, 0.65), ylim=(-0.65, 0.65), zlim=(-1.14, 1.05))
        ax.set_box_aspect((1.3, 1.3, 2.19))
        ax.set_title(
            f"f{GAP_FRAME - 1 + col}  " + ("vertex fill" if col == 1 else "saved")
        )
        ax.set_axis_off()
        if visible:
            root = root_reg @ vertices
            mesh.render_3d(ax, vertices - root, color="#337890", alpha=1)
    fig.savefig(output, bbox_inches="tight")
    fig.clear()


def examples(root: Path, blender: Path, audit: Path, output: Path) -> None:
    fixed = read_json(BUNDLE / "evaluation-manifest.json")
    if read_json(audit)["evaluation_manifest_sha256"] != sha256(
        BUNDLE / "evaluation-manifest.json"
    ):
        raise ValueError("Display audit does not refer to the fixed input")
    clips = {c["clip_id"]: c for c in fixed["clips"] if c["split"] == "val"}
    clip_data = {c["clip_id"]: c for c in read_json(audit)["clips"]}
    output.mkdir(parents=True, exist_ok=False)
    figures = []
    checks = {}
    for clip_id in (GAP_CLIP, JUMP_CLIP):
        clip = clips[clip_id]
        scene_path = root / clip["scene"]["path"]
        check_hash(scene_path, clip["scene"]["sha256"])
        check_hash(
            root / clip["scene_metadata"]["path"], clip["scene_metadata"]["sha256"]
        )
        videos = {c["camera_id"]: root / c["path"] for c in clip["cameras"]}
        for c in clip["cameras"]:
            check_hash(root / c["path"], c["sha256"])
        scene = load_scene_result(scene_path)
        renderer = make_renderer()
        windows = {"rapid-turn": [779, 781, 787]}
        if clip_id == GAP_CLIP:
            wraps = [
                x
                for x in clip_data[clip_id]["rotation_events"]
                if x["class"] == "01_wrap_only"
                and x.get("raw_left_yaw_linear_deg", 0) > 180
            ]
            wrap = min(wraps, key=lambda x: x["rendered_body_so3_step_deg"])
            windows = {
                "wrap": wrap["frames"],
                "gap": [GAP_FRAME - 1, GAP_FRAME, GAP_FRAME + 1],
            }
            world = renderer._build_players_smpl_vertices_court(scene)
            default_valid, vertices, checks["blender_default"] = verify_blender(
                blender / "default", 12, scene, world, GAP_PLAYER
            )
            zero_valid, _, checks["blender_no_fill"] = verify_blender(
                blender / "no-fill", 0, scene, world, GAP_PLAYER
            )
            p = scene.player_track_ids.tolist().index(GAP_PLAYER)
            assert default_valid[p, GAP_FRAME] and not zero_valid[p, GAP_FRAME]
            figure = output / "clip_024-pc2-gap.png"
            faces = np.load(blender / "default" / "smpl_faces.npy")
            pc2_figure(
                figure, vertices, default_valid[p, GAP_FRAME - 1 : GAP_FRAME + 2], faces
            )
            figures.append(
                {
                    "file": figure.name,
                    "sha256": sha256(figure),
                    "frames": windows["gap"],
                }
            )
            selected = tuple(sorted({GAP_PLAYER, wrap["player"]}))
            span = [f for frames in windows.values() for f in frames]
            checks["player_view"] = verify_player_view(
                scene_path,
                output / "player-view",
                scene,
                world,
                min(span),
                max(span) + 1,
                selected,
            )
            del world
        with MultiviewSceneRenderer(
            scene, renderer, videos, width=960
        ) as figure_renderer:
            for label, frames in windows.items():
                for frame in frames:
                    path = output / f"{clip_id.split('/')[-1]}-{label}-f{frame:04d}.jpg"
                    img = figure_renderer.render(frame)
                    if not cv2.imwrite(
                        str(path),
                        cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 88],
                    ):
                        raise OSError(f"Could not write {path}")
                    figures.append(
                        {
                            "file": path.name,
                            "sha256": sha256(path),
                            "clip_id": clip_id,
                            "frame": frame,
                            "camera_source_frames": {
                                c["camera_id"]: c["source_frame_start"] + frame
                                for c in clip["cameras"]
                            },
                        }
                    )
        del renderer, scene, figure_renderer
    (output / "examples.json").write_bytes(
        json_bytes({"checks": checks, "figures": figures})
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK)
    parser.add_argument("--blender", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    examples(args.benchmark, args.blender, args.audit, args.output)
