"""Extract exact native frames from the checksum-pinned v6 input clips."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

from src.tennis_scene.meiji_v6.inputs import sha256_file

W, H = 420, 338
HEADER, FOOTER = 44, 40
TILE_H = HEADER + H + FOOTER
LEFT, RIGHT = (255, 145, 42), (62, 78, 250)
NOSE, MESH, REF = (10, 229, 255), (24, 153, 255), (85, 231, 76)
FG, MUTED, BG = (249, 248, 241), (192, 188, 173), (30, 28, 23)


def put(image, text, x, y, *, size=0.52, color=FG, thickness=1):
    cv2.putText(
        image,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        size,
        color,
        thickness,
        cv2.LINE_AA,
    )


def image_file(path, bgr):
    if not cv2.imwrite(str(path), bgr, (cv2.IMWRITE_PNG_COMPRESSION, 2)):
        raise OSError(f"Could not save {path}")


def pinned_frames(media, frames):
    """Use integer PTS to identify display-order frame numbers in the CFR input."""
    path = Path(media["path"])
    if sha256_file(path) != media["sha256"]:
        raise ValueError(f"Video SHA-256 mismatch: {path}")
    with av.open(str(path)) as file:
        stream = file.streams.video[0]
        stream.codec_context.thread_count = 2
        assert (
            float(stream.average_rate) == media["fps"] and stream.start_time is not None
        )
        assert (stream.width, stream.height, stream.frames) == (
            media["width"],
            media["height"],
            media["frames"],
        )
        step = Fraction(1, stream.average_rate) / stream.time_base
        assert step.denominator == 1
        last = None
        for index in sorted(frames):
            assert 0 <= index < stream.frames
            pts = stream.start_time + index * int(step)
            if last is None or index - last > 75:
                file.seek(pts, stream=stream, backward=True, any_frame=False)
                decoder = file.decode(stream)
            for decoded in decoder:
                if decoded.pts is None or decoded.time_base != stream.time_base:
                    raise ValueError(f"Unexpected decoding timestamp in {path}")
                if decoded.pts >= pts:
                    break
            else:
                raise ValueError(f"Missing expected frame {index} in {path}")
            if decoded.pts != pts:
                raise ValueError(
                    f"Decoded PTS {decoded.pts} differs from frame {index} PTS {pts} in {path}"
                )
            bgr = decoded.to_ndarray(format="bgr24")
            assert bgr.shape == (media["height"], media["width"], 3)
            yield index, pts, bgr
            last = index


def crop_window(views, width, height):
    candidates = []
    for view in views:
        root, mesh, reference, feet, head = view["projected"]
        anchors = [p for p in (root, mesh, reference, feet, head) if p is not None]
        if root is not None and feet is not None and head is not None:
            scale = max(20.0, np.linalg.norm(np.subtract(head, feet)))
            anchors += [
                xy
                for xy in view["uv"].values()
                if np.linalg.norm(np.subtract(xy, root)) < scale
            ]
        elif not anchors:
            anchors = list(view["uv"].values())
        candidates.extend(anchors)
    if not candidates:
        raise ValueError(
            "Neither the fitted player nor the 2D observations project into the camera"
        )
    coords = np.asarray(candidates)
    low, high = coords.min(axis=0), coords.max(axis=0)
    cx, cy = (low + high) / 2
    span_x, span_y = high - low
    crop_h = min(
        int(max(90.0, span_y * 1.30, span_x * 1.30 * H / W)), height, int(width * H / W)
    )
    crop_w = int(crop_h * W / H)
    left = int(np.clip(round(cx - crop_w / 2), 0, width - crop_w))
    top = int(np.clip(round(cy - crop_h / 2), 0, height - crop_h))
    return left, top, crop_w, crop_h


def draw_panel(bgr, case, sample, view, window):
    left, top, width, height = window
    panel = np.full((TILE_H, W, 3), BG, np.uint8)
    player = panel[HEADER : HEADER + H]
    player[:] = cv2.resize(
        bgr[top : top + height, left : left + width],
        (W, H),
        interpolation=cv2.INTER_LINEAR,
    )

    def uv(pt):
        return int(round((pt[0] - left) * W / width)), int(
            round((pt[1] - top) * H / height)
        )

    for i, xy in view["uv"].items():
        joint = int(i)
        color = NOSE if joint == 0 else LEFT if joint % 2 else RIGHT
        point = uv(xy)
        cv2.circle(player, point, 4, (13, 13, 13), 2, cv2.LINE_AA)
        cv2.circle(
            player,
            point,
            3,
            color,
            -1 if joint in view["inlier_joints"] else 1,
            cv2.LINE_AA,
        )
    root, mesh, reference = view["projected"][:3]
    if root is not None:
        for endpoint, color in ((mesh, MESH), (reference, REF)):
            if endpoint is not None:
                a, b = uv(root), uv(endpoint)
                length = np.linalg.norm(np.subtract(a, b))
                if length >= 4:
                    tip = min(0.45, 12 / length)
                    cv2.arrowedLine(
                        player, a, b, (12, 12, 12), 5, cv2.LINE_AA, tipLength=tip
                    )
                    cv2.arrowedLine(player, a, b, color, 2, cv2.LINE_AA, tipLength=tip)
                else:
                    cv2.circle(player, b, 2, color, -1, cv2.LINE_AA)
        cv2.circle(player, uv(root), 2, (250, 250, 250), -1, cv2.LINE_AA)
    put(
        panel,
        f"{case['clip']}  P{case['player']}  f{sample['frame']}  {view['id']}",
        9,
        18,
        size=0.56,
        thickness=1,
    )
    strength = "strong ref" if sample["strong"] else "weak ref"
    put(
        panel,
        f"{sample['position']}   source f{view['source_frame']}   {strength}   error {sample['heading_error_deg']:.1f} deg",
        9,
        35,
        size=0.43,
        color=MUTED,
    )
    legend_y = HEADER + H + 16
    put(panel, "L", 9, legend_y, color=LEFT)
    put(panel, "R", 28, legend_y, color=RIGHT)
    put(panel, "nose", 48, legend_y, color=NOSE)
    put(panel, f"mesh ({view['mesh_facing']})", 100, legend_y, color=MESH)
    put(panel, f"ref ({view['reference_facing']})", 224, legend_y, color=REF)
    note = "solid: triangulation inlier; ring: other visible observation"
    if not view["uv"]:
        note = "No visible 2D keypoints in this camera"
    elif root is not None and not (
        0 <= root[0] < bgr.shape[1] and 0 <= root[1] < bgr.shape[0]
    ):
        note = "Projected root lies outside this camera image"
    put(panel, note, 9, legend_y + 16, size=0.43, color=MUTED)
    return panel


def sample_path(visual, case, sample, camera):
    return (
        visual
        / case["id"]
        / f"{sample['position']}_f{sample['frame']:04d}_{camera}.png"
    )


def render(visual, plan):
    visual.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(2)
    cases = plan["cases"]
    requests = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    crop = {}
    for case in cases:
        (visual / case["id"]).mkdir()
        for i, media in enumerate(plan["media"][case["clip"]]):
            camera = media["id"]
            views = [s["views"][i] for s in case["samples"]]
            assert {view["id"] for view in views} == {camera}
            crop[(case["id"], camera)] = crop_window(
                views, media["width"], media["height"]
            )
            for sample, view in zip(case["samples"], views, strict=True):
                assert (
                    view["source_frame"]
                    == media["source_frame_start"] + sample["frame"]
                )
                requests[case["clip"]][camera][sample["frame"]].append(
                    (case, sample, view)
                )
    sheet_paths = {}
    evidence = []
    for clip, media_list in plan["media"].items():
        for media in media_list:
            camera = media["id"]
            slots = requests[clip][camera]
            for frame, pts, bgr in pinned_frames(media, slots.keys()):
                for case, sample, view in slots[frame]:
                    window = crop[(case["id"], camera)]
                    tile = draw_panel(bgr, case, sample, view, window)
                    path = sample_path(visual, case, sample, camera)
                    image_file(path, tile)
                    evidence.append(
                        {
                            "id": case["id"],
                            "clip": clip,
                            "player": case["player"],
                            "camera": camera,
                            "sample_position": sample["position"],
                            "clip_frame": frame,
                            "original_recording_frame": view["source_frame"],
                            "clip_video_pts": pts,
                            "crop_left": window[0],
                            "crop_top": window[1],
                            "crop_width": window[2],
                            "crop_height": window[3],
                            "path": str(path.relative_to(visual)),
                        }
                    )
            print(f"{clip} {camera}: {len(slots)} distinct native frames", flush=True)
    assert len(evidence) == 12 * len(cases)
    for case in cases:
        cams = [m["id"] for m in plan["media"][case["clip"]]]
        panels = [
            np.hstack(
                [
                    cv2.imread(str(sample_path(visual, case, s, camera)))
                    for camera in cams
                ]
            )
            for s in case["samples"]
        ]
        assert len(cams) == 4 and len(panels) == 3
        width = W * len(cams)
        banner = np.full((53, width, 3), BG, np.uint8)
        put(
            banner,
            f"{case['id']}  {case['clip']}  P{case['player']}  f{case['start']}-{case['end']}  |  {case['kind']}",
            9,
            21,
            size=0.65,
        )
        put(
            banner,
            f"{case['frames']} rows  /  strong {case['strong']}  /  strong >=135 deg {case['strong_ge135']}  /  GVHMR {case['representative_camera']}",
            9,
            42,
            size=0.52,
            color=MUTED,
        )
        path = visual / case["id"] / "sheet.png"
        image_file(path, np.vstack((banner, *panels)))
        sheet_paths[case["id"]] = str(path.relative_to(visual))
    with (visual / "samples.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, list(evidence[0]))
        writer.writeheader()
        writer.writerows(evidence)
    header = [
        "# E012 映像索引",
        "",
        "各一覧は横に cam0〜cam3、縦に区間の始め・中央・終わりを並べた 4×3 枚。区間が短いときは同じ frame が複数の位置に出る。",
        "基準の root を起点として水平 0.72 m の矢印を投影した。橙は mesh の前方、緑は鼻と両耳で符号を付けた幾何参照の前方。青は観測の左、赤は右、黄は鼻。塗りつぶしは三角測量に使った点、輪郭だけは採用されなかった可視点。括弧内の front・side・back は座標から求めたカメラに対する向き。",
        "フレーム対応、切り抜き範囲、個別画像パスは [samples.csv](samples.csv) を参照。",
        "",
        "| 一覧 | 種別 | clip / 選手 | 始め・中央・終わり | 該当行 / 強い行 / 強い135°以上 | 幾何参照との角度 |",
        "|---|---|---|---|---:|---:|",
    ]
    for case in cases:
        header.append(
            f"| [{case['id']}]({sheet_paths[case['id']]}) | {case['kind']} | {case['clip']} P{case['player']} | "
            f"{case['start']}・{case['middle']}・{case['end']} | {case['frames']} / {case['strong']} / {case['strong_ge135']} | "
            f"{case['error_min_deg']:.1f}–{case['error_max_deg']:.1f}° |"
        )
    (visual / "README.md").write_text("\n".join(header) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--visual", type=Path, required=True)
    args = parser.parse_args()
    render(args.visual, json.loads(args.plan.read_bytes()))
