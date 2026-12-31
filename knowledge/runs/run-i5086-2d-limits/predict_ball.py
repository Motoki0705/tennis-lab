"""TrackNetV2・WASB・TOTNet の公式テニス重みで、球の中心を全コマ予測して保存する。

前処理・後処理は各公式実装に合わせる。出力は 1 映像 1 npz（座標は入力元の画素）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf

CLIPS = ("video_000/clip_000", "video_000/clip_007", "video_001/clip_001", "video_002/clip_013")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
WIDTH, HEIGHT = 1280, 720  # 学習データ（TrackNet の配布画像）と同じ大きさ


def meiji_videos(root: Path) -> list[tuple[str, Path]]:
    videos = []
    for clip in CLIPS:
        video, name = clip.split("/")
        for cam in range(3):
            path = root / f"videos/{video}/clips/{name}/media/cam{cam}.mp4"
            videos.append((f"{video}+{name}+cam{cam}", path))
    return videos


def tracknet_clips(root: Path, games: tuple[str, ...]) -> list[tuple[str, Path]]:
    clips = [json.loads(line) for line in (root / "clips.jsonl").read_text().splitlines()]
    keys = [clip["clip_id"].replace("/", "+") for clip in clips if clip["clip_id"].split("/")[1] in games]
    if not keys:
        raise ValueError(f"no TrackNet clip for {games}")
    return [(key, root / "shards" / f"{key}.bin") for key in keys]


def frames_of(path: Path):
    if path.suffix == ".bin":
        index = np.load(path.with_suffix(".npz"))
        data = path.read_bytes()
        for offset, length in zip(index["offset"], index["length"], strict=True):
            yield cv2.imdecode(np.frombuffer(data, np.uint8, int(length), int(offset)), cv2.IMREAD_COLOR)
        return
    capture = cv2.VideoCapture(str(path))
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        yield frame


def load_inputs(path: Path, style: str, size: tuple[int, int], source_height: int | None) -> tuple[np.ndarray, float]:
    """映像を読み、モデル入力（uint8, N,H,W,3）と「入力元の幅 / モデル入力の幅」を返す。"""
    cv2.setNumThreads(1)
    height, width = size
    out, native_width = [], 0
    for frame in frames_of(path):
        native_width = frame.shape[1]
        if source_height is None:
            if frame.shape[:2] != (HEIGHT, WIDTH):
                frame = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        elif source_height != frame.shape[0]:
            small = (round(source_height * 16 / 9), source_height)
            frame = cv2.resize(frame, small, interpolation=cv2.INTER_AREA)
        if style == "wasb":  # 公式: RGB、アフィン変換（双線形）
            scale = width / frame.shape[1]
            matrix = np.array([[scale, 0, 0], [0, scale, 0]], np.float32)
            out.append(cv2.warpAffine(frame[:, :, ::-1], matrix, (width, height), flags=cv2.INTER_LINEAR))
        else:  # TOTNet 公式: BGR のまま Lanczos で縮小
            out.append(cv2.resize(frame, (width, height), interpolation=cv2.INTER_LANCZOS4))
    if not out:
        raise ValueError(f"no frame in {path}")
    return np.stack(out), native_width / width


def build(name: str, external: Path, size: tuple[int, int], device: torch.device) -> torch.nn.Module:
    if name == "totnet":
        sys.path.insert(0, str(external / "TOTNet/src/model"))
        from TOTNet import TemporalConvNet

        path = external / "totnet_weights/totnet_tennis_best.pth"
        # 保存物に学習設定（EasyDict）が入っている。OrderedDict として読み、任意のコードは実行させない。
        with torch.serialization.safe_globals([(OrderedDict, "easydict.EasyDict"), torch.device]):
            state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
        model = TemporalConvNet(input_shape=size, spatial_channels=64, num_frames=5)
        state = {key.removeprefix("module."): value for key, value in state.items()}
    else:
        sys.path.insert(0, str(external / "WASB-SBDT/src"))
        if name == "wasb":
            from models.hrnet import HRNet

            model = HRNet(OmegaConf.load(external / "WASB-SBDT/src/configs/model/wasb.yaml"))
            path = external / "wasb_weights/wasb_tennis_best.pth.tar"
        else:
            from models.unet2d import TrackNetV2

            model = TrackNetV2(9, 3, bilinear=True, halve_channel=False)
            path = external / "wasb_weights/tracknetv2_tennis_best.pth.tar"
        state = torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"]
        state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def blobs(heatmap: np.ndarray, *, weighted: bool) -> list[tuple[float, float, float]]:
    """WASB 公式の連結成分による検出（しきい値 0.5）。"""
    if heatmap.max() <= 0.5:
        return []
    count, labels = cv2.connectedComponents((heatmap > 0.5).astype(np.uint8))
    found = []
    for label in range(1, count):
        ys, xs = np.where(labels == label)
        weight = heatmap[ys, xs] if weighted else np.ones(len(xs), np.float32)
        total = float(weight.sum())
        found.append((float((xs * weight).sum() / total), float((ys * weight).sum() / total), total))
    return found


def track(candidates: list[list[tuple[float, float, float]]], limit: float | None) -> np.ndarray:
    """公式の選び方。limit があれば前コマの点から limit 画素以内だけを残す（WASB の online tracker）。"""
    rows = np.full((len(candidates), 3), np.nan)
    for index, items in enumerate(candidates):
        if limit is not None and index and np.isfinite(rows[index - 1, 0]):
            px, py = rows[index - 1, :2]
            items = [item for item in items if np.hypot(item[0] - px, item[1] - py) < limit]
        if items:
            rows[index] = max(items, key=lambda item: item[2])
    return rows


@torch.inference_mode()
def predict(model, name, frames, ratio, *, batch, stride, every, device):
    """frames を stride コマ間隔で見て、各コマの点を返す。every>1 なら every コマごとだけを対象にする。"""
    mean = torch.tensor(MEAN, device=device).view(1, 1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 1, 3, 1, 1)
    total = len(frames)
    source = torch.from_numpy(frames)
    targets = list(range(0, total, every))

    def images(indices: np.ndarray) -> torch.Tensor:  # (B,T) -> 正規化済み (B,T,3,H,W)。負の番号は黒画像
        flat = torch.from_numpy(np.maximum(indices, 0).reshape(-1))
        value = source[flat].to(device, non_blocking=True).view(*indices.shape, *frames.shape[1:])
        value = value.permute(0, 1, 4, 2, 3).float()
        value[torch.from_numpy(indices < 0).to(device)] = 0
        return (value / 255 - mean) / std

    if name == "totnet":  # 公式: 対象コマは 5 枚の最後。softmax の最大点を常に 1 点返す
        rows = np.full((total, 3), np.nan)
        for start in range(0, len(targets), batch):
            chosen = np.array(targets[start : start + batch])
            window = chosen[:, None] - np.arange(4, -1, -1)[None] * stride
            heat = model(images(window))
            score, flat = heat.max(1)
            width = frames.shape[2]
            rows[chosen] = torch.stack((flat % width, flat // width, score), 1).double().cpu().numpy()
        rows[:, :2] *= ratio
        return {"every1": rows}

    # WASB / TrackNetV2: 3 枚入力・3 枚出力。重なる窓の検出を全て集めてから 1 点を選ぶ。
    weighted = name == "wasb"
    starts = sorted({s for t in targets for s in (t - 2 * stride, t - stride, t) if s >= 0 and s + 2 * stride < total})
    detections: dict[int, list] = {}
    for begin in range(0, len(starts), batch):
        chosen = np.array(starts[begin : begin + batch])
        window = chosen[:, None] + np.arange(3)[None] * stride
        value = images(window)
        heat = model(value.flatten(1, 2))[0].sigmoid().cpu().numpy()
        for item, first in enumerate(chosen):
            for offset in range(3):
                found = [(x * ratio, y * ratio, s) for x, y, s in blobs(heat[item, offset], weighted=weighted)]
                detections.setdefault(int(first + offset * stride), []).append((int(first), found))
    result = {}
    limit = 300 * frames.shape[2] * ratio / WIDTH if weighted and every == 1 else None
    for label in ("every1", "every3") if every == 1 and stride == 1 else ("every1",):
        rows = np.full((total, 3), np.nan)
        for phase in range(stride):  # stride>1 のときは同じ間隔の列ごとに追う
            order = range(phase, total, stride)
            lists = [
                [p for first, found in detections.get(t, []) if label == "every1" or first % 3 == 0 for p in found]
                for t in order
            ]
            rows[phase::stride] = track(lists, limit)
        result[label] = rows
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["tracknetv2", "wasb", "totnet"])
    parser.add_argument("--source", choices=("meiji", "tracknet"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input-height", type=int, default=288, help="モデル入力の高さ")
    parser.add_argument("--source-height", type=int, help="入力元を一度この高さに縮小する（既定は 720）")
    parser.add_argument("--stride", type=int, default=1, help="入力コマの間隔")
    parser.add_argument("--every", type=int, default=1, help="何コマごとに採点対象とするか")
    parser.add_argument("--limit", type=int, help="先頭の映像数（動作確認用）")
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    size = (args.input_height, args.input_height * 16 // 9)
    if size[0] % 8 or size[1] % 8:
        raise ValueError(f"input size must be a multiple of 8: {size}")
    videos = meiji_videos(args.data) if args.source == "meiji" else tracknet_clips(args.data, ("game8", "game9", "game10"))
    videos = videos[: args.limit]
    variant = f"in{args.input_height}_src{args.source_height or 720}_stride{args.stride}_every{args.every}"
    with ProcessPoolExecutor(4) as pool:
        for name in args.models:
            target = args.output / args.source / name / variant
            target.mkdir(parents=True, exist_ok=True)
            model = build(name, args.external, size, device)
            style = "totnet" if name == "totnet" else "wasb"
            torch.cuda.reset_peak_memory_stats()
            begin, count, busy = time.time(), 0, 0.0
            rest = [(key, (path, style, size, args.source_height)) for key, path in videos]
            window = [(key, pool.submit(load_inputs, *task)) for key, task in rest[:3]]
            rest = rest[3:]
            while window:  # 先読みは 3 映像まで（メモリを抑える）
                key, future = window.pop(0)
                frames, ratio = future.result()
                if rest:
                    next_key, task = rest.pop(0)
                    window.append((next_key, pool.submit(load_inputs, *task)))
                tick = time.time()
                rows = predict(model, name, frames, ratio, batch=args.batch, stride=args.stride, every=args.every, device=device)
                busy += time.time() - tick
                count += len(range(0, len(frames), args.every))
                np.savez_compressed(target / f"{key}.npz", num_frames=len(frames), **rows)
            info = {"model": name, "variant": variant, "frames": count, "seconds": time.time() - begin,
                    "inference_seconds": busy, "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30}
            (target / "run.json").write_text(json.dumps(info, indent=1))
            print(json.dumps(info), flush=True)
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
