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

CLIPS = (
    "video_000/clip_000",
    "video_000/clip_007",
    "video_001/clip_001",
    "video_002/clip_013",
)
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


def listed_videos(matches: Path, manifest: Path) -> list[tuple[str, Path]]:
    """検証セットの一覧（run-i5086-validation-set/validation_set.json）にある映像。"""
    return [
        (f"{row['clip'].replace('/', '+')}+{camera}", matches / row["clip"].replace("/", "/clips/") / f"media/{camera}.mp4")
        for row in json.loads(manifest.read_text())["clips"]
        for camera in row["cameras"]
    ]


def tracknet_clips(root: Path, games: tuple[str, ...]) -> list[tuple[str, Path]]:
    clips = [
        json.loads(line) for line in (root / "clips.jsonl").read_text().splitlines()
    ]
    keys = [
        clip["clip_id"].replace("/", "+")
        for clip in clips
        if clip["clip_id"].split("/")[1] in games
    ]
    if not keys:
        raise ValueError(f"no TrackNet clip for {games}")
    return [(key, root / "shards" / f"{key}.bin") for key in keys]


def frames_of(path: Path):
    if path.suffix == ".bin":
        index = np.load(path.with_suffix(".npz"))
        data = path.read_bytes()
        for offset, length in zip(index["offset"], index["length"], strict=True):
            yield cv2.imdecode(
                np.frombuffer(data, np.uint8, int(length), int(offset)),
                cv2.IMREAD_COLOR,
            )
        return
    capture = cv2.VideoCapture(str(path))
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        yield frame


def load_inputs(
    path: Path,
    styles: tuple[str, ...],
    size: tuple[int, int],
    source_height: int | None,
) -> tuple[dict[str, np.ndarray], float]:
    """映像を 1 回読み、前処理ごとのモデル入力（uint8, N,H,W,3）と「入力元の幅 / モデル入力の幅」を返す。"""
    cv2.setNumThreads(1)
    height, width = size
    out: dict[str, list[np.ndarray]] = {style: [] for style in styles}
    native_width = 0
    for frame in frames_of(path):
        native_width = frame.shape[1]
        if source_height is None:
            if frame.shape[:2] != (HEIGHT, WIDTH):
                frame = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        elif source_height != frame.shape[0]:
            small = (round(source_height * 16 / 9), source_height)
            frame = cv2.resize(frame, small, interpolation=cv2.INTER_AREA)
        if "wasb" in out:  # 公式: RGB、アフィン変換（双線形）
            scale = width / frame.shape[1]
            matrix = np.array([[scale, 0, 0], [0, scale, 0]], np.float32)
            out["wasb"].append(
                cv2.warpAffine(
                    frame[:, :, ::-1], matrix, (width, height), flags=cv2.INTER_LINEAR
                )
            )
        if "totnet" in out:  # TOTNet 公式: BGR のまま Lanczos で縮小
            out["totnet"].append(
                cv2.resize(frame, (width, height), interpolation=cv2.INTER_LANCZOS4)
            )
    if not native_width:
        raise ValueError(f"no frame in {path}")
    return {
        style: np.stack(images) for style, images in out.items()
    }, native_width / width


def build(
    name: str, external: Path, size: tuple[int, int], device: torch.device
) -> torch.nn.Module:
    if name == "totnet":
        sys.path.insert(0, str(external / "TOTNet/src/model"))
        from TOTNet import TemporalConvNet

        path = external / "totnet_weights/totnet_tennis_best.pth"
        # 保存物に学習設定（EasyDict）が入っている。OrderedDict として読み、任意のコードは実行させない。
        with torch.serialization.safe_globals(
            [(OrderedDict, "easydict.EasyDict"), torch.device]
        ):
            state = torch.load(path, map_location="cpu", weights_only=True)[
                "state_dict"
            ]
        model = TemporalConvNet(input_shape=size, spatial_channels=64, num_frames=5)
        state = {key.removeprefix("module."): value for key, value in state.items()}
    else:
        sys.path.insert(0, str(external / "WASB-SBDT/src"))
        if name == "wasb":
            from models.hrnet import HRNet

            model = HRNet(
                OmegaConf.load(external / "WASB-SBDT/src/configs/model/wasb.yaml")
            )
            path = external / "wasb_weights/wasb_tennis_best.pth.tar"
        else:
            from models.unet2d import TrackNetV2

            model = TrackNetV2(9, 3, bilinear=True, halve_channel=False)
            path = external / "wasb_weights/tracknetv2_tennis_best.pth.tar"
        state = torch.load(path, map_location="cpu", weights_only=True)[
            "model_state_dict"
        ]
        state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def load_engine(name: str, folder: Path):
    """engines.py の TensorRT エンジンを、元のモデルと同じ呼び方にする。"""
    from engines import Engine

    engine = Engine(folder / name)
    if name == "totnet":
        return (lambda pixels: engine(pixels)["logits"].softmax(-1)), engine.batch
    return (lambda pixels: {0: engine(pixels)["logits"]}), engine.batch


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
        found.append(
            (
                float((xs * weight).sum() / total),
                float((ys * weight).sum() / total),
                total,
            )
        )
    return found


def track(
    candidates: list[list[tuple[float, float, float]]], limit: float | None
) -> np.ndarray:
    """公式の選び方。limit があれば前コマの点から limit 画素以内だけを残す（WASB の online tracker）。"""
    rows = np.full((len(candidates), 3), np.nan)
    for index, items in enumerate(candidates):
        if limit is not None and index and np.isfinite(rows[index - 1, 0]):
            px, py = rows[index - 1, :2]
            items = [
                item for item in items if np.hypot(item[0] - px, item[1] - py) < limit
            ]
        if items:
            rows[index] = max(items, key=lambda item: item[2])
    return rows


@torch.inference_mode()
def predict(model, name, frames, ratio, *, batch, stride, every, device, half):
    """frames を stride コマ間隔で見て、各コマの点を返す。every>1 なら every コマごとだけを対象にする。"""
    mean = torch.tensor(MEAN, device=device).view(1, 1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 1, 3, 1, 1)
    total = len(frames)
    source = torch.from_numpy(frames)
    targets = list(range(0, total, every))

    def images(
        indices: np.ndarray,
    ) -> torch.Tensor:  # (B,T) -> 正規化済み (B,T,3,H,W)。負の番号は黒画像
        flat = torch.from_numpy(np.maximum(indices, 0).reshape(-1))
        value = (
            source[flat]
            .to(device, non_blocking=True)
            .view(*indices.shape, *frames.shape[1:])
        )
        value = value.permute(0, 1, 4, 2, 3).float()
        value[torch.from_numpy(indices < 0).to(device)] = 0
        return (value / 255 - mean) / std

    if name == "totnet":  # 公式: 対象コマは 5 枚の最後。softmax の最大点を常に 1 点返す
        rows = np.full((total, 3), np.nan)
        for start in range(0, len(targets), batch):
            chosen = np.array(targets[start : start + batch])
            window = chosen[:, None] - np.arange(4, -1, -1)[None] * stride
            with torch.autocast("cuda", torch.float16, enabled=half):
                heat = model(images(window)).float()
            score, flat = heat.max(1)
            width = frames.shape[2]
            rows[chosen] = (
                torch.stack((flat % width, flat // width, score), 1)
                .double()
                .cpu()
                .numpy()
            )
        rows[:, :2] *= ratio
        return {"every1": rows}

    # WASB / TrackNetV2: 3 枚入力・3 枚出力。重なる窓の検出を全て集めてから 1 点を選ぶ。
    weighted = name == "wasb"
    starts = sorted(
        {
            s
            for t in targets
            for s in (t - 2 * stride, t - stride, t)
            if s >= 0 and s + 2 * stride < total
        }
    )
    detections: dict[int, list] = {}
    for begin in range(0, len(starts), batch):
        chosen = np.array(starts[begin : begin + batch])
        window = chosen[:, None] + np.arange(3)[None] * stride
        with torch.autocast("cuda", torch.float16, enabled=half):
            logits = model(images(window).flatten(1, 2))[0]
        heat = logits.float().sigmoid()
        active = (
            (heat.amax((2, 3)) > 0.5).cpu().numpy()
        )  # しきい値を超える画素がある出力だけを CPU へ送る
        maps = iter(heat[torch.from_numpy(active).to(device)].cpu().numpy())
        for item, first in enumerate(chosen):
            for offset in range(3):
                hits = (
                    blobs(next(maps), weighted=weighted) if active[item, offset] else []
                )
                found = [(x * ratio, y * ratio, s) for x, y, s in hits]
                detections.setdefault(int(first + offset * stride), []).append(
                    (int(first), found)
                )
    result = {}
    limit = 300 * frames.shape[2] * ratio / WIDTH if weighted and every == 1 else None
    for label in ("every1", "every3") if every == 1 and stride == 1 else ("every1",):
        rows = np.full((total, 3), np.nan)
        for phase in range(stride):  # stride>1 のときは同じ間隔の列ごとに追う
            order = range(phase, total, stride)
            lists = [
                [
                    p
                    for first, found in detections.get(t, [])
                    if label == "every1" or first % 3 == 0
                    for p in found
                ]
                for t in order
            ]
            rows[phase::stride] = track(lists, limit)
        result[label] = rows
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["tracknetv2", "wasb", "totnet"])
    parser.add_argument("--source", choices=("meiji", "tracknet", "matches"), required=True)
    parser.add_argument("--videos", type=Path, help="source=matches の映像の一覧")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--input-height", type=int, default=288, help="モデル入力の高さ"
    )
    parser.add_argument(
        "--source-height", type=int, help="入力元を一度この高さに縮小する（既定は 720）"
    )
    parser.add_argument("--stride", type=int, default=1, help="入力コマの間隔")
    parser.add_argument(
        "--every", type=int, default=1, help="何コマごとに採点対象とするか"
    )
    parser.add_argument("--limit", type=int, help="先頭の映像数（動作確認用）")
    parser.add_argument("--batch", type=int, default=8, help="WASB・TrackNetV2 の窓数")
    parser.add_argument(
        "--totnet-batch",
        type=int,
        default=1,
        help="TOTNet の窓数（1 窓で約 2 GB 以上使う）",
    )
    parser.add_argument("--half", action="store_true", help="FP16 autocast で推論する")
    parser.add_argument("--engines", type=Path, help="TensorRT エンジンの親フォルダ（engines.py）。バッチ数もエンジンに合わせる")
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = True
    # 専用メモリを超えると共有メモリに落ちて極端に遅くなるため、超える前に失敗させる。
    torch.cuda.set_per_process_memory_fraction(0.9)
    device = torch.device("cuda")
    size = (args.input_height, args.input_height * 16 // 9)
    if size[0] % 8 or size[1] % 8:
        raise ValueError(f"input size must be a multiple of 8: {size}")
    if args.source == "matches":
        videos = listed_videos(args.data, args.videos)
    elif args.source == "meiji":
        videos = meiji_videos(args.data)
    else:
        videos = tracknet_clips(args.data, ("game8", "game9", "game10"))
    videos = videos[: args.limit]
    variant = f"in{args.input_height}_src{args.source_height or 720}_stride{args.stride}_every{args.every}"
    variant += "_trt16" if args.engines else "_fp16" if args.half else ""
    styles = tuple(
        sorted({"totnet" if name == "totnet" else "wasb" for name in args.models})
    )
    if args.engines and (size != (288, 512) or args.half):
        raise ValueError("the engines are made for an input of 288x512")
    batch_of = {name: args.totnet_batch if name == "totnet" else args.batch for name in args.models}
    if args.engines:
        loaded = {name: load_engine(name, args.engines) for name in args.models}
        models, batch_of = ({name: pair[index] for name, pair in loaded.items()} for index in (0, 1))
    else:
        models = {name: build(name, args.external, size, device) for name in args.models}
    folder = args.output / args.source
    info = {
        name: {
            "model": name,
            "variant": variant,
            "half": args.half,
            "frames": 0,
            "inference_seconds": 0.0,
        }
        for name in args.models
    }
    if args.source == "matches":  # 中断したときは、保存済みの映像を飛ばして続ける
        done = {key for key, _ in videos if all((folder / name / variant / f"{key}.npz").exists() for name in args.models)}
        print(f"{len(done)} of {len(videos)} videos already predicted", flush=True)
        videos = [video for video in videos if video[0] not in done]
    with ProcessPoolExecutor(6) as pool:
        waiting = list(videos)
        window = []
        # 先読みする映像の数。入力が大きいと 1 映像が数 GB になるので、高さ 288 で 6、576 で 2、720 で 1。
        ahead = max(1, round(6 * (288 / args.input_height) ** 2))
        if args.source == "matches":  # 1 映像が最長 4,506 コマあるので、先読みは 2 本まで
            ahead = min(ahead, 2)
        while waiting or window:
            while waiting and len(window) < ahead:
                key, path = waiting.pop(0)
                window.append(
                    (
                        key,
                        pool.submit(
                            load_inputs, path, styles, size, args.source_height
                        ),
                    )
                )
            key, future = window.pop(0)
            inputs, ratio = future.result()
            for name, model in models.items():
                frames = inputs["totnet" if name == "totnet" else "wasb"]
                torch.cuda.reset_peak_memory_stats()
                tick = time.time()
                rows = predict(
                    model,
                    name,
                    frames,
                    ratio,
                    batch=batch_of[name],
                    stride=args.stride,
                    every=args.every,
                    device=device,
                    half=args.half,
                )
                record = info[name]
                record["inference_seconds"] += time.time() - tick
                record["frames"] += len(range(0, len(frames), args.every))
                record["peak_allocated_gib"] = max(
                    record.get("peak_allocated_gib", 0.0),
                    torch.cuda.max_memory_allocated() / 2**30,
                )
                target = folder / name / variant
                target.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(target / f"{key}.part.npz", num_frames=len(frames), **rows)
                (target / f"{key}.part.npz").rename(target / f"{key}.npz")
                (target / "run.json").write_text(json.dumps(record, indent=1))
    for record in info.values():
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
