"""#4894 E004: does the archived loader reproduce the official ViT-L? CPU, FP32, 8 real frames.

``reference`` imports nothing but the official repository. ``compare`` uses the extraction path.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

import conditions as c

SAVED = c.REFERENCE / "official-vitl.safetensors"


def reference(data: Path) -> None:
    import av
    import cv2
    import numpy as np

    c.check_official()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(c.OFFICIAL))
    from src.hub.backbones import _clean_backbone_key, vjepa2_1_vit_large_384

    # Every second source frame of a train clip, as in its 30 Hz table.
    video = data / "tennis_multiview/matches/match_001/clips/clip_000/media/cam0.mp4"
    frames = []
    with av.open(str(video)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index % 2 == 0:
                rgb = frame.to_ndarray(format="rgb24")
                frames.append(cv2.resize(rgb, (768, 448), interpolation=cv2.INTER_AREA))
            if len(frames) == 8:
                break
    rgb = np.stack(frames)
    x = (rgb.astype(np.float32) / 255 - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
    model, _ = vjepa2_1_vit_large_384(pretrained=False)
    state = torch.load(c.CHECKPOINT, map_location="cpu", weights_only=True, mmap=True)["ema_encoder"]
    loaded = model.load_state_dict(_clean_backbone_key(state), strict=True)
    video_x = torch.from_numpy(x).permute(3, 0, 1, 2).unsqueeze(0)
    with torch.inference_mode():
        tokens = dict(video=model.eval()(video_x)[0], image=model(video_x[:, :, :1])[0])
    c.REFERENCE.mkdir(exist_ok=True)
    save_file({"rgb": torch.from_numpy(rgb).contiguous(), **{k: v.contiguous() for k, v in tokens.items()}}, SAVED)
    print(json.dumps(dict(loaded=str(loaded), **{k: list(v.shape) for k, v in tokens.items()})), flush=True)


def compare() -> None:
    c.use_source()
    from src.tasks.mono_scene_fm.features.encoders import forward
    from src.tasks.mono_scene_fm.features.prefill import differences

    model, config, saved = c.load_vitl(), c.condition("l-w64"), load_file(SAVED)
    report = {}
    with torch.inference_mode():
        for kind, frames in (("video", saved["rgb"]), ("image", saved["rgb"][:1])):
            expected = saved[kind].reshape(config.spec.shape(len(frames)))
            stored = forward(config, model, frames)
            report[kind] = dict(equal_as_bf16=torch.equal(stored, expected.bfloat16()))
            with torch.autocast("cpu", dtype=torch.bfloat16):
                report[kind]["bf16_autocast"] = differences(expected, forward(config, model, frames))
    print(json.dumps(report), flush=True)
    if not all(r["equal_as_bf16"] for r in report.values()):
        raise SystemExit("The extraction path differs from the official code")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("step", nargs="?", choices=["reference", "compare"])
    args = parser.parse_args()
    if args.step is None:
        # Both sides call their package ``src``. One interpreter cannot hold the two.
        for step in ("reference", "compare"):
            subprocess.run([sys.executable, __file__, "--data", str(args.data), step], check=True)
    elif args.step == "reference":
        reference(args.data)
    else:
        compare()
