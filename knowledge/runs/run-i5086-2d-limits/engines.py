"""検出器の TensorRT エンジンを作る（export は CPU、build は GPU）。

畳み込みなど重い部分だけを FP16 にする。座標の計算を FP16 で行うと、値の刻みが粗くなって枠や点がずれるので、
YOLO の枠の復号、TOTNet の softmax、DINO の transformer と枠の出力は FP32 に残す。バッチ数は固定する。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from predict_ball import build as build_ball

from src.utils.models.tensorrt_artifacts import (
    EXPORT_MANIFEST,
    EngineBundle,
    ExportManifest,
    InputProfile,
)
from src.utils.models.tensorrt_build import build_bundle, export_bundle
from src.utils.models.tensorrt_runtime import TensorRTRunner

OPSET = 19
BATCH = {"tracknetv2": 8, "wasb": 8, "totnet": 4, "yolov8x-640": 4, "yolov8x-1280": 2, "dino-swinl": 2}
YOLO_SHAPE = {640: (384, 640), 1280: (736, 1280)}  # 1920x1080 を縦横比を保って縮め、32 の倍数まで余白を足した大きさ
DINO_SHAPE = (750, 1333)  # 1920x1080 を短辺 800・長辺 1333 以下に縮めた大きさ


class First(torch.nn.Module):
    """公式実装の {0: 出力} から出力だけを取り出す。"""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        result: torch.Tensor = self.model(pixels)[0]
        return result


class YoloRaw(torch.nn.Module):
    """復号前の枠の分布とクラスのロジット。"""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model
        head = model.model[-1]
        head.forward = lambda features: head.forward_head(features, **head.one2many)

    def forward(self, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.model(pixels)
        return raw["boxes"], raw["scores"]


class ExactMaxPool3d(torch.nn.Module):
    """AdaptiveMaxPool3d と同じ計算を、固定の大きさの最大値だけで行う（ONNX に同じ演算がないため）。"""

    def __init__(self, size: tuple[int, int, int]) -> None:
        super().__init__()
        self.size = size

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        frames, height, width = (int(length) for length in value.shape[-3:])
        count, rows, columns = self.size
        if height % rows or width % columns:
            raise ValueError("the picture must shrink by a whole number")
        step = (height // rows, width // columns)
        small = torch.nn.functional.max_pool3d(value, (1, *step), (1, *step))
        bins = [(index * frames // count, -(-(index + 1) * frames // count)) for index in range(count)]
        return torch.cat([small[:, :, first:last].amax(2, keepdim=True) for first, last in bins], 2)


def source_of(name: str, root: Path, external: Path) -> Path:
    if name.startswith("yolov8x"):
        return root / "ckpt/yolo/yolov8x.pt"
    if name == "dino-swinl":
        return root / "ckpt/dino/checkpoint0029_4scale_swin.pth"
    return external / {"totnet": "totnet_weights/totnet_tennis_best.pth", "wasb": "wasb_weights/wasb_tennis_best.pth.tar",
                       "tracknetv2": "wasb_weights/tracknetv2_tennis_best.pth.tar"}[name]  # fmt: skip


def to_onnx(path: Path, model: torch.nn.Module, shape: tuple[int, ...], outputs: list[str]) -> None:
    """FP32 で書き出してから FP16 へ変換する（CPU の FP16 の畳み込みは非常に遅いため）。入出力は FP32。"""
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16
    from onnxruntime.transformers.onnx_model import OnnxModel

    with TemporaryDirectory(dir=path.parent, prefix=".export-") as folder, torch.no_grad():
        source = Path(folder) / "fp32.onnx"
        torch.onnx.export(model.eval(), (torch.zeros(shape),), str(source), input_names=["pixels"], output_names=outputs,
                          opset_version=OPSET, dynamo=False)  # fmt: skip
        typed = convert_float_to_float16(onnx.load(source), keep_io_types=True)
    OnnxModel.graph_topological_sort(typed.graph)
    onnx.save_model(typed, path)


def export_dino(path: Path, root: Path) -> None:
    from onnxruntime.transformers import float16

    from src.submodules.models.dino.onnx_export import export_dino_onnx

    original = float16.convert_float_to_float16

    def mixed(model, **options):  # type: ignore[no-untyped-def]
        """Swin（/model/backbone/backbone.0）だけを FP16 にする。"""
        keep = [node.name for node in model.graph.node if not node.name.startswith("/model/backbone/backbone.0/")]
        print(f"DINO: {len(model.graph.node) - len(keep)} nodes in FP16, {len(keep)} in FP32", flush=True)
        if len(keep) in (0, len(model.graph.node)):
            raise ValueError("unexpected node names in the DINO graph")
        typed = original(model, node_block_list=keep, **options)
        # 変換は、FP32 に残す複数の演算が同じ入力を読むと、同じ型変換を重ねて作る。中身の同じものは 1 つにする。
        written: dict[str, tuple[object, ...]] = {}
        nodes = []
        for node in typed.graph.node:
            body = (node.op_type, tuple(node.input), tuple(item.SerializeToString() for item in node.attribute))
            if node.output[0] not in written:
                nodes.append(node)
            elif node.op_type != "Cast" or written[node.output[0]] != body:
                raise ValueError(f"two different nodes write {node.output[0]}")
            written[node.output[0]] = body
        print(f"DINO: {len(typed.graph.node) - len(nodes)} repeated casts removed", flush=True)
        kept = [type(node).FromString(node.SerializeToString()) for node in nodes]
        del typed.graph.node[:]
        typed.graph.node.extend(kept)
        return typed

    with patch.object(float16, "convert_float_to_float16", mixed):
        export_dino_onnx(source_of("dino-swinl", root, root), root / "third_party/DINO", path, *DINO_SHAPE)


def export(name: str, target: Path, root: Path, external: Path) -> None:
    batch = BATCH[name]

    def write(path: Path) -> None:
        if name == "dino-swinl":
            export_dino(path, root)
        elif name.startswith("yolov8x"):
            from ultralytics import YOLO

            model = YOLO(source_of(name, root, external)).model.fuse().eval()
            to_onnx(path, YoloRaw(model), (batch, 3, *YOLO_SHAPE[int(name.split("-")[1])]), ["boxes", "scores"])
        else:
            model = build_ball(name, external, (288, 512), torch.device("cpu"))
            if name == "totnet":
                model.softmax = torch.nn.Identity()
                for block in (model.block1, model.block2, model.block3):
                    block.pool3d = ExactMaxPool3d(block.pool3d.output_size)
                to_onnx(path, model, (batch, 5, 3, 288, 512), ["logits"])
            else:
                to_onnx(path, First(model), (batch, 9, 288, 512), ["logits"])

    export_bundle(target, model=name, settings={"batch": batch, "opset": OPSET}, sources={"checkpoint": source_of(name, root, external)}, export=write)


def compile_engine(name: str, target: Path, workspace_mib: int) -> None:
    spec = ExportManifest.model_validate_json((target / EXPORT_MANIFEST).read_bytes()).inputs["pixels"]
    shape = (BATCH[name], *spec.shape[1:])
    least = (1, *spec.shape[1:]) if spec.shape[0] == -1 else shape  # DINO だけ、書き出しのバッチ数が可変
    build_bundle(target, {"pixels": InputProfile(minimum=least, optimum=shape, maximum=shape)}, device=torch.device("cuda:0"),
                 workspace_bytes=workspace_mib * 2**20)  # fmt: skip


class Engine:
    """固定バッチのエンジン。足りない分は 0 で埋め、その出力は捨てる。"""

    def __init__(self, folder: Path) -> None:
        self.bundle = EngineBundle.read(folder)
        self.runner = TensorRTRunner(self.bundle, torch.device("cuda:0"))
        profile = self.bundle.engine.profiles["pixels"]
        self.batch = profile.maximum[0]

    def __call__(self, pixels: torch.Tensor) -> dict[str, torch.Tensor]:
        count = len(pixels)
        if count > self.batch:
            raise ValueError(f"expected at most {self.batch} inputs, got {count}")
        if count < self.batch:
            pixels = torch.cat([pixels, pixels.new_zeros((self.batch - count, *pixels.shape[1:]))])
        return {name: value[:count].float() for name, value in self.runner({"pixels": pixels}).items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "build"))
    parser.add_argument("names", nargs="+", choices=list(BATCH))
    parser.add_argument("--root", type=Path, required=True, help="ckpt と third_party がある repo root")
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--engines", type=Path, required=True)
    parser.add_argument("--workspace-mib", type=int, default=4096)
    args = parser.parse_args()
    args.engines.mkdir(parents=True, exist_ok=True)
    for name in args.names:
        target = (args.engines / name).resolve()
        if args.action == "export":
            export(name, target, args.root, args.external.resolve())
        else:
            compile_engine(name, target, args.workspace_mib)
        print(f"{args.action} {name}: done", flush=True)


if __name__ == "__main__":
    main()
