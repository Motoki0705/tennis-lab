"""Measure one pinned Co-DINO PT16 control on the shared continuous windows."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

import torch
from media_plan import open_series
from protocol import BASELINE_RUN
from run_sequence import configure_threads
from speed import speed_manifest
from temporal_speed import measure_control

from src.utils.checksum import dual_sha256
from src.utils.inference_benchmark import Backend
from src.utils.io import write_json_atomic

CODINO_SPEED_COMMIT = "829cda0d08fde4b5347a26e28a565d8f7c31266a"
CODINO_CODE = "knowledge/runs/run-meiji-codetr-dinov3-detection/codino.py"
CODINO_CODE_SHA256 = "8859fe10d16fccb86c9325af7e8e7220206139bdcff1297faabc07c3205482b3"
MMCV_OPS_SHA256 = "3fd5ee74099fe5872923093fb16567c67dc9a23eeac7874f4a0d7270233d0531"
WEIGHTS = {
    "codino-swin-l": "co_dino_5scale_swin_large_16e_o365tococo.pth",
    "codino-vit-l": "pytorch_model.pth",
}
CONDITIONS = tuple(f"{name}/pt16" for name in WEIGHTS)


def pinned_source() -> bytes:
    source = subprocess.check_output(
        ["git", "show", f"{CODINO_SPEED_COMMIT}:{CODINO_CODE}"]
    )
    if sha256(source).hexdigest() != CODINO_CODE_SHA256:
        raise ValueError("The Co-DINO adapter differs from the agreed Git blob")
    return source


def upstream_pythonpath(root: Path) -> str:
    return os.pathsep.join(
        str(path)
        for path in (
            Path.cwd(),
            root / "Co-DETR",
            root / "mmcv-v1.5.0",
            root / "python-deps",
            BASELINE_RUN,
        )
    )


def verify_ops(root: Path) -> None:
    if dual_sha256(root / "python-deps/codino_mmcv_ops.so") != MMCV_OPS_SHA256:
        raise ValueError("The Co-DINO MMCV extension differs from its PT16 receipt")


@contextmanager
def pinned_adapter() -> Iterator[ModuleType]:
    with TemporaryDirectory(prefix="codino-speed-") as directory:
        path = Path(directory) / "codino.py"
        path.write_bytes(pinned_source())
        spec = spec_from_file_location("_pinned_codino_speed", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load the pinned Co-DINO source at {path}")
        module = module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
            yield module
        finally:
            del sys.modules[spec.name]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=WEIGHTS, required=True)
    for name in ("cohort", "source", "codino-assets", "manifest", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    if (
        not os.environ.get("TENNIS_RUN_ID")
        or os.environ.get("TENNIS_GPU_RESOURCE") != "all"
    ):
        raise RuntimeError("Co-DINO timing requires an exclusive shared queue job")

    configure_threads()
    series = open_series(args.cohort, args.source)
    manifest = json.loads(args.manifest.read_bytes())
    if (
        manifest != speed_manifest(series)
        or dual_sha256(args.manifest) != args.plan_sha256
    ):
        raise ValueError("The Co-DINO input differs from the fixed speed manifest")
    root = args.codino_assets
    verify_ops(root)
    with pinned_adapter() as codino:
        assets = codino.Assets(args.model, root / "Co-DETR", root / WEIGHTS[args.model])
        assets.verify()
        device = torch.device("cuda:0")
        codino._cuda_limits(device)
        adapter = codino.benchmark_adapter(assets, Backend.PT16, device, None)
        evidence = {
            "adapter_commit": CODINO_SPEED_COMMIT,
            "adapter_sha256": CODINO_CODE_SHA256,
            "source_commit": codino.UPSTREAM_COMMIT,
            "config": assets.release.config,
            "weight_sha256": assets.weight_sha256,
            "mmcv_commit": codino.MMCV_COMMIT,
            "mmcv_ops_sha256": MMCV_OPS_SHA256,
            "batch_size": 1,
            "input_chw": list(codino.ENGINE_CHW),
            "added_score_cutoff": None,
            "lookahead_source_frames": 0,
        }
        report = measure_control(
            adapter, series, manifest, args.plan_sha256, f"{args.model}/pt16", evidence
        )
    write_json_atomic(args.output, report)


if __name__ == "__main__":
    main()
