"""Replay pinned inputs through PT, ORT CPU, or a checked TensorRT plan."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import torch
from export_temporal_onnx import EXPORT_RECEIPT, MODELS, load_pinned, model_paths
from qualification_metrics import sampled_device_peak
from sequence_contract import SeriesKey
from temporal_onnx import (
    MEMORY,
    PLUGIN,
    PLUGIN_VERSION,
    Bindings,
    Detector,
    Execute,
    bind_host,
)

from src.utils.checksum import dual_sha256
from src.utils.inference_benchmark import _cuda_measurements
from src.utils.inference_parity import DetectionOutput, compare_detections
from src.utils.io import write_json_atomic
from src.utils.models.tensorrt_artifacts import (
    EXPORT_MANIFEST,
    ONNX_FILE,
    PLAN_FILE,
    EngineBundle,
    ExportManifest,
    InputProfile,
    require_digests,
)
from src.utils.models.tensorrt_build import build_bundle
from src.utils.models.tensorrt_runtime import TensorRTRunner, tensorrt_module

MEDIA_SHA256 = "a91275dfed5bcc79a9bc32fce558c7b349210dce2f45d0bd97a6af95ba666d82"
STATE_TENSORS = (*MEMORY, "output_embed", "boxes", "logits", "ids", "disappear_time")
CPU_STATE_ATOL = 0.002
CPU_STATE_RTOL = 0.005
RAW_OUTLIER_PX = 0.10
SCORE_THRESHOLD = 0.50


def _artifacts(directory: Path, model: str, variants: set[str]) -> dict[str, Any]:
    receipt: dict[str, Any] = json.loads((directory / EXPORT_RECEIPT).read_text())
    _, _, pins = model_paths(Path("."), model)
    if (
        receipt["model"] != model
        or receipt["variant"] not in variants
        or receipt["assets"] != pins.describe()
    ):
        raise ValueError(f"Artifact receipt does not match {model}: {directory}")
    for name, graph in receipt["graphs"].items():
        require_digests(directory / name, graph["files"], dual_sha256)
    return receipt


def _ort_executor(path: Path, threads: int) -> Execute:
    ort = import_module("onnxruntime")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    required = {value.name for value in session.get_inputs()}
    outputs = [value.name for value in session.get_outputs()]
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError(f"Unexpected ORT execution providers: {path}")

    def run(inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if inputs.keys() != required:
            raise ValueError(f"Unexpected ORT input names: {path}")
        values = session.run(outputs, {name: t.numpy() for name, t in inputs.items()})
        return {
            name: torch.from_numpy(val)
            for name, val in zip(outputs, values, strict=True)
        }

    return run


def _init_trt_plugins(variant: str) -> None:
    trt = tensorrt_module()
    logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger, "")
    if (
        variant == "plugin-fp16"
        and trt.get_plugin_registry().get_creator(PLUGIN, PLUGIN_VERSION, "") is None
    ):
        raise RuntimeError(f"TensorRT has no registered {PLUGIN} v{PLUGIN_VERSION}")


def read_engines(
    directory: Path, evidence: Mapping[str, Any]
) -> dict[str, EngineBundle]:
    engines = {name: EngineBundle.read(directory / name) for name in evidence["graphs"]}
    for name, bundle in engines.items():
        if bundle.export.onnx_files != evidence["graphs"][name]["files"]:
            raise ValueError(f"TensorRT engine uses different ONNX files at {name}")
    return engines


def engine_plan_pins(engines: Mapping[str, EngineBundle]) -> dict[str, str]:
    return {name: bundle.engine.plan_sha256 for name, bundle in engines.items()}


def trt_executor(
    bundle: EngineBundle,
    measure: Callable[[Callable[[], Bindings]], Bindings] | None = None,
) -> Execute:
    runner = TensorRTRunner(bundle, torch.device("cuda"))

    def run(inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        values = runner(inputs) if measure is None else measure(lambda: runner(inputs))
        # The official host consumes these tensors on CPU.
        return {name: value.cpu() for name, value in values.items()}

    return run


def build(
    directory: Path, model: str, workspace_mib: int, receipt: Path | None = None
) -> None:
    environment: dict[str, object] = {}
    memory: dict[str, object] = {}
    stages: dict[str, dict[str, Any]] = {}
    started = perf_counter()
    report: dict[str, Any] = {
        "schema": "meiji_temporal_trt16_build_v1",
        "model": model,
        "workspace_mib": workspace_mib,
        "execution_head": _head(),
        "environment": environment,
        "memory": memory,
        "graphs": stages,
        "status": "failed",
    }
    try:
        if workspace_mib <= 0:
            raise ValueError("Workspace limit must be positive")
        export = _artifacts(directory, model, {"plugin-fp16", "grid-fp16"})
        report["export_receipt_sha256"] = dual_sha256(directory / EXPORT_RECEIPT)
        report["variant"] = export["variant"]
        if "fp32_trial" in export["graphs"]["frame"]:
            report["fp32_trial"] = export["graphs"]["frame"]["fp32_trial"]
        with (
            _cuda_measurements("cuda:0", environment) as cuda,
            sampled_device_peak(cuda, memory),
        ):
            _init_trt_plugins(export["variant"])
            for name in export["graphs"]:
                report["active_graph"] = name
                stage = directory / name
                manifest = ExportManifest.model_validate_json(
                    (stage / EXPORT_MANIFEST).read_bytes()
                )
                profiles = {
                    key: InputProfile(
                        minimum=spec.shape, optimum=spec.shape, maximum=spec.shape
                    )
                    for key, spec in manifest.inputs.items()
                }
                graph_start = perf_counter()
                engine = build_bundle(
                    stage,
                    profiles,
                    device=cuda.device,
                    workspace_bytes=workspace_mib * 1024**2,
                    detailed_profiling=True,
                )
                cuda.synchronize()
                duration = perf_counter() - graph_start
                stages[name] = {
                    "wall_seconds": duration,
                    "plan_sha256": engine.plan_sha256,
                    "plan_bytes": (stage / PLAN_FILE).stat().st_size,
                    "engine_environment": engine.environment.model_dump(mode="json"),
                }
                print(f"{name} {duration:.2f} s {engine.plan_sha256}", flush=True)
        report.pop("active_graph", None)
        report["status"] = "built"
    except Exception as error:
        report["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        if receipt is not None:
            report["wall_seconds"] = perf_counter() - started
            write_json_atomic(receipt, report)


def _frames(path: Path, start: int, count: int) -> tuple[float, list[np.ndarray]]:
    if start < 0 or count < 1:
        raise ValueError("Expected a nonnegative start and positive frame count")
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened():
            raise ValueError(f"Could not open {path}")
        fps = float(video.get(cv2.CAP_PROP_FPS))
        for index in range(start):
            if not video.grab():
                raise ValueError(f"Missing source frame {index}")
        frames = []
        for index in range(start, start + count):
            ok, frame = video.read()
            if not ok:
                raise ValueError(f"Missing source frame {index}")
            frames.append(frame)
        return fps, frames
    finally:
        video.release()


def _capture(
    detector: Detector, frames: list[np.ndarray], start: int, series: SeriesKey
) -> dict[str, np.ndarray]:
    detector.reset(series)
    result: dict[str, np.ndarray] = {}
    for source_frame, frame in enumerate(frames, start):
        try:
            (observed,) = detector.step(frame, source_frame)
        except ValueError as error:
            raise ValueError(f"Source frame {source_frame}: {error}") from error
        if (
            observed.source_frame != source_frame
            or observed.last_consumed_frame != source_frame
        ):
            raise ValueError(f"Unexpected output chronology at frame {source_frame}")
        for role, rows in (("raw", observed.raw), ("track", observed.tracks)):
            for name, array in vars(rows).items():
                result[f"{source_frame}/{role}/{name}"] = array.copy()
        fields: tuple[str, ...] = STATE_TENSORS
        if detector.model_id == "taq-motr-mix":
            fields = (*fields, "states")
        track = detector._tracks[0]  # type: ignore[index]
        for name in fields:
            array = getattr(track, name).detach().cpu().numpy().copy()
            if array.shape[0] != len(track) or not np.isfinite(array).all():
                raise ValueError(
                    f"Invalid native terminal state {name} at {source_frame}"
                )
            result[f"{source_frame}/state/{name}"] = array
    if detector.flush():
        raise ValueError("An online adapter emitted delayed rows")
    return result


def capture_source_pins() -> dict[str, str]:
    return {
        name: dual_sha256(Path(__file__).with_name(name))
        for name in (
            "sequence_contract.py",
            "msda.py",
            "taq_motr.py",
            "memotr.py",
            "temporal_onnx.py",
            "temporal_conditions.py",
            "export_temporal_onnx.py",
            Path(__file__).name,
        )
    }


def _head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def _trace(
    args: argparse.Namespace, fps: float, frames: list[np.ndarray]
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    detector = load_pinned(
        args.assets,
        args.model,
        fps,
        backend="pt16" if args.backend == "pt16" else "pt32",
        device="cuda" if args.backend in {"pt16", "pt32-cuda"} else "cpu",
    )
    graph_evidence = None
    plans = None
    if args.backend in {"ort32", "trt16"}:
        if args.graphs is None:
            raise ValueError("The selected backend requires --graphs")
        variants = (
            {"grid-fp32"} if args.backend == "ort32" else {"plugin-fp16", "grid-fp16"}
        )
        graph_evidence = _artifacts(args.graphs, args.model, variants)
        if args.backend == "trt16":
            _init_trt_plugins(graph_evidence["variant"])
            engines = read_engines(args.graphs, graph_evidence)
            plans = engine_plan_pins(engines)
            run = {name: trt_executor(bundle) for name, bundle in engines.items()}
        else:
            run = {
                name: _ort_executor(
                    args.graphs / name / ONNX_FILE, torch.get_num_threads()
                )
                for name in graph_evidence["graphs"]
            }
        bind_host(detector, run, graph_evidence["capacity"], args.backend)

    series = SeriesKey(args.clip, args.camera)
    timings = []
    started = perf_counter()
    observed = _capture(detector, frames, args.start, series)
    timings.append(perf_counter() - started)
    repeat_passed = None
    if args.repeat:
        started = perf_counter()
        replay = _capture(detector, frames, args.start, series)
        timings.append(perf_counter() - started)
        repeat_passed = observed.keys() == replay.keys() and all(
            np.array_equal(value, replay[name]) for name, value in observed.items()
        )
    model_settings = detector.describe()
    if graph_evidence is not None:
        model_settings["precision"] = {
            "host": model_settings["precision"],
            "learned_backend": args.backend,
            "image_graph": graph_evidence["variant"],
            "memory_and_sampling": "float32",
        }
    return observed, {
        "reset_replay_exact": repeat_passed,
        "wall_seconds": timings,
        "model_settings": model_settings,
        "export": graph_evidence,
        "engine_plan_sha256": plans,
    }


def _run_capture(args: argparse.Namespace) -> None:
    environment: dict[str, object] = {}
    memory: dict[str, object] = {}
    base_report = {
        "model": args.model,
        "backend": args.backend,
        "media_sha256": args.media_sha256,
        "clip": args.clip,
        "camera": args.camera,
        "frames": list(range(args.start, args.start + args.count)),
        "threads": {"torch": torch.get_num_threads(), "opencv": cv2.getNumThreads()},
        "execution_head": _head(),
        "source_sha256": capture_source_pins(),
        "gpu_environment": environment or None,
        "gpu_memory": memory or None,
    }
    args.out.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    try:
        if dual_sha256(args.media) != args.media_sha256:
            raise ValueError("Media SHA-256 mismatch")
        fps, frames = _frames(args.media, args.start, args.count)
        with ExitStack() as stack:
            cuda = None
            if args.backend in {"pt16", "pt32-cuda", "trt16"}:
                cuda = stack.enter_context(_cuda_measurements("cuda:0", environment))
                stack.enter_context(sampled_device_peak(cuda, memory))
            observed, trace_report = _trace(args, fps, frames)
            if cuda is not None:
                cuda.synchronize()
    except Exception as error:
        write_json_atomic(
            args.out.with_suffix(".failure.json"),
            {
                **base_report,
                "gpu_environment": environment or None,
                "gpu_memory": memory or None,
                "error": {"type": type(error).__name__, "message": str(error)},
            },
        )
        raise
    with args.out.open("xb") as file:
        np.savez(file, allow_pickle=False, **observed)
    report = {
        **base_report,
        **trace_report,
        "input_fps": fps,
        "gpu_environment": environment or None,
        "gpu_memory": memory or None,
        "gpu_peak_torch_bytes": {
            "allocated": memory["torch_peak_allocated_bytes"],
            "reserved": memory["torch_peak_reserved_bytes"],
        }
        if memory
        else None,
        "trace_sha256": dual_sha256(args.out),
        "nonfinite_values_observed": False,
        "ort_version": import_module("onnxruntime").__version__
        if args.backend == "ort32"
        else None,
    }
    write_json_atomic(args.out.with_suffix(".json"), report)
    if trace_report["reset_replay_exact"] is False:
        raise RuntimeError("Reset replay differs; see trace receipt")


def _load_trace(path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    receipt: dict[str, Any] = json.loads(path.with_suffix(".json").read_text())
    if dual_sha256(path) != receipt["trace_sha256"]:
        raise ValueError(f"Trace SHA-256 mismatch: {path}")
    with np.load(path, allow_pickle=False) as trace:
        return receipt, dict(trace.items())


def _delta_report(
    first: Mapping[str, np.ndarray],
    second: Mapping[str, np.ndarray],
    *,
    cpu: bool,
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    if first.keys() != second.keys():
        raise ValueError("Compared observation fields or frame indices differ")
    results: dict[str, Any] = {}
    deltas: dict[str, list[np.ndarray]] = {}
    raw_outliers = []
    for key, expected in first.items():
        observed = second[key]
        _, field = key.split("/", maxsplit=1)
        same_shape = (
            expected.shape == observed.shape and expected.dtype == observed.dtype
        )
        results[key] = {
            "reference_shape": list(expected.shape),
            "reference_dtype": str(expected.dtype),
            "candidate_shape": list(observed.shape),
            "candidate_dtype": str(observed.dtype),
        }
        if (
            not same_shape
            or not np.isfinite(observed).all()
            or not np.isfinite(expected).all()
        ):
            errors.append(f"{key}: shape, dtype or finiteness differs")
            continue
        if expected.dtype.kind != "f":
            exact = np.array_equal(expected, observed)
            results[key]["exact"] = exact
            if not exact and (cpu or field != "track/raw_index"):
                errors.append(f"{key}: discrete rows differ")
            continue
        delta = np.abs(observed.astype(np.float64) - expected.astype(np.float64))
        if delta.size:
            deltas.setdefault(field, []).append(delta.ravel())
            results[key].update(
                max_abs=float(delta.max()), p95_abs=float(np.percentile(delta, 95))
            )
        if (
            cpu
            and field.startswith("state/")
            and not np.allclose(
                expected, observed, rtol=CPU_STATE_RTOL, atol=CPU_STATE_ATOL
            )
        ):
            errors.append(f"{key}: CPU state differs")
        if cpu and field == "raw/boxes_xyxy":
            frame = key.split("/", maxsplit=1)[0]
            scores_key = f"{frame}/raw/scores"
            for row in np.flatnonzero(delta.max(axis=1) > RAW_OUTLIER_PX):
                raw_outliers.append(
                    {
                        "frame": int(frame),
                        "row": int(row),
                        "xyxy_abs_px_max": float(delta[row].max()),
                        "reference_score": float(first[scores_key][row]),
                        "candidate_score": float(second[scores_key][row]),
                    }
                )
    summary = {}
    for field, parts in deltas.items():
        values = np.concatenate(parts)
        summary[field] = {
            "max_abs": float(values.max()),
            "p95_abs": float(np.percentile(values, 95)),
        }
    return {
        "summary": summary,
        "per_frame": results,
        "raw_xyxy_outliers_above_px": RAW_OUTLIER_PX,
        "raw_xyxy_outliers": raw_outliers,
    }, errors


def _detector_rows(
    trace: Mapping[str, np.ndarray], indices: list[int], role: str
) -> dict[str, DetectionOutput]:
    result = {}
    for index in indices:
        score = trace[f"{index}/{role}/scores"]
        boxes = trace[f"{index}/{role}/boxes_xyxy"]
        if role == "raw":
            eligible = score >= SCORE_THRESHOLD
            score, boxes = score[eligible], boxes[eligible]
        result[str(index)] = DetectionOutput(boxes, score)
    return result


def compare(reference: Path, candidate: Path, receipt_path: Path) -> None:
    ref, first = _load_trace(reference)
    cand, second = _load_trace(candidate)
    for name in (
        "model",
        "media_sha256",
        "clip",
        "camera",
        "frames",
        "input_fps",
        "source_sha256",
    ):
        if ref[name] != cand[name]:
            raise ValueError(f"Trace receipts differ in {name}")
    pair = (ref["backend"], cand["backend"])
    cpu = pair == ("pt32", "ort32")
    trt = pair == ("pt16", "trt16")
    precision = pair == ("pt32-cuda", "pt16")
    if not (cpu or trt or precision):
        raise ValueError(f"Unsupported parity pair: {pair}")
    stats, errors = _delta_report(first, second, cpu=cpu)
    if trt and not cand.get("engine_plan_sha256"):
        errors.append("TensorRT candidate has no engine plan pins")
    common = {
        role: asdict(
            compare_detections(
                _detector_rows(first, ref["frames"], role),
                _detector_rows(second, ref["frames"], role),
            )
        )
        for role in ("raw", "track")
    }
    for role, evidence in common.items():
        if not evidence["passed"]:
            errors.append(f"{role}: {evidence['reason']}")
    if not precision and cand["reset_replay_exact"] is not True:
        errors.append("Candidate reset replay was not exact")
    ids_differ_at = [
        frame
        for frame in ref["frames"]
        if not np.array_equal(
            first[f"{frame}/track/track_ids"], second[f"{frame}/track/track_ids"]
        )
    ]
    report = {
        "passed": not errors,
        "comparison_kind": "gpu_precision_diagnostic"
        if precision
        else "backend_parity",
        "errors": errors,
        "reference": ref,
        "candidate": cand,
        "ordered_difference": stats,
        "shared_detection_parity": common,
        "native_track_id_rows_differ_at_frames": ids_differ_at,
        "raw_common_score_threshold": SCORE_THRESHOLD,
        "cpu_limits": {
            "state_atol": CPU_STATE_ATOL,
            "state_rtol": CPU_STATE_RTOL,
        }
        if cpu
        else None,
    }
    write_json_atomic(receipt_path, report)
    if errors and not precision:
        raise RuntimeError(
            f"Parity failed, see {receipt_path}: {'; '.join(errors[:5])}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture")
    capture.add_argument("--assets", type=Path, required=True)
    capture.add_argument("--model", choices=MODELS, required=True)
    capture.add_argument(
        "--backend",
        choices=["pt32", "ort32", "pt32-cuda", "pt16", "trt16"],
        required=True,
    )
    capture.add_argument("--graphs", type=Path)
    capture.add_argument("--media", type=Path, required=True)
    capture.add_argument("--media-sha256", default=MEDIA_SHA256)
    capture.add_argument("--clip", default="video_000/clip_003")
    capture.add_argument("--camera", default="cam0")
    capture.add_argument("--start", type=int, default=0)
    capture.add_argument("--count", type=int, default=6)
    capture.add_argument("--out", type=Path, required=True)
    capture.add_argument("--repeat", action="store_true")
    cmd_build = commands.add_parser("build")
    cmd_build.add_argument("--model", choices=MODELS, required=True)
    cmd_build.add_argument("--graphs", type=Path, required=True)
    cmd_build.add_argument("--workspace-mib", type=int, required=True)
    cmd_build.add_argument("--receipt", type=Path)
    cmd_compare = commands.add_parser("compare")
    cmd_compare.add_argument("--reference", type=Path, required=True)
    cmd_compare.add_argument("--candidate", type=Path, required=True)
    cmd_compare.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    cv2.setNumThreads(1)
    if args.command == "capture":
        _run_capture(args)
    elif args.command == "build":
        build(args.graphs, args.model, args.workspace_mib, args.receipt)
    else:
        compare(args.reference, args.candidate, args.receipt)


if __name__ == "__main__":
    main()
