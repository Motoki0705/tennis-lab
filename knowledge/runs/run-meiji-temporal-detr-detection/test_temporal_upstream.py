"""Opt-in CPU check against the pinned inference drivers on three Meiji frames."""

from __future__ import annotations

import copy
import os
import subprocess
from importlib import import_module
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any

import cv2
import memotr
import numpy as np
import pytest
import taq_motr
import torch
from msda import upstream_imports
from numpy.typing import NDArray
from sequence_contract import SeriesKey, StepOutput
from torch import Tensor

from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic

MEDIA_SHA256 = "a91275dfed5bcc79a9bc32fce558c7b349210dce2f45d0bd97a6af95ba666d82"
SERIES = SeriesKey("video_000/clip_003", "cam0")
FRAME_NUMBERS = (0, 1, 2)


class _CpuFrame(dict[str, Any]):
    """In-memory substitute for TAQ's CUDA-only prefetch boundary."""

    def __init__(
        self, image: Tensor, width: int, height: int, frame_number: int
    ) -> None:
        self.info = [[{"org_shape": (width, height)}]]
        super().__init__(infos=self.info)
        self.image = image
        self.number = frame_number + 1

    def get_video_name(self) -> str:
        return "clip_003_cam0"

    def get_frame_idx(self) -> int:
        return self.number

    def next_frame(self) -> SimpleNamespace:
        return SimpleNamespace(imgs=[self.image], infos=self.info)

    def preload(self) -> None:
        pass


def _no_op(*args: Any, **kwargs: Any) -> None:
    pass


def _taq_reference(
    detector: taq_motr.TaqMotrDetector,
    upstream: Path,
    frames: list[NDArray[np.uint8]],
    scratch: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    with upstream_imports(upstream, ("module", "data", "utils", "script", "configs")):
        official = import_module("script.inference")
        transform = import_module("data.transforms_V2").RandomResize(scales=[768])
        vision = import_module("torchvision.transforms.v2.functional")
    transform.set_size_idx(0)
    loader = []
    for frame_number, frame in zip(FRAME_NUMBERS, frames, strict=True):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = vision.to_dtype(vision.to_image(rgb), torch.float32, scale=True)
        params = transform._get_params([image])
        resized = vision.resize(image, params["size"], antialias=True)
        loader.append(_CpuFrame(resized, rgb.shape[1], rgb.shape[0], frame_number))
    mot_rows: list[np.ndarray] = []

    def capture(path: str, per_frame: list[np.ndarray], **kwargs: Any) -> None:
        mot_rows.extend(per_frame)

    with monkeypatch.context() as patch:
        patch.setattr(official, "build_dataloader", lambda **kwargs: loader)
        patch.setattr(official, "DataPrefetcher", iter)
        patch.setattr(
            official, "ProgressLogger", lambda **kwargs: SimpleNamespace(update=_no_op)
        )
        patch.setattr(official, "write_results", capture)
        patch.setattr(torch.cuda, "empty_cache", _no_op)
        config = copy.deepcopy(detector.config)
        config["OUTPUTS_DIR"] = str(scratch)
        dataset = SimpleNamespace(
            eval=_no_op,
            get_selected_videos=lambda **kwargs: ["clip_003_cam0"],
            vid_idx={"clip_003_cam0": 0},
            name="SportsMOT",
        )
        official._inference_core(
            config, dataset, detector.model, SimpleNamespace(show=_no_op), mode="val"
        )

    reference: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for result in mot_rows:
        boxes = result[:, 2:6].copy()
        boxes[:, 2:] += boxes[:, :2]
        reference.append((boxes, result[:, 6], result[:, 1].astype(np.int64)))
    return reference


def _mem_reference(
    detector: memotr.MeMotrDetector,
    upstream: Path,
    frames: list[NDArray[np.uint8]],
    scratch: Path,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    with upstream_imports(
        upstream, ("models", "structures", "data", "utils", "submit_engine", "log")
    ):
        official = import_module("submit_engine")
    image_dir = scratch / "clip_003_cam0" / "img1"
    image_dir.mkdir(parents=True)
    for frame_number, frame in zip(FRAME_NUMBERS, frames, strict=True):
        assert cv2.imwrite(str(image_dir / f"{frame_number:06}.png"), frame)
    config = detector.config
    submitter = official.Submitter(
        dataset_name="SportsMOT",
        split_dir=str(scratch),
        seq_name="clip_003_cam0",
        outputs_dir=str(scratch / "native"),
        model=detector.model,
        det_score_thresh=config["DET_SCORE_THRESH"],
        track_score_thresh=config["TRACK_SCORE_THRESH"],
        result_score_thresh=config["RESULT_SCORE_THRESH"],
        miss_tolerance=config["MISS_TOLERANCE"],
        use_motion=config["USE_MOTION"],
        use_dab=config["USE_DAB"],
    )
    submitter.dataloader = torch.utils.data.DataLoader(
        submitter.dataset, batch_size=1, num_workers=0, shuffle=False
    )
    reference: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def capture(tracks_result: Any, frame_idx: int) -> None:
        assert frame_idx == len(reference)
        reference.append(
            (
                tracks_result.boxes.numpy().copy(),
                tracks_result.scores.reshape(-1).numpy().copy(),
                tracks_result.ids.numpy().copy(),
            )
        )

    # Preserve the real score before the MOT text writer substitutes 1.
    submitter.write_results = capture
    submitter.run()
    return reference


def _replay(detector: Any, frames: list[NDArray[np.uint8]]) -> list[StepOutput]:
    detector.reset(SERIES)
    outputs = []
    for frame_number, frame in zip(FRAME_NUMBERS, frames, strict=True):
        (result,) = detector.step(frame, frame_number)
        assert result.source_frame == result.last_consumed_frame == frame_number
        outputs.append(result)
    assert detector.flush() == []
    return outputs


@pytest.mark.parametrize("model_name", ["taq-motr-mix", "memotr"])  # type: ignore[untyped-decorator]
def test_real_cpu_adapter_matches_native_inference_and_replays_after_reset(
    model_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same decoded Meiji pixels must produce the native filtered rows and IDs."""
    if os.environ.get("TEMPORAL_DETR_CPU_MODEL") != model_name:
        pytest.skip(
            "Opt in per model to the CPU-only check with pinned private input paths"
        )
    started = perf_counter()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    cv2.setNumThreads(1)
    assets = Path(os.environ["TEMPORAL_DETR_ASSETS"])
    media = Path(os.environ["TEMPORAL_DETR_CPU_MEDIA"])
    receipt = Path(os.environ["TEMPORAL_DETR_CPU_RECEIPT"])
    assert dual_sha256(media) == MEDIA_SHA256
    stream = cv2.VideoCapture(str(media))
    try:
        assert stream.isOpened()
        fps = float(stream.get(cv2.CAP_PROP_FPS))
        frames = []
        for _ in FRAME_NUMBERS:
            read, frame = stream.read()
            assert read
            frames.append(frame)
    finally:
        stream.release()

    if model_name == "taq-motr-mix":
        upstream = assets / "TAQ-MOTR"
        taq = taq_motr.load_detector(
            upstream=upstream,
            weights=assets / "checkpoints/TAQ_MOTR_SportMOT.pth",
            input_fps=fps,
            backend="pt32",
            device="cpu",
        )
        expected = _taq_reference(taq, upstream, frames, tmp_path, monkeypatch)
        output = _replay(taq, frames)
        replay = _replay(taq, frames)
        settings = taq.describe()
    else:
        upstream = assets / "MeMOTR"
        mem = memotr.load_detector(
            upstream=upstream,
            weights=assets / "checkpoints/memotr_sportsmot.pth",
            input_fps=fps,
            backend="pt32",
            device="cpu",
        )
        expected = _mem_reference(mem, upstream, frames, tmp_path)
        output = _replay(mem, frames)
        replay = _replay(mem, frames)
        settings = mem.describe()

    reports = []
    for observed, repeated, (boxes, scores, ids) in zip(
        output, replay, expected, strict=True
    ):
        np.testing.assert_array_equal(observed.tracks.track_ids, ids)
        np.testing.assert_array_equal(observed.tracks.boxes_xyxy, boxes)
        np.testing.assert_array_equal(observed.tracks.scores, scores)
        for observed_rows, repeated_rows in (
            (observed.raw, repeated.raw),
            (observed.tracks, repeated.tracks),
        ):
            for name, values in vars(observed_rows).items():
                np.testing.assert_array_equal(values, getattr(repeated_rows, name))
        raw_indices = observed.tracks.raw_index
        np.testing.assert_array_equal(
            observed.tracks.origin, np.zeros(len(ids), np.uint8)
        )
        assert np.all(raw_indices >= 0)
        np.testing.assert_allclose(
            observed.tracks.boxes_xyxy,
            observed.raw.boxes_xyxy[raw_indices],
            rtol=0,
            atol=0.00025,
        )
        np.testing.assert_array_equal(
            observed.tracks.scores, observed.raw.scores[raw_indices]
        )
        reports.append(
            {
                "source_frame": observed.source_frame,
                "raw_count": len(observed.raw.scores),
                "track_ids": ids.tolist(),
                "max_abs_xyxy_delta_px": float(
                    np.max(np.abs(observed.tracks.boxes_xyxy - boxes), initial=0.0)
                ),
                "max_abs_score_delta": float(
                    np.max(np.abs(observed.tracks.scores - scores), initial=0.0)
                ),
                "reset_replay_exact": True,
            }
        )
    assert any(report["track_ids"] for report in reports)

    run_dir = Path(__file__).resolve().parent
    names = (
        "sequence_contract.py",
        "msda.py",
        "taq_motr.py",
        "memotr.py",
        Path(__file__).name,
    )
    write_json_atomic(
        receipt,
        {
            "schema": "meiji_temporal_detector_cpu_reference_v1",
            "settings": settings,
            "execution_head": subprocess.check_output(
                ["git", "-C", str(run_dir), "rev-parse", "HEAD"], text=True
            ).strip(),
            "adapter_files_sha256": {
                name: dual_sha256(run_dir / name) for name in names
            },
            "series": SERIES._asdict(),
            "media_sha256": MEDIA_SHA256,
            "threads": {
                "torch": torch.get_num_threads(),
                "opencv": cv2.getNumThreads(),
            },
            "frames": reports,
            "wall_seconds": perf_counter() - started,
        },
    )
