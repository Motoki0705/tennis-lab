"""CPU contracts for the streaming adapters with replaceable native models."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import memotr
import numpy as np
import pytest
import taq_motr
import torch
from msda import TorchRuntime, sample_float32, upstream_imports
from sequence_contract import (
    OnlineDetector,
    RawRows,
    SeriesKey,
    StepOutput,
    TrackRows,
    validate_step_output,
)
from torch import Tensor


@dataclass
class FakeRows:
    ids: Tensor
    boxes: Tensor
    scores: Tensor
    matched_idx: Tensor
    area: Tensor | None = None

    def __len__(self) -> int:
        return len(self.ids)

    def to(self, device: torch.device) -> FakeRows:
        return self

    def select(self, mask: Tensor) -> FakeRows:
        area = None if self.area is None else self.area[mask]
        return FakeRows(
            self.ids[mask],
            self.boxes[mask],
            self.scores[mask],
            self.matched_idx[mask],
            area,
        )

    def result(self, **kwargs: Any) -> np.ndarray:
        selected = self.select(self.scores[:, 0] >= kwargs["min_score"])
        x, y, w, h = selected.boxes.unbind(-1)
        columns = (
            torch.zeros_like(x),
            selected.ids,
            (x - w / 2) * 200,
            (y - h / 2) * 100,
            w * 200,
            h * 100,
            selected.scores[:, 0],
            torch.zeros_like(x),
            torch.ones_like(x),
        )
        packed: np.ndarray = torch.stack(columns, dim=1).numpy()
        return packed


def _empty(**kwargs: Any) -> FakeRows:
    return FakeRows(
        torch.empty(0, dtype=torch.long),
        torch.empty(0, 4),
        torch.empty(0, 1),
        torch.empty(0, dtype=torch.long),
    )


def _from_slots(output: dict[str, Tensor], slots: Tensor, ids: Tensor) -> FakeRows:
    return FakeRows(
        ids,
        output["pred_bboxes"][0, slots],
        output["pred_logits"][0, slots].sigmoid(),
        slots,
    )


def _predictions(marker: int, tracks: list[FakeRows]) -> tuple[dict[str, Tensor], int]:
    if marker == 255:
        return {
            "pred_bboxes": torch.empty(1, 0, 4),
            "pred_logits": torch.empty(1, 0, 1),
            "query_mask": torch.empty(1, 0, dtype=torch.bool),
        }, 0
    boxes = [[0.6, 0.6, 0.1, 0.1], [0.1, 0.4, 0.4, 0.2], [0.5, 0.7, 0.2, 0.1]]
    logits = [-10.0, -2.0, 3.0 if not len(tracks[0]) or marker == 2 else -3.0]
    if len(tracks[0]):
        boxes.append([0.6, 0.25, 0.2, 0.3])
        logits.append(2.0 if marker != 2 else -5.0)
    return {
        "pred_bboxes": torch.tensor([boxes]),
        "pred_logits": torch.tensor([[logits]]).transpose(1, 2),
        "query_mask": torch.tensor([[True, *([False] * (len(boxes) - 1))]]),
    }, 3


class FakeTaqLifecycle:
    def init_a_clip(self, **kwargs: Any) -> None:
        self.next_id = 1

    def __call__(self, previous: list[FakeRows], out: dict[str, Any]) -> list[FakeRows]:
        if not out["meta"]["query_nums"][1]:
            return [_empty()]
        tracks = previous[0]
        if len(tracks):
            if out["recover"]:
                return [_from_slots(out["main_outputs"], torch.tensor([2]), tracks.ids)]
            rows = _from_slots(out["main_outputs"], torch.tensor([3]), tracks.ids)
            rows.matched_idx = tracks.matched_idx
            return [rows]
        rows = _from_slots(
            out["main_outputs"], torch.tensor([2]), torch.tensor([self.next_id])
        )
        self.next_id += 1
        return [rows]


class FakeTaq:
    hidden_dim = 32
    num_classes = 1
    checkpoint_level = 0

    def __init__(self) -> None:
        self.life_cycle = FakeTaqLifecycle()

    def backbone(self, frames: Any) -> int:
        return int(frames.image[0, 0, 0])

    def encoder(self, marker: int, mask: Any) -> tuple[int, Any]:
        return marker, mask

    def query_updater(self, tracks: list[FakeRows]) -> list[FakeRows]:
        return [replace(tracks[0])]

    def decoder(
        self, marker: int, masks: Any, info: Any, tracks: list[FakeRows], level: int
    ) -> dict[str, Any]:
        output, det_count = _predictions(marker, tracks)
        return {
            "main_outputs": output,
            "meta": {"query_nums": (0, det_count, len(tracks[0]))},
            "pred_queries": torch.empty(0),
            "pred_ref_point": torch.empty(0),
            "recover": marker == 2,
        }


class FakeMemRuntime:
    def __init__(self, det_score_thresh: float, **kwargs: Any) -> None:
        self.det_score_thresh = det_score_thresh
        self.next_id = 0

    def update(
        self, model_outputs: dict[str, Tensor], tracks: list[FakeRows]
    ) -> tuple[list[FakeRows], list[FakeRows]]:
        model_outputs["scores"] = model_outputs["pred_logits"].sigmoid()
        count = len(model_outputs["det_query_embed"])
        born_slots = torch.where(
            model_outputs["scores"][0, :count, 0] >= self.det_score_thresh
        )[0]
        born_ids = torch.arange(
            self.next_id, self.next_id + len(born_slots), dtype=torch.long
        )
        self.next_id += len(born_slots)
        old_slots = torch.arange(count, count + len(tracks[0]))
        return [_from_slots(model_outputs, old_slots, tracks[0].ids)], [
            _from_slots(model_outputs, born_slots, born_ids)
        ]


class FakeMem:
    hidden_dim = 32
    num_classes = 1
    use_dab = True

    def __call__(self, frame: Any, tracks: list[FakeRows]) -> dict[str, Any]:
        output, det_count = _predictions(int(frame.image[0, 0, 0]), tracks)
        return {
            **output,
            "last_ref_pts": torch.empty(0),
            "outputs": torch.empty(0),
            "det_query_embed": torch.empty(det_count, 1),
            "aux_outputs": [{"queries": torch.empty(0)}],
        }

    def postprocess_single_frame(
        self, previous: list[FakeRows], born: list[FakeRows], unmatched: Any
    ) -> list[FakeRows]:
        old, new = previous[0], born[0]
        return [
            FakeRows(
                torch.cat((old.ids, new.ids)),
                torch.cat((old.boxes, new.boxes)),
                torch.cat((old.scores, new.scores)),
                torch.cat((old.matched_idx, new.matched_idx)),
            )
        ]


def _tensor(frame: np.ndarray) -> Tensor:
    return torch.from_numpy(frame).permute(2, 0, 1)


def _nest(images: list[Tensor]) -> SimpleNamespace:
    value = SimpleNamespace(image=images[0], masks=None)
    value.to = lambda device: value
    return value


def _score_filter(rows: FakeRows, thresh: float) -> FakeRows:
    return rows.select(rows.scores[:, 0] > thresh)


def _area_filter(rows: FakeRows) -> FakeRows:
    assert rows.area is not None
    return rows.select(rows.area > 100)


def _detector(model: str) -> tuple[OnlineDetector, int]:
    runtime = TorchRuntime(torch.device("cpu"), "pt32")
    config: dict[str, Any]
    if model == "taq":
        config = {
            "Inference": {
                "result_score_thresh": 0.5,
                "result_min_area": 100,
                "result_only_active": True,
            }
        }
        model_state: Any = FakeTaq()
        return taq_motr.TaqMotrDetector(
            model_state, config, runtime, 60, _tensor, _nest, lambda *args: [_empty()]
        ), 1
    config = {
        "DET_SCORE_THRESH": 0.5,
        "TRACK_SCORE_THRESH": 0.5,
        "MISS_TOLERANCE": 30,
        "USE_MOTION": False,
        "RESULT_SCORE_THRESH": 0.5,
    }
    model_state = FakeMem()
    return memotr.MeMotrDetector(
        model_state,
        config,
        runtime,
        30,
        _tensor,
        _nest,
        _empty,
        FakeMemRuntime,
        _score_filter,
        _area_filter,
    ), 0


@pytest.mark.parametrize("model", ["taq", "mem"])  # type: ignore[untyped-decorator]
def test_step_preserves_unfiltered_slots_and_resets_across_series(model: str) -> None:
    """A masked slot, a low score and a carried ID must retain distinct roles."""
    detector, first_id = _detector(model)
    frame: np.ndarray = np.zeros((100, 200, 3), dtype=np.uint8)
    detector.reset(SeriesKey("video_000/clip_003", "cam0"))
    (first,) = detector.step(frame, 11)
    np.testing.assert_allclose(
        first.raw.boxes_xyxy, [[-20, 30, 60, 50], [80, 65, 120, 75]], rtol=0, atol=1e-5
    )
    np.testing.assert_array_equal(first.raw.query_kind, [0, 0])
    assert first.raw.scores[0] < 0.5 < first.raw.scores[1]
    np.testing.assert_array_equal(first.tracks.track_ids, [first_id])
    np.testing.assert_array_equal(first.tracks.raw_index, [1])
    np.testing.assert_array_equal(first.tracks.origin, [0])

    (next_result,) = detector.step(frame, 13)
    assert next_result.last_consumed_frame == next_result.source_frame == 13
    np.testing.assert_array_equal(next_result.raw.query_kind, [0, 0, 1])
    np.testing.assert_array_equal(next_result.tracks.track_ids, [first_id])
    np.testing.assert_array_equal(next_result.tracks.raw_index, [2])
    np.testing.assert_allclose(
        next_result.tracks.boxes_xyxy, [[100, 10, 140, 40]], rtol=0, atol=2e-5
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        detector.step(frame, 13)

    detector.reset(SeriesKey("video_000/clip_003", "cam1"))
    (after_reset,) = detector.step(frame, 0)
    np.testing.assert_array_equal(after_reset.raw.boxes_xyxy, first.raw.boxes_xyxy)
    np.testing.assert_array_equal(after_reset.tracks.track_ids, [first_id])
    np.testing.assert_array_equal(after_reset.tracks.raw_index, [1])
    assert detector.flush() == []


def test_taq_recovered_id_points_to_the_current_detection_slot() -> None:
    """A recovered ID must reference the new observation and preserve its ID."""
    detector, first_id = _detector("taq")
    detector.reset(SeriesKey("video_000/clip_003", "cam0"))
    detector.step(np.zeros((100, 200, 3), dtype=np.uint8), 0)
    frame: np.ndarray = np.full((100, 200, 3), 2, dtype=np.uint8)
    (result,) = detector.step(frame, 1)
    np.testing.assert_array_equal(result.raw.query_kind, [0, 0, 1])
    np.testing.assert_array_equal(result.tracks.raw_index, [1])
    np.testing.assert_array_equal(result.tracks.track_ids, [first_id])


@pytest.mark.parametrize("model", ["taq", "mem"])  # type: ignore[untyped-decorator]
def test_empty_frame_emits_typed_rows_for_both_streams(model: str) -> None:
    """Zero queries and tracks are a real emission, with explicit empty rows."""
    detector, _ = _detector(model)
    detector.reset(SeriesKey("video_000/clip_057", "cam2"))
    (result,) = detector.step(np.full((100, 200, 3), 255, dtype=np.uint8), 7)
    assert result.source_frame == result.last_consumed_frame == 7
    assert result.raw.boxes_xyxy.shape == result.tracks.boxes_xyxy.shape == (0, 4)
    assert result.raw.scores.shape == result.tracks.scores.shape == (0,)
    assert result.tracks.track_ids.dtype == result.tracks.raw_index.dtype == np.int64
    assert result.raw.query_kind.dtype == result.tracks.origin.dtype == np.uint8


def test_validator_rejects_malformed_rows_without_repair() -> None:
    """Shape, NaN, off-range coordinates and stale raw indices must fail closed."""
    boxes = np.array([[10, 20, 30, 40]], dtype=np.float32)
    raw = RawRows(boxes, np.array([0.7], np.float32), np.array([1], np.uint8))
    tracks = TrackRows(
        boxes,
        raw.scores,
        np.array([0], np.int64),
        np.array([0], np.uint8),
        np.array([0], np.int64),
    )
    valid = StepOutput(4, 4, raw, tracks)
    validate_step_output(valid, (100, 200))
    cases = (
        (replace(valid, raw=replace(raw, boxes_xyxy=boxes[:, :3])), "shape"),
        (
            replace(valid, raw=replace(raw, scores=np.array([np.nan], np.float32))),
            "finite",
        ),
        (replace(valid, raw=replace(raw, boxes_xyxy=boxes + np.float32(500))), "range"),
        (
            replace(valid, raw=replace(raw, scores=raw.scores.astype(np.float64))),
            "float32",
        ),
        (
            replace(valid, tracks=replace(tracks, raw_index=np.array([1], np.int64))),
            "raw_index",
        ),
        (
            replace(valid, tracks=replace(tracks, origin=np.array([1], np.uint8))),
            "origin",
        ),
        (replace(valid, last_consumed_frame=3), "not been consumed"),
    )
    for case, message in cases:
        with pytest.raises(ValueError, match=message):
            validate_step_output(case, (100, 200))


def test_msda_boundary_disables_autocast_and_preserves_integer_shapes() -> None:
    """The sampling kernel sees contiguous FP32 data and unchanged INT64 indices."""
    half = torch.ones(2, 2, dtype=torch.float16).t()
    shapes = torch.tensor([[1, 2]], dtype=torch.int64)
    starts = torch.tensor([0], dtype=torch.int64)

    def kernel(
        value: Tensor,
        actual_shapes: Tensor,
        actual_starts: Tensor,
        locs: Tensor,
        weights: Tensor,
        step: int,
    ) -> Tensor:
        assert not torch.is_autocast_enabled("cpu")
        assert all(
            t.dtype == torch.float32 and t.is_contiguous()
            for t in (value, locs, weights)
        )
        assert actual_shapes is shapes and actual_starts is starts and step == 64
        return value + locs * weights

    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = sample_float32(kernel, half, shapes, starts, half, half, 64)
    torch.testing.assert_close(actual, torch.full((2, 2), 2.0))


def test_pt16_requires_cuda() -> None:
    """Demanding PT16 on CPU must fail instead of changing precision."""
    with pytest.raises(ValueError, match="pt16 requires CUDA"):
        TorchRuntime(torch.device("cpu"), "pt16")


def test_upstream_imports_allow_local_namespace_and_reject_foreign_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repeated construction can reuse namespace packages from the pinned checkout only."""
    package = ModuleType("fixture_detector")
    package.__path__ = [str(tmp_path / "ops")]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    with upstream_imports(tmp_path, (package.__name__,)):
        assert sys.path[0] == str(tmp_path)
    package.__path__.append(str(tmp_path.parent))
    with (
        pytest.raises(RuntimeError, match="loaded from outside"),
        upstream_imports(tmp_path, (package.__name__,)),
    ):
        pytest.fail("a foreign namespace portion was accepted")


def test_cuda_msda_sampling_under_pt16() -> None:
    """On an authorized CUDA runner, exercise the pinned binary under AMP."""
    if os.environ.get("TEMPORAL_DETR_TEST_CUDA") != "1":
        pytest.skip(
            "CUDA smoke needs an authorized queue run and TEMPORAL_DETR_TEST_CUDA=1"
        )
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    runtime = TorchRuntime(torch.device("cuda"), "pt16")
    extension = runtime.extension()
    assert extension is not None
    with runtime.autocast():
        result = sample_float32(
            extension.ms_deform_attn_forward,
            torch.ones((1, 1, 1, 32), device="cuda", dtype=torch.float16),
            torch.tensor([[1, 1]], device="cuda"),
            torch.tensor([0], device="cuda"),
            torch.full((1, 1, 1, 1, 1, 2), 0.5, device="cuda", dtype=torch.float16),
            torch.ones((1, 1, 1, 1, 1), device="cuda", dtype=torch.float16),
            1,
        )
    torch.testing.assert_close(
        result, torch.ones((1, 1, 32), device="cuda", dtype=torch.float32)
    )
