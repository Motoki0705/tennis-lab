"""Fixed-size learned graphs and the official host boundary for temporal DETR."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from importlib import import_module
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch
from memotr import MeMotrDetector
from msda import upstream_imports
from taq_motr import TaqMotrDetector
from torch import Tensor, nn

Detector = TaqMotrDetector | MeMotrDetector
Bindings = dict[str, Tensor]
Execute = Callable[[Mapping[str, Tensor]], Bindings]

CAPACITY = 32
HW = {"taq-motr-mix": (768, 1344), "memotr": (800, 1422)}
PLUGIN = "MultiscaleDeformableAttnPlugin_TRT"
PLUGIN_VERSION = "2"
MEMORY = ("query_embed", "ref_pts", "long_memory", "last_output")
MEMORY_INPUTS = (*MEMORY, "output_embed", "boxes", "valid", "refresh")
MEMORY_OUTPUTS = tuple(f"next_{name}" for name in MEMORY)
TAQ_INPUTS = (*MEMORY_INPUTS, "states", "disappear_time")
TAQ_DECODED = ("logits", "boxes_cxcywh", "query_mask", "queries", "references")
ME_FRAME = ("query_embed", "ref_pts", "valid")
ME_DECODED = (*TAQ_DECODED, "det_query_embed", "output_embed")


def padded_tracks(
    track: Any, fields: tuple[str, ...], capacity: int
) -> tuple[Bindings, int]:
    """Preserve the compact native order; reject overflow before a graph call."""
    count = len(track)
    if capacity < 1 or count > capacity:
        raise ValueError(f"Track count {count} exceeds fixed graph capacity {capacity}")
    packed: Bindings = {}
    for name in fields:
        value: Tensor = getattr(track, name)
        packed[name] = torch.cat(
            (value, value.new_zeros((capacity - count, *value.shape[1:]))), dim=0
        )
    packed["valid"] = torch.arange(capacity, device=track.query_embed.device) < count
    return packed, count


class TrackMemory(nn.Module):
    """Apply the upstream updater's learned layers with a padding-key mask."""

    def __init__(
        self,
        updater: nn.Module,
        inverse_sigmoid: Callable[[Tensor], Tensor],
        position: Callable[..., Tensor],
        capacity: int,
    ) -> None:
        super().__init__()
        self.updater = updater
        self.inverse_sigmoid = inverse_sigmoid
        self.position = position
        self.register_buffer(
            "first_slot", torch.arange(capacity) == 0, persistent=False
        )

    def forward(
        self,
        query_embed: Tensor,
        ref_pts: Tensor,
        long_memory: Tensor,
        last_output: Tensor,
        output_embed: Tensor,
        boxes: Tensor,
        valid: Tensor,
        refresh: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        # These operators are the official eval query updater. Where replaces
        # data-dependent indexed assignment. Valid non-refreshing tracks
        # still take part in memory attention, including TAQ's LOST tracks.
        updater = self.updater
        update = (valid & refresh)[:, None]
        refs = torch.where(update, self.inverse_sigmoid(boxes), ref_pts)
        pos = updater.query_pos_head(
            self.position(refs.sigmoid(), updater.hidden_dim // 2)
        )
        weighted = updater.confidence_weight_net(output_embed) * output_embed
        short = updater.short_memory_fusion(torch.cat((weighted, last_output), dim=-1))
        # When the sequence is empty only padding sees the first key.
        safe_keys = valid | (~valid.any() & self.first_slot)
        attended = updater.memory_attn(
            (short + pos)[None],
            (long_memory + pos)[None],
            output_embed[None],
            key_padding_mask=~safe_keys[None],
        )[0][0]
        target = updater.memory_ffn(
            updater.memory_norm(output_embed + updater.memory_dropout(attended))
        )
        query = updater.query_feat_ffn(
            updater.query_feat_norm(long_memory + updater.query_feat_dropout(target))
        )
        coefficient = updater.long_memory_lambda
        averaged = (1 - coefficient) * long_memory + coefficient * output_embed
        return (
            torch.where(update, query, query_embed),
            refs,
            torch.where(update, averaged, long_memory),
            torch.where(update, output_embed, last_output),
        )


def _padded_hqg_memory(
    generator: nn.Module,
    trackers: list[Any],
    batch_size: int,
    device: torch.device,
    max_state_inclusive: int | None = None,
    extra_states: tuple[int, ...] | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    # HQG normally compacts eligible rows using NonZero and Python .item().
    # Mask those same keys in place so the temporal graph has a fixed shape.
    track = trackers[0]
    valid = track.valid
    if max_state_inclusive is not None:
        eligible = track.states <= max_state_inclusive
        for state in extra_states or ():
            eligible = eligible | (track.states == state)
        valid = valid & eligible
    anchors = track.ref_pts[None]
    time = track.disappear_time.clamp_min(0)[None]
    position = generator.st_embedding(anchors.sigmoid(), time, valid[None])
    return anchors, track.query_embed[None], ~valid[None], position


class TaqFrame(nn.Module):
    def __init__(
        self,
        detector: TaqMotrDetector,
        nested: Callable[..., Any],
        memory: TrackMemory,
    ) -> None:
        super().__init__()
        self.backbone = detector.model.backbone
        self.encoder = detector.model.encoder
        self.decoder = detector.model.decoder
        self.checkpoint_level = detector.model.checkpoint_level
        self.memory = memory
        self.nested = nested

    def forward(
        self,
        image: Tensor,
        query_embed: Tensor,
        ref_pts: Tensor,
        long_memory: Tensor,
        last_output: Tensor,
        output_embed: Tensor,
        boxes: Tensor,
        valid: Tensor,
        refresh: Tensor,
        states: Tensor,
        disappear_time: Tensor,
    ) -> tuple[Tensor, ...]:
        image_mask = image.new_zeros((1, *image.shape[-2:]), dtype=torch.bool)
        frames = self.nested(image, image_mask)
        features, masks = self.encoder(self.backbone(frames), image_mask)
        updated = self.memory(
            query_embed,
            ref_pts,
            long_memory,
            last_output,
            output_embed,
            boxes,
            valid,
            refresh,
        )
        track = SimpleNamespace(
            query_embed=updated[0],
            ref_pts=updated[1],
            states=states,
            disappear_time=disappear_time,
            valid=valid,
        )
        generator = self.decoder.query_generator
        with patch.object(
            generator,
            "_get_track_mem",
            lambda *a, **kw: _padded_hqg_memory(generator, *a, **kw),
        ):
            decoded = self.decoder(
                features, masks, [{}], [track], self.checkpoint_level
            )
        main = decoded["main_outputs"]
        return (
            main["pred_logits"].float(),
            main["pred_bboxes"].float(),
            main["query_mask"],
            decoded["pred_queries"].float(),
            decoded["pred_ref_point"].float(),
            *updated,
        )


class MeFrame(nn.Module):
    def __init__(self, detector: MeMotrDetector, nested: Callable[..., Any]) -> None:
        super().__init__()
        self.model = detector.model
        self.nested = nested

    def forward(
        self, image: Tensor, query_embed: Tensor, ref_pts: Tensor, valid: Tensor
    ) -> tuple[Tensor, ...]:
        image_mask = image.new_zeros((1, *image.shape[-2:]), dtype=torch.bool)
        # SeqDataset emits 800x1422; the pinned NestedTensor aligns the width
        # to 1440. Keep that padding and its validity mask inside the graph.
        pad = (0, -HW["memotr"][1] % 32, 0, -HW["memotr"][0] % 32)
        frame = self.nested(
            nn.functional.pad(image, pad),
            nn.functional.pad(image_mask, pad, value=True),
        )
        query_mask = torch.cat(
            (valid.new_zeros(self.model.n_det_queries), ~valid), dim=0
        )[None]
        track = SimpleNamespace(query_embed=query_embed, ref_pts=ref_pts)
        # Substitute only the native batch packing. Frame and transformer
        # inference retain the pinned learned modules and their key masks.
        with (
            patch.object(
                self.model,
                "get_track_query_embed",
                lambda tracks: tracks[0].query_embed[None],
            ),
            patch.object(
                self.model,
                "get_track_reference_points",
                lambda tracks: tracks[0].ref_pts[None],
            ),
            patch.object(self.model, "get_query_mask", lambda tracks: query_mask),
        ):
            decoded = self.model(frame=frame, tracks=[track])
        return (
            decoded["pred_logits"].float(),
            decoded["pred_bboxes"].float(),
            decoded["query_mask"],
            decoded["aux_outputs"][-1]["queries"].float(),
            decoded["last_ref_pts"].float(),
            decoded["det_query_embed"].float(),
            decoded["outputs"].float(),
        )


class _PluginSample(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        value: Tensor,
        shapes: Tensor,
        starts: Tensor,
        locations: Tensor,
        weights: Tensor,
        sampled: Tensor,
        batch: int,
        queries: int,
        heads: int,
        channels: int,
    ) -> Tensor:
        return sampled.reshape(batch, queries, heads * channels)

    @staticmethod
    def symbolic(
        graph: Any,
        value: Any,
        shapes: Any,
        starts: Any,
        locations: Any,
        weights: Any,
        sampled: Any,
        batch: int,
        queries: int,
        heads: int,
        channels: int,
    ) -> Any:
        sampled_with_heads = graph.op(
            f"trt::{PLUGIN}",
            value,
            shapes,
            starts,
            locations,
            weights,
            plugin_version_s=PLUGIN_VERSION,
        ).setType(value.type().with_sizes([batch, queries, heads, channels]))
        # The plugin ABI returns separate head and channel dimensions. Make
        # the flattening an explicit reshape with the same static sizes.
        flat = [batch, queries, heads * channels]
        shape = graph.op("Constant", value_t=torch.tensor(flat, dtype=torch.int64))
        return graph.op("Reshape", sampled_with_heads, shape).setType(
            value.type().with_sizes(flat)
        )


@contextmanager
def sampling(module: Any, plugin: bool) -> Iterator[None]:
    def sample(
        value: Tensor,
        geometry: Tensor,
        starts: Tensor,
        locations: Tensor,
        weights: Tensor,
        step: int,
    ) -> Tensor:
        with torch.autocast("cpu", enabled=False):
            value, locations, weights = (
                value.float(),
                locations.float(),
                weights.float(),
            )
            shapes = [(h, w) for h, w in geometry.tolist()]
            result: Tensor = module.ms_deform_attn_core_pytorch(
                value, shapes, locations, weights
            )
            if plugin:
                # These are fixed by the image bucket. Materialize the native
                # prefix offsets directly. Tracing MeMOTR's live CumSum+Slice
                # for this input breaks Torch's legacy scalar shape inference.
                ends = list(accumulate(height * width for height, width in shapes))
                spatial = torch.tensor(shapes, dtype=torch.int32, device=value.device)
                level_starts = spatial.new_tensor([0, *ends[:-1]])
                return _PluginSample.apply(
                    value,
                    spatial,
                    level_starts,
                    locations,
                    weights,
                    result,
                    int(value.shape[0]),
                    int(locations.shape[1]),
                    int(value.shape[2]),
                    int(value.shape[3]),
                )
            return result

    with patch.object(module.MSDeformAttnFunction, "apply", staticmethod(sample)):
        yield


def learned_graphs(
    detector: Detector, upstream: Path, capacity: int
) -> Iterator[tuple[str, nn.Module, tuple[str, ...], tuple[str, ...], Any]]:
    """Yield split points in the order the native CPU host schedules them."""
    updater = detector.model.query_updater
    if isinstance(detector, TaqMotrDetector):
        with upstream_imports(upstream, ("module",)):
            common = import_module("module.nn.common")
            ops = import_module("module.nn.ops.functions.ms_deform_attn_func")
        memory = TrackMemory(
            updater, common.inverse_sigmoid, updater.pos_embedding, capacity
        )
        yield (
            "frame",
            TaqFrame(detector, common.NestedTensor, memory),
            ("image", *TAQ_INPUTS),
            (*TAQ_DECODED, *MEMORY_OUTPUTS),
            ops,
        )
    else:
        if not detector.model.use_dab or detector.config["EXTRA_TRACK_ATTN"]:
            raise ValueError(
                "The pinned MeMOTR export requires DAB and masked joint attention"
            )
        with upstream_imports(upstream, ("models", "utils")):
            utils = import_module("utils.utils")
            nested = import_module("utils.nested_tensor").NestedTensor
            position = import_module("models.utils").pos_to_pos_embed
            ops = import_module("models.ops.functions.ms_deform_attn_func")
        yield (
            "frame",
            MeFrame(detector, nested),
            ("image", *ME_FRAME),
            ME_DECODED,
            ops,
        )
        memory = TrackMemory(updater, utils.inverse_sigmoid, position, capacity)
        yield "memory", memory, MEMORY_INPUTS, MEMORY_OUTPUTS, ops


def graph_inputs(
    names: tuple[str, ...], model: str, capacity: int, hidden: int
) -> tuple[Tensor, ...]:
    shapes = {
        "image": (1, 3, *HW[model]),
        "query_embed": (capacity, hidden),
        "ref_pts": (capacity, 4),
        "long_memory": (capacity, hidden),
        "last_output": (capacity, hidden),
        "output_embed": (capacity, hidden),
        "boxes": (capacity, 4),
        "valid": (capacity,),
        "refresh": (capacity,),
        "states": (capacity,),
        "disappear_time": (capacity,),
    }
    dtypes = {
        "valid": torch.bool,
        "refresh": torch.bool,
        "states": torch.int64,
        "disappear_time": torch.int64,
    }
    return tuple(
        torch.zeros(shapes[name], dtype=dtypes.get(name, torch.float32))
        for name in names
    )


def _require_mask(mask: Tensor, det_count: int, count: int, capacity: int) -> None:
    if mask.shape != (1, det_count + capacity) or mask.dtype != torch.bool:
        raise ValueError("Unexpected exported decoder mask spec")
    expected_pad = torch.arange(capacity, device=mask.device) >= count
    if not torch.equal(mask[0, det_count:], expected_pad):
        raise ValueError("Exported decoder mask does not match the carried track slots")


def _apply_memory(track: Any, result: Bindings, count: int) -> None:
    for name in MEMORY:
        setattr(track, name, result[f"next_{name}"][:count].clone())


def bind_host(
    detector: Detector, run: Mapping[str, Execute], capacity: int, backend: str
) -> None:
    """Switch all learned operations while retaining the adapter's official host."""
    if detector.runtime.device.type != "cpu":
        raise ValueError("The graph runtime uses the pinned native host on CPU")
    if isinstance(detector, TaqMotrDetector):
        if run.keys() != {"frame"}:
            raise ValueError("TAQ-MOTR requires exactly one frame graph")
        det_count = detector.config["Decoder"]["num_queries"]
        # Fixed by the pinned official TrackState enum.
        state_module = import_module("module.nn.life_cycle_management")
        noise = int(state_module.TrackState.NOISE)
        max_state = detector.model.query_updater.update_max_state

        def taq_frame(
            image: Any, info: dict[str, Any], previous: list[Any]
        ) -> tuple[list[Any], dict[str, Any]]:
            if detector._model_hw != HW[detector.model_id]:
                raise ValueError(
                    f"The graph requires preprocessed H/W {HW[detector.model_id]}"
                )
            track = previous[0].clone()
            packed, count = padded_tracks(
                track,
                (*MEMORY, "output_embed", "boxes", "states", "disappear_time"),
                capacity,
            )
            states = packed["states"]
            packed["refresh"] = (states <= max_state) | (states == noise)
            result = run["frame"]({"image": image.tensors, **packed})
            _require_mask(result["query_mask"], det_count, count, capacity)
            _apply_memory(track, result, count)
            end = det_count + count
            return [track], {
                "main_outputs": {
                    "pred_logits": result["logits"][:, :end],
                    "pred_bboxes": result["boxes_cxcywh"][:, :end],
                    "query_mask": result["query_mask"][:, :end],
                },
                "pred_queries": result["queries"][:, :, :end],
                "pred_ref_point": result["references"][:, :, :end],
                "meta": {"query_nums": [0, det_count, count]},
            }

        detector.forward_frame = taq_frame
    else:
        if run.keys() != {"frame", "memory"}:
            raise ValueError("MeMOTR requires both the frame and memory graphs")
        det_count = detector.model.n_det_queries
        updater = detector.model.query_updater

        def me_frame(image: Any, previous: list[Any]) -> dict[str, Any]:
            height, width = HW[detector.model_id]
            if detector._model_hw != (height, width):
                raise ValueError(
                    f"The graph requires preprocessed H/W {(height, width)}"
                )
            packed, count = padded_tracks(
                previous[0], ("query_embed", "ref_pts"), capacity
            )
            result = run["frame"](
                {"image": image.tensors[:, :, :height, :width], **packed}
            )
            _require_mask(result["query_mask"], det_count, count, capacity)
            end = det_count + count
            return {
                "pred_logits": result["logits"][:, :end],
                "pred_bboxes": result["boxes_cxcywh"][:, :end],
                "query_mask": result["query_mask"][:, :end],
                "last_ref_pts": result["references"][:, :end],
                "outputs": result["output_embed"][:, :end],
                "det_query_embed": result["det_query_embed"],
                "aux_outputs": [{"queries": result["queries"][:, :end]}],
            }

        def me_memory(previous: list[Any], born: list[Any]) -> list[Any]:
            tracks: list[Any] = updater.select_active_tracks(previous, born, None)
            track = tracks[0]
            packed, count = padded_tracks(
                track, (*MEMORY, "output_embed", "boxes"), capacity
            )
            refresh = track.logits.sigmoid()[:, 0] > updater.update_threshold
            packed["refresh"] = torch.cat(
                (refresh, refresh.new_zeros(capacity - count)), dim=0
            )
            _apply_memory(track, run["memory"](packed), count)
            return tracks

        detector.forward_frame = me_frame
        detector.update_memory = me_memory
    detector.backend = backend
