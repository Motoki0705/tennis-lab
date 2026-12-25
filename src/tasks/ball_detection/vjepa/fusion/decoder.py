"""The two arms: the detector's DPT decoder, without and with the V-JEPA features.

Both start from the decoder and the head of the same detector. The second arm
adds a projection of the V-JEPA features to two CNN levels before the decoder.
Its last layer starts at zero, so both arms start with the detector's output.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from src.tasks.ball_detection.models.mdd import MDDDPTDetector
from src.tasks.ball_detection.models.mdd.execution import decode_frame_heatmaps
from src.tasks.ball_detection.vjepa.features import FeaturePins
from src.tasks.ball_detection.vjepa.fusion.cnn import STRIDES, FrozenCNN, Levels
from src.tasks.ball_detection.vjepa.grid import PAIR, Size
from src.tennis_scene.analytics.ingest.input_files import FileRef

SCHEMA = "ball_vjepa_fusion.v1"
CNN, FUSION = "cnn", "cnn-vjepa"
ARMS = (CNN, FUSION)
ADAPTED_LEVELS = (1, 2)  # strides 16 and 32; a V-JEPA cell is about 27 px wide at 1280x720


@dataclass(frozen=True)
class AdapterConfig:
    grid: Size  # rows and columns of the V-JEPA features
    channels: int
    width: int


def axis_weights(cells: int, stride: int, size: int) -> Tensor:
    """``[ceil(size / stride), cells]``: V-JEPA cells interpolated at the CNN cells' centres.

    The strided 3x3 convolutions with padding 1 centre cell ``i`` of a level on
    input pixel ``stride * i``. V-JEPA cell ``j`` covers the input pixels
    ``[j, j + 1) * size / cells``: both inputs are resizes of the complete
    image, so the size of the source image cancels.
    """
    centres: NDArray[np.int64] = stride * np.arange(-(-size // stride))
    position = ((centres + 0.5) * cells / size - 0.5).clip(0, cells - 1)
    low = np.floor(position).astype(np.int64).clip(max=cells - 2)
    rows = np.arange(len(centres))
    weights: NDArray[np.float32] = np.zeros((len(centres), cells), np.float32)
    weights[rows, low], weights[rows, low + 1] = 1 - (position - low), position - low
    return torch.from_numpy(weights)


class GridToLevel(nn.Module):
    """Read ``[N, C, H, W]`` V-JEPA cells at the centres of one CNN level's cells, in FP32."""

    rows: Tensor
    columns: Tensor

    def __init__(self, grid: Size, stride: int, image_size: Size) -> None:
        super().__init__()
        self.register_buffer("rows", axis_weights(grid[0], stride, image_size[0]), persistent=False)
        self.register_buffer("columns", axis_weights(grid[1], stride, image_size[1]), persistent=False)

    def forward(self, cells: Tensor) -> Tensor:
        with torch.autocast(cells.device.type, enabled=False):
            return self.rows @ cells.float() @ self.columns.T


class VJEPAAdapter(nn.Module):
    """Saved features ``[N, H, W, D]`` to one addition for each adapted CNN level.

    A time step covers two frames. The last layer has separate outputs for the
    first and the second one, and ``second`` selects the output of each row.
    """

    def __init__(self, config: AdapterConfig, *, channels: tuple[int, ...], image_size: Size) -> None:
        super().__init__()
        self.config = config
        self.norm = nn.LayerNorm(config.channels)
        self.trunk = nn.Sequential(nn.Conv2d(config.channels, config.width, 1), nn.GELU())
        self.outputs = nn.ModuleList(
            nn.Conv2d(config.width, PAIR * channels[level], 1) for level in ADAPTED_LEVELS
        )
        for output in self.outputs:
            nn.init.zeros_(cast(nn.Conv2d, output).weight)
            nn.init.zeros_(cast(Tensor, cast(nn.Conv2d, output).bias))
        self.placements = nn.ModuleList(
            GridToLevel(config.grid, STRIDES[level], image_size) for level in ADAPTED_LEVELS
        )

    def forward(self, saved: Tensor, second: Tensor) -> tuple[Tensor, ...]:
        hidden = self.trunk(self.norm(saved).permute(0, 3, 1, 2))
        result = []
        for place, output in zip(self.placements, self.outputs, strict=True):
            both = output(place(hidden)).unflatten(1, (PAIR, -1))
            result.append(both[torch.arange(len(second), device=second.device), second])
        return tuple(result)


class ArmDecoder(nn.Module):
    """CNN levels ``[N, C, h, w]`` of single frames to ``[N, H/4, W/4]`` heatmap logits."""

    def __init__(self, detector: MDDDPTDetector, image_size: Size, adapter: VJEPAAdapter | None) -> None:
        super().__init__()
        self.decoder, self.head = deepcopy(detector.decoder), deepcopy(detector.head)
        self.adapter = adapter
        self.heatmap = (-(-image_size[0] // 4), -(-image_size[1] // 4))
        self.requires_grad_(True)

    def forward(self, levels: Levels, saved: Tensor | None = None, second: Tensor | None = None) -> Tensor:
        fused = list(levels)
        if self.adapter is not None:
            for level, addition in zip(ADAPTED_LEVELS, self.adapter(saved, second), strict=True):
                fused[level] = fused[level].float() + addition.float()
        logits = decode_frame_heatmaps(
            self.decoder, self.head, tuple(level[None] for level in fused), output_size=self.heatmap,
            frame_chunk_size=None, activation_checkpointing=False,
        )
        return logits[0]


def build_arms(cnn: FrozenCNN, config: AdapterConfig) -> dict[str, ArmDecoder]:
    """Both arms at the detector's weights, on the device of the CNN."""
    channels = tuple(shape[0] for shape in cnn.level_shapes)
    adapter = VJEPAAdapter(config, channels=channels, image_size=cnn.image_size)
    return {
        name: ArmDecoder(cnn.detector, cnn.image_size, part).to(cnn.device)
        for name, part in ((CNN, None), (FUSION, adapter))
    }


def arm_logits(
    arm: ArmDecoder, levels: Levels, saved: Tensor | None, second: Tensor | None, device: torch.device
) -> Tensor:
    """FP32 logits: BF16 autocast on CUDA, FP32 on the CPU. Training and inference both enter here."""
    if (arm.adapter is None) != (saved is None) or (saved is None) != (second is None):
        raise ValueError("Only the arm with an adapter takes V-JEPA features, and it needs them")
    cuda = device.type == "cuda"
    inputs = [level if cuda else level.float() for level in levels]
    features = None if saved is None else saved.to(device, non_blocking=True).float()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda):
        logits = arm(tuple(inputs), features, second)
    return cast(Tensor, logits.float())


def arms_payload(
    arms: dict[str, ArmDecoder], cnn: FrozenCNN, config: AdapterConfig, pins: FeaturePins,
    training: dict[str, Any],
) -> dict[str, Any]:
    return dict(
        schema=SCHEMA, adapter=asdict(config), features=asdict(pins), cnn_sha256=cnn.reference.sha256,
        arms={name: arm.state_dict() for name, arm in arms.items()}, training=training,
    )


def load_arms(reference: FileRef, cnn: FrozenCNN, pins: FeaturePins) -> tuple[dict[str, ArmDecoder], dict[str, Any]]:
    """Restore both arms strictly, on the CNN and the V-JEPA features they were trained with."""
    saved = torch.load(reference.verify(), map_location="cpu", weights_only=True)
    if saved.get("schema") != SCHEMA:
        raise ValueError(f"{reference.path}: not a {SCHEMA} artifact")
    if saved["features"] != asdict(pins) or saved["cnn_sha256"] != cnn.reference.sha256:
        raise ValueError(f"{reference.path}: trained on another CNN or on other features than {pins.version}")
    config = AdapterConfig(**{**saved["adapter"], "grid": tuple(saved["adapter"]["grid"])})
    arms = build_arms(cnn, config)
    if saved["arms"].keys() != arms.keys():
        raise ValueError(f"{reference.path}: expected the arms {ARMS}")
    for name, arm in arms.items():
        arm.load_state_dict(saved["arms"][name], strict=True)
        arm.eval()
    return arms, saved["training"]
