"""All experimental sizes are explicit, including the visual projection."""

import re
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
)


class FeatureSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    version: Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*$")]
    backbone: str
    revision: Annotated[str, Field(min_length=1)] | None
    dim: PositiveInt | None
    kind: Literal["lm", "image", "video"]
    grid: tuple[PositiveInt, PositiveInt] = (14, 24)
    frame_stride: Literal[1, 2] = 2

    def model_post_init(self, __context: object) -> None:
        if self.kind == "lm" and (
            self.dim is None
            or self.revision is None
            or not re.fullmatch("[0-9a-f]{40}", self.revision)
            or self.grid != (14, 24)
            or self.frame_stride != 2
        ):
            raise ValueError("LM features require the pinned revision and Qwen layout")
        if self.kind == "image" and self.frame_stride != 1:
            raise ValueError("Image features require one grid per frame")

    def shape(self, frames: int) -> list[int]:
        return [
            (frames + self.frame_stride - 1) // self.frame_stride,
            *self.grid,
            self.channels,
        ]

    @property
    def channels(self) -> int:
        if self.dim is None:
            raise ValueError(
                "Read the feature manifest before constructing the network"
            )
        return int(self.dim)


class FlowConfig(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )

    purpose: Literal["smoke", "production"]
    width: PositiveInt
    heads: PositiveInt
    layers: PositiveInt
    rope_max_rad_per_s: PositiveFloat
    rope_base: Annotated[float, Field(gt=1)]
    steps: PositiveInt
    tau: Literal["uniform", "logit_normal", "zero_mix", "zero_logit_mix"] | None
    projection: Literal["linear", "factorized"]
    projection_rank: PositiveInt | None
    updates: PositiveInt
    learning_rate: PositiveFloat
    warmup_updates: NonNegativeInt
    schedule: Literal["constant", "cosine"]
    ema_decay: Annotated[float, Field(ge=0, lt=1)] | None
    checkpoint_every: PositiveInt
    validate_every: PositiveInt

    # Values for the original E002 and S3 files, which predate these fields.
    method: Literal["fm", "diffusion", "regression"] = "fm"
    loss: Literal["grouped", "split"] = "grouped"
    static_weight: Annotated[float, Field(ge=0)] = 1.0
    projection_weight: Annotated[float, Field(ge=0)] = 0.0
    dropout: Annotated[float, Field(ge=0, lt=1)] = 0.0
    weight_decay: Annotated[float, Field(ge=0)] = 0.01
    exclude_from_decay: bool = False
    seed: NonNegativeInt = 42
    features: tuple[FeatureSpec, ...] = ()

    noise_sigma_frames: Annotated[float, Field(ge=0)] = 0.0
    temporal_weight: Annotated[float, Field(ge=0)] = 0.0
    pack_2x2: bool = False
    skeleton: bool = False
    feedback_limit: PositiveFloat | None = None
    visual: bool = True
    ball_visual: bool = True
    ball_2d: bool = False
    ball_feedback: bool = False
    ball_ray: bool = Field(default=False, exclude_if=lambda v: not v)
    # E030: the point of the ray given with its direction. Every camera on the same
    # ray has the same point closest to the court origin.
    ball_ray_origin: Literal["centre", "closest"] = Field(
        default="centre", exclude_if=lambda v: v == "centre"
    )
    # Omission preserves the original detector and serialized checkpoints.
    ball_version: Literal["m001-ball-ai2d-v1", "m001-ball-a1024dp-v1"] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )

    # E026 mixes one observation-only Web update into every four.
    web_version: Literal["web-fixed34-v1"] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )

    # E028: 3D teachers of the three-camera recordings. With meiji_mix = (n, m), n of
    # every n + m updates follow the sequence of a run without them and m read them.
    meiji_version: Literal["meiji3-fm-v1"] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    meiji_mix: tuple[PositiveInt, PositiveInt] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )

    # E033: the version of the match_001 teacher over the times and masks that the
    # old and the improved labels share. None is the original teacher.
    teacher_version: Literal["m001-common-old-v1", "m001-common-new-v1"] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )

    # E034: train on match_001 to match_005 and match_007, all with their adopted 3D
    # teachers. The model reads one video stream and how many players a side has, but no
    # 2D detection and no camera. ``features`` names the version of match_001: the others
    # have the same encoder. None is match_001 alone.
    allmatch_version: Literal["allmatch-fm-v1"] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )

    # E029: one-sided penalty on Web predictions below the court, per metre.
    floor_weight: float = Field(default=0.0, ge=0, exclude_if=lambda v: v == 0)

    # Keep the old serialized configs (including their digests) byte-for-byte.
    fm_target: Literal["velocity", "x0"] = Field(
        default="velocity", exclude_if=lambda v: v == "velocity"
    )
    video_dropout: float = Field(default=0.0, ge=0, lt=1, exclude_if=lambda v: v == 0)
    # E030: expected coverage by hidden segments of 2D detections, in training only.
    detection_dropout: float = Field(
        default=0.0, ge=0, lt=1, exclude_if=lambda v: v == 0
    )
    train_clips: tuple[str, ...] | None = Field(
        default=None, min_length=22, max_length=22, exclude_if=lambda v: v is None
    )

    contact: bool = Field(default=False, exclude_if=lambda v: not v)
    reread: bool = Field(default=False, exclude_if=lambda v: not v)
    fk_weight: float = Field(default=0.0, ge=0, exclude_if=lambda v: v == 0)

    @property
    def grid(self) -> tuple[int, int]:
        return self.features[0].grid if self.features else (14, 24)

    @property
    def strides(self) -> tuple[int, ...]:
        return tuple(f.frame_stride for f in self.features) or (2,)

    @property
    def feature_dims(self) -> tuple[int, ...]:
        if not self.visual:
            return ()
        return tuple(f.channels for f in self.features) or (2048,)

    @property
    def generation_weights(self) -> Literal["model", "ema"]:
        return "model" if self.ema_decay is None else "ema"

    def model_post_init(self, __context: object) -> None:
        if self.contact and (
            not self.ball_2d
            or self.feedback_limit is None
            or self.ball_version is not None
        ):
            raise ValueError("Contact requires detector inputs and calibrated feedback")
        if self.reread and (
            self.feedback_limit is None
            or not self.visual
            or not self.ball_visual
            or len(self.features) != 1
            or self.features[0].backbone != "vjepa21_vitg16"
            or self.features[0].kind != "video"
        ):
            raise ValueError(
                "Reread requires feedback and a single V-JEPA grid for all objects"
            )
        if self.fm_target == "x0" and self.method != "fm":
            raise ValueError("The x0 FM target requires flow matching")
        # Ball-only synthetic updates all need video dropout, see ``ball_loss``.
        if self.tau == "zero_logit_mix" and (
            self.method != "fm"
            or self.fm_target != "velocity"
            or self.web_version is not None
            or self.video_dropout
        ):
            raise ValueError(
                "zero_logit_mix requires velocity FM on 3D scene teachers only"
            )
        if self.video_dropout and not self.visual:
            raise ValueError("Video dropout requires visual features")
        if self.train_clips is not None and (
            self.purpose != "production"
            or tuple(sorted(set(self.train_clips))) != self.train_clips
        ):
            raise ValueError("Expected sorted, distinct training clips in production")
        if not self.visual and not self.ball_visual:
            raise ValueError("Ball visual exclusion requires a visual stream")
        if self.ball_ray and not self.ball_2d:
            raise ValueError("Ball rays require calibrated detections")
        if self.ball_ray_origin != "centre" and not self.ball_ray:
            raise ValueError("A ray origin requires ball rays")
        if self.detection_dropout and not self.ball_2d:
            raise ValueError("Detection dropout requires joint and ball detections")
        if self.web_version is not None and (
            not self.ball_feedback or len(self.features) != 1
        ):
            raise ValueError("Web clips require E013 inputs and one visual stream")
        if (self.meiji_version is None) != (self.meiji_mix is None):
            raise ValueError("Set the three-camera version and its share together")
        if self.meiji_version is not None and (
            self.purpose != "production" or not self.ball_2d or len(self.features) != 1
        ):
            raise ValueError("Three-camera clips require detections and one stream")
        if self.allmatch_version is not None and (
            self.purpose != "production"
            or self.skeleton  # every other 2D input and the camera come with it
            or len(self.features) != 1
            or self.features[0].backbone != "vjepa21_vitg16"
            or self.temporal_weight
            or self.train_clips is not None
            or any((self.teacher_version, self.meiji_version, self.web_version))
        ):
            raise ValueError(
                "All matches train from one V-JEPA stream alone and no other teacher"
            )
        if self.floor_weight and self.web_version is None:
            raise ValueError("The floor penalty applies to Web clips only")
        if self.ball_version is not None and not self.ball_2d:
            raise ValueError("Ball input version requires ball_2d")
        if self.ball_2d and not self.skeleton:
            raise ValueError("Ball detections require the calibrated skeleton inputs")
        if self.ball_feedback and (not self.ball_2d or self.feedback_limit != 4.0):
            raise ValueError(
                "Ball feedback requires detections and the 128 px feedback limit"
            )
        if self.feedback_limit is not None and not self.skeleton:
            raise ValueError("Projection feedback requires skeleton inputs")
        if not self.visual and (self.features or not self.skeleton or self.pack_2x2):
            raise ValueError("A skeleton-only model must omit visual streams")
        if self.method == "regression" and self.noise_sigma_frames:
            raise ValueError(
                "Regression has no initial noise. Set noise_sigma_frames to zero"
            )
        if self.skeleton and self.method == "regression":
            raise ValueError("Skeleton experiments require FM or diffusion")
        if len({f.version for f in self.features}) != len(self.features):
            raise ValueError("Duplicate feature version")
        if any(f.grid != self.grid for f in self.features):
            raise ValueError("Only matching spatial grids can be concatenated")
        if self.pack_2x2 and any(n % 2 for n in self.grid):
            raise ValueError("2x2 packing requires even grid dimensions")
        if (self.method == "regression") != (self.tau is None):
            raise ValueError("Only regression requires tau=null")
        if self.width % 4 or self.width % (2 * self.heads):
            raise ValueError(
                "Spatial sinusoids need 4 | width and RoPE needs even head size"
            )
        if (self.projection == "factorized") != (self.projection_rank is not None):
            raise ValueError("Set a rank only for a factorized visual projection")
        if self.warmup_updates > self.updates:
            raise ValueError("warmup_updates exceeds the update budget")
        if self.schedule == "cosine" and max(1, self.warmup_updates) >= self.updates:
            raise ValueError("cosine needs at least one update after the peak")
