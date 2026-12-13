"""Native video and ball track identity shared by the annotation formats."""

from fractions import Fraction
from typing import Literal, Self

from pydantic import ConfigDict, Field, model_validator

from src.tasks.base.annotation.contracts import Digest, Document, Identifier

Occlusion = Literal["not_occluded", "occluded", "unknown", "not_applicable"]


def occlusion_flag(value: Occlusion) -> bool | None:
    """Only the two explicit reports determine whether a ball was occluded."""
    return {"occluded": True, "not_occluded": False}.get(value)


class VideoDocument(Document):
    # Editing code can use model_copy(), which deliberately bypasses validation.
    model_config = ConfigDict(revalidate_instances="always")


class VideoIdentity(VideoDocument):
    """Original bytes and native decoding metadata, independent of a live path."""

    recording_id: str = Field(min_length=1)
    camera_id: Identifier
    file_name: str = Field(min_length=1)
    media_sha256: Digest
    size_bytes: int = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    frame_count: int = Field(gt=0)
    time_base: str
    nominal_fps: str
    rotation: Literal[0] = 0

    @model_validator(mode="after")  # type: ignore[untyped-decorator]
    def timing(self) -> Self:
        try:
            time_base = Fraction(self.time_base)
            fps = Fraction(self.nominal_fps)
        except (ValueError, ZeroDivisionError) as error:
            raise ValueError(
                "time_base and nominal_fps must be positive rationals"
            ) from error
        if time_base <= 0 or fps <= 0:
            raise ValueError("time_base and nominal_fps must be positive rationals")
        if not self.recording_id.strip() or not self.file_name.strip():
            raise ValueError("recording_id and file_name must not be blank")
        return self


class BallTarget(VideoDocument):
    label: Literal["tennis_ball"] = "tennis_ball"
    track_id: Identifier
