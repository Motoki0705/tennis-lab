"""Unified predictor class for BLCS inference."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Self, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from src.tasks.base.generate_dataset import (
    PHYSICAL_V1_SELECTOR,
    CourtKeypointContract,
    CourtKeypointContractMismatchError,
    CourtReferenceFrameProvenance,
    build_physical_court_provenance,
    resolve_court_keypoint_contract,
)
from src.tasks.base.inference.predictor import BasePredictor
from src.tasks.base.model_io import (
    ModelInputContractError,
    validate_model_artifact_court_keypoint_contract,
)
from src.tasks.blcs.model_io import (
    BLCSTrajectoryPrediction,
    TrajectoryBoundModelIO,
    TrajectoryModelIOAdapter,
)
from src.tasks.blcs.model_io.checkpoints import load_checkpoint_model
from src.utils.configuration import PathResolver
from src.utils.device import resolve_device
from src.utils.schema.court import COURT_COORD_SCALE_XYZ


class BLCSPredictor(BasePredictor[BLCSTrajectoryPrediction]):
    """Unified BLCS model inference predictor.

    Supports the standard BLCS trajectory model profiles exposed by the model-I/O
    factory.

    Attributes:
        model: The BLCS model.
        device: The inference device.

    Example:
        >>> predictor = BLCSPredictor.load_from_checkpoint("model.ckpt", device="cuda")
        >>> result = predictor.predict(
        ...     ball_uv, court_kp, ball_vis, padding_mask, court_vis
        ... )
        >>> print(result.position.shape)  # (B, T, 3)

    """

    def __init__(
        self,
        model_io: TrajectoryBoundModelIO,
        device: torch.device,
        norm_scale_xyz: tuple[float, float, float] = COURT_COORD_SCALE_XYZ,
        court_keypoint_contract: CourtKeypointContract | str = "physical_v1",
    ) -> None:
        """Initialize the predictor.

        Use load_from_checkpoint to create instances in most cases.

        Args:
            model: Initialized BLCS model.
            device: Inference device.

        """
        self.court_keypoint_contract = (
            court_keypoint_contract
            if isinstance(court_keypoint_contract, CourtKeypointContract)
            else resolve_court_keypoint_contract(court_keypoint_contract)
        )
        if self.court_keypoint_contract.selector != PHYSICAL_V1_SELECTOR:
            raise CourtKeypointContractMismatchError(
                "BLCS inference only supports physical_v1 CourtKP20."
            )
        self.model_io = model_io
        self.model = model_io.model.to(device)
        self.io_adapter = cast("TrajectoryModelIOAdapter", model_io.adapter)
        self.device = device
        self.norm_scale_xyz = norm_scale_xyz
        self.model.eval()

    @property
    def input_profile(self) -> str:
        """Return the adapter-declared input profile without model class checks."""
        return str(self.io_adapter.input_profile)

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: str | Path | Iterable[str | Path],
        *,
        resolver: PathResolver,
        device: str | torch.device,
        court_keypoints: CourtKeypointContract | str | None = None,
        **kwargs: Any,
    ) -> Self:
        """Create a BLCSPredictor from a checkpoint file.

        Args:
            checkpoint_path: Path to checkpoint file (.ckpt).
            device: Inference device.
            **kwargs: Extra options are rejected; model restoration is always strict.

        Returns:
            Initialized BLCSPredictor instance.

        Raises:
            FileNotFoundError: If checkpoint file does not exist.

        """
        checkpoints = cls._ensure_checkpoint(checkpoint_path, resolver=resolver)
        if len(checkpoints) != 1:
            raise ValueError(
                f"{cls.__name__} expects exactly one checkpoint, got {len(checkpoints)}."
            )
        if kwargs:
            raise TypeError(
                "BLCSPredictor owns strict checkpoint restoration; "
                f"unsupported options: {sorted(kwargs)}"
            )
        binding, checkpoint_runtime = load_checkpoint_model(
            checkpoints[0], runtime_court_keypoints=court_keypoints
        )
        return cls(
            model_io=binding,
            device=resolve_device(device),
            court_keypoint_contract=checkpoint_runtime.court_keypoint_contract,
        )

    def _prediction_provenance(
        self,
        batch: Mapping[str, object],
        *,
        batch_size: int,
        explicit: tuple[CourtReferenceFrameProvenance, ...] | None = None,
    ) -> tuple[CourtReferenceFrameProvenance, ...]:
        batch_provenance = batch.get("court_reference_provenance")
        if (
            explicit is not None
            and batch_provenance is not None
            and (
                not isinstance(batch_provenance, (tuple, list))
                or tuple(batch_provenance) != explicit
            )
        ):
            raise ModelInputContractError(
                "Explicit BLCS prediction provenance does not match the batch."
            )
        raw = explicit if explicit is not None else batch_provenance
        if raw is None:
            return tuple(build_physical_court_provenance() for _ in range(batch_size))
        if not isinstance(raw, (tuple, list)) or len(raw) != batch_size:
            raise ValueError(
                "Prediction provenance must contain exactly one record per batch item."
            )
        records = tuple(raw)
        if any(
            not isinstance(record, CourtReferenceFrameProvenance) for record in records
        ):
            raise TypeError("Prediction provenance entries must be validated records.")
        typed = records
        if any(
            record.contract_id != self.court_keypoint_contract.contract_id
            for record in typed
        ):
            raise CourtKeypointContractMismatchError(
                "Prediction provenance does not match the predictor CourtKP contract."
            )
        return typed

    def _validate_direct_contract(
        self,
        document: Mapping[str, object] | None,
    ) -> None:
        validate_model_artifact_court_keypoint_contract(
            {} if document is None else document,
            self.court_keypoint_contract,
            location="BLCS direct inference input",
        )

    def predict_batch(
        self,
        batch: Mapping[str, object],
        *,
        denormalize: bool,
        court_reference_provenance: tuple[CourtReferenceFrameProvenance, ...]
        | None = None,
    ) -> BLCSTrajectoryPrediction:
        """Validate, execute, and decode one typed trajectory batch."""
        moved = {
            key: value.to(self.device) if isinstance(value, Tensor) else value
            for key, value in batch.items()
        }
        with torch.no_grad():
            prediction = self.model_io.run(moved)
        position = prediction.position
        velocity = prediction.velocity
        provenance = self._prediction_provenance(
            batch,
            batch_size=int(position.shape[0]),
            explicit=court_reference_provenance,
        )
        if denormalize:
            position = self._denormalize_coords(position, self.norm_scale_xyz)
            if velocity is not None:
                velocity = self._denormalize_coords(velocity, self.norm_scale_xyz)
        return BLCSTrajectoryPrediction(
            position=position.detach().cpu(),
            velocity=None if velocity is None else velocity.detach().cpu(),
            physics_parameters=(
                None
                if prediction.physics_parameters is None
                else prediction.physics_parameters.detach().cpu()
            ),
            event_logits=(
                None
                if prediction.event_logits is None
                else prediction.event_logits.detach().cpu()
            ),
            court_reference_provenance=provenance,
            coordinates_in_metres=denormalize,
        )

    def predict_multiview_arrays(
        self,
        *,
        ball_uv: NDArray[np.float32],
        court_kp: NDArray[np.float32],
        ball_vis: NDArray[np.bool_],
        court_vis: NDArray[np.bool_] | NDArray[np.float32],
        denormalize: bool,
        court_keypoint_document: Mapping[str, object] | None = None,
        court_reference_provenance: tuple[CourtReferenceFrameProvenance, ...]
        | None = None,
    ) -> BLCSTrajectoryPrediction:
        """Build and predict one explicit multiview scene-array window."""
        if self.input_profile != "multiview":
            raise ValueError(
                "predict_multiview_arrays requires a multiview BLCS checkpoint."
            )
        self._validate_direct_contract(court_keypoint_document)
        batch = self.io_adapter.build_inference_batch_from_arrays(
            ball_uv=ball_uv,
            court_kp=court_kp,
            ball_vis=ball_vis,
            court_vis=court_vis,
        )
        return self.predict_batch(
            batch,
            denormalize=denormalize,
            court_reference_provenance=court_reference_provenance,
        )

    def predict_scene(
        self,
        scene: Mapping[str, object],
        cameras: list[int],
        *,
        denormalize: bool,
    ) -> BLCSTrajectoryPrediction:
        """Build the selected profile from a scene and return a typed decode."""
        scene_contract = scene.get("court_keypoint_contract")
        if (
            scene_contract is not None
            and scene_contract != self.court_keypoint_contract
        ):
            raise CourtKeypointContractMismatchError(
                "Scene and predictor CourtKP contracts do not match."
            )
        batch = self.io_adapter.build_inference_batch_from_scene(scene, cameras)
        return self.predict_batch(
            batch,
            denormalize=denormalize,
            court_reference_provenance=(build_physical_court_provenance(),),
        )

    def predict(
        self,
        ball_uv: Tensor,
        court_kp: Tensor,
        ball_vis: Tensor,
        padding_mask: Tensor,
        court_vis: Tensor,
        denormalize: bool = True,
        court_keypoint_document: Mapping[str, object] | None = None,
        court_reference_provenance: tuple[CourtReferenceFrameProvenance, ...]
        | None = None,
    ) -> BLCSTrajectoryPrediction:
        """Predict and return the adapter's typed trajectory decode.

        Args:
            ball_uv: Ball 2D trajectory tensor accepted by the loaded model.
            court_kp: Court keypoint tensor accepted by the loaded model.
            ball_vis: Ball visibility tensor.
            padding_mask: Ball padding tensor where ``True`` marks padding.
            court_vis: Court keypoint visibility tensor.
            denormalize: If True, convert positions to meters.

        """
        self._validate_direct_contract(court_keypoint_document)
        return self.predict_batch(
            {
                "ball_uv": ball_uv,
                "court_kp": court_kp,
                "ball_vis": ball_vis,
                "padding_mask": padding_mask,
                "court_vis": court_vis,
            },
            denormalize=denormalize,
            court_reference_provenance=court_reference_provenance,
        )
