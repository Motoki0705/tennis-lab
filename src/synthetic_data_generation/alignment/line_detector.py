"""Trained court-line detector boundary used by measured alignment evidence."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import replace
from typing import Protocol

import numpy as np
import torch
from numpy.typing import NDArray

from src.synthetic_data_generation.alignment.contracts import (
    LineInferenceDeterminismDiagnostics,
)
from src.synthetic_data_generation.alignment.line_inference_cache import (
    court_line_inference_identity,
)
from src.synthetic_data_generation.alignment.settings import CourtLineModelSettings
from src.tasks.court_detection.inference import CourtLinePredictor
from src.tasks.court_detection.model_io.images import (
    CourtInputGeometry,
    court_input_geometry,
)
from src.utils.configuration import PathResolver

_LINE_DEVICE_OVERRIDE_ENV = "TENNIS_LAB_ALIGNMENT_LINE_DEVICE"


class LineProbabilityDetector(Protocol):
    """Explicit trained detector boundary used by measured evidence collection."""

    def preflight(self) -> None:
        """Validate and load the configured detector without writing outputs."""

    def predict_probability(
        self,
        image_rgb: NDArray[np.uint8],
    ) -> NDArray[np.float32]:
        """Return finite court-line probabilities for one real image."""

    def input_geometry(self, image_size_hw: tuple[int, int]) -> CourtInputGeometry:
        """Return the probability grid of an image size and its way back to the image."""

    def determinism_diagnostics(self) -> LineInferenceDeterminismDiagnostics:
        """Return the strict inference policy/environment after preflight."""

    def inference_cache_identity(self) -> Mapping[str, object]:
        """Return only authorities that can change raw line probabilities."""


class ProductionCourtLineDetector:
    """Court-line predictor loaded from explicit repository/checkpoint authority."""

    def __init__(
        self, settings: CourtLineModelSettings, resolver: PathResolver, *, seed: int
    ) -> None:
        device_override = os.environ.get(_LINE_DEVICE_OVERRIDE_ENV)
        if device_override not in {None, "cpu"}:
            raise ValueError(
                f"{_LINE_DEVICE_OVERRIDE_ENV} must be unset or 'cpu', got "
                f"{device_override!r}."
            )
        self._settings = (
            replace(settings, device=device_override)
            if device_override is not None
            else settings
        )
        self._resolver = resolver
        self._predictor: CourtLinePredictor | None = None
        self._seed = seed
        self._determinism: LineInferenceDeterminismDiagnostics | None = None

    def preflight(self) -> None:
        """Load the exact configured model so incompatibility precedes invalidation."""
        if self._predictor is not None:
            return
        settings = self._settings
        if not settings.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Court-line checkpoint does not exist: {settings.checkpoint_path}"
            )
        if settings.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA device {settings.device!r} was requested for alignment, "
                "but CUDA is unavailable."
            )
        cublas_workspace_config: str | None = None
        if settings.device.startswith("cuda"):
            configured_workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
            if configured_workspace not in {None, ":4096:8", ":16:8"}:
                raise RuntimeError(
                    "CUBLAS_WORKSPACE_CONFIG conflicts with strict deterministic "
                    f"alignment inference: {configured_workspace!r}."
                )
            cublas_workspace_config = configured_workspace or ":4096:8"
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = cublas_workspace_config
        torch.manual_seed(self._seed)
        if settings.device.startswith("cuda"):
            torch.cuda.manual_seed_all(self._seed)
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        predictor = CourtLinePredictor.load_from_checkpoint(
            settings.checkpoint_path,
            resolver=self._resolver,
            device=settings.device,
        )
        line_spec = predictor.adapter.spec.target_bundle.targets["line"]
        if line_spec.output_channels != 1 or line_spec.channel_names != ("court_line",):
            raise ValueError(
                "Alignment requires the binary court_line probability head"
            )
        if settings.device.startswith("cuda") and predictor.device.type != "cuda":
            raise RuntimeError("Court predictor changed the requested CUDA device")
        self._predictor = predictor
        is_cuda = settings.device.startswith("cuda")
        self._determinism = LineInferenceDeterminismDiagnostics(
            seed=self._seed,
            device=settings.device,
            model_eval=not predictor.model.training,
            inference_mode=True,
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            deterministic_warn_only=(
                torch.is_deterministic_algorithms_warn_only_enabled()
            ),
            cudnn_benchmark=torch.backends.cudnn.benchmark,
            cudnn_deterministic=torch.backends.cudnn.deterministic,
            cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
            cublas_workspace_config=cublas_workspace_config,
            torch_version=str(torch.__version__),
            cuda_version=str(torch.version.cuda) if is_cuda else None,
            device_name=(
                torch.cuda.get_device_name(torch.device(settings.device))
                if is_cuda
                else "cpu"
            ),
            cross_hardware_bit_identity_claimed=False,
        )

    def predict_probability(
        self,
        image_rgb: NDArray[np.uint8],
    ) -> NDArray[np.float32]:
        """Run the trained model; no heuristic or identity fallback is available."""
        self.preflight()
        predictor = self._predictor
        if predictor is None:
            raise RuntimeError("Court-line predictor was not loaded by preflight.")
        with torch.inference_mode():
            probability = np.asarray(
                predictor.predict(image_rgb).probability.numpy(),
                dtype=np.float32,
            )
        if probability.ndim != 2 or min(probability.shape) < 2:
            raise ValueError(
                "Court-line predictor returned an invalid probability grid."
            )
        if not np.isfinite(probability).all():
            raise ValueError("Court-line predictor returned non-finite probabilities.")
        if np.any(probability < 0.0) or np.any(probability > 1.0):
            raise ValueError("Court-line predictor probabilities must lie in [0, 1].")
        return probability

    def input_geometry(self, image_size_hw: tuple[int, int]) -> CourtInputGeometry:
        """Return the geometry of the loaded model's own preprocessing."""
        self.preflight()
        predictor = self._predictor
        if predictor is None:
            raise RuntimeError("Court-line predictor was not loaded by preflight.")
        return court_input_geometry(image_size_hw, spec=predictor.adapter.spec)

    def determinism_diagnostics(self) -> LineInferenceDeterminismDiagnostics:
        """Return strict policy/environment diagnostics after loading the model."""
        self.preflight()
        diagnostics = self._determinism
        if diagnostics is None:
            raise RuntimeError("Line-detector preflight did not record determinism.")
        return diagnostics

    def inference_cache_identity(self) -> Mapping[str, object]:
        """Return a stable identity independent of downstream alignment settings."""
        self.preflight()
        assert self._predictor is not None
        identity: Mapping[str, object] = court_line_inference_identity(
            self._settings,
            seed=self._seed,
            checkpoint_identity=self._predictor.checkpoint_identity,
        )
        return identity


__all__ = ["LineProbabilityDetector", "ProductionCourtLineDetector"]
