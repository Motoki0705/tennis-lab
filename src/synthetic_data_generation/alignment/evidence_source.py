"""Measured production alignment evidence from public NHT scene files only."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.synthetic_data_generation.alignment.camera_selection import (
    _classify_observable_cameras,
    _fixed_camera_selection,
    _partition_cameras_with_holdout_tail,
    _require_observable_camera_minima,
)
from src.synthetic_data_generation.alignment.contracts import (
    AlignmentAcceptancePolicy,
    AlignmentEvidence,
    CameraOwnershipRule,
    CameraSelectionPolicy,
    EvaluatedAlignment,
    FixedCameraSelectionDiagnostics,
)
from src.synthetic_data_generation.alignment.evidence_assembly import (
    _alignment_evidence_for_fixed_selection,
)
from src.synthetic_data_generation.alignment.fitting import fit_alignment
from src.synthetic_data_generation.alignment.ground_plane import _estimate_ground_plane
from src.synthetic_data_generation.alignment.handler import AlignmentStageHandler
from src.synthetic_data_generation.alignment.line_detector import (
    LineProbabilityDetector,
    ProductionCourtLineDetector,
)
from src.synthetic_data_generation.alignment.line_inference_cache import (
    load_or_predict_line_probabilities,
)
from src.synthetic_data_generation.alignment.line_inputs import (
    AlignmentLineInputBatch,
    AlignmentLineInputSource,
)
from src.synthetic_data_generation.alignment.line_projection import (
    _alignment_line_heatmaps,
    _project_probability_to_ground,
)
from src.synthetic_data_generation.alignment.settings import AlignmentEvidenceSettings
from src.synthetic_data_generation.reconstruction.scene_export import (
    StandardSceneExport,
)
from src.utils.configuration import PathResolver

_HOLDOUT_CAMERA_PREFIX_COUNT_OVERRIDE_ENV = (
    "TENNIS_LAB_ALIGNMENT_HOLDOUT_CAMERA_PREFIX_COUNT"
)


@dataclass(frozen=True, slots=True)
class _LineInferenceBatch:
    """Exact detector inputs and their camera-keyed probabilities."""

    inputs: AlignmentLineInputBatch
    probabilities: Mapping[str, NDArray[np.float32]]

    def __post_init__(self) -> None:
        if not isinstance(self.inputs, AlignmentLineInputBatch):
            raise TypeError("Line inference requires typed alignment inputs.")
        probabilities = dict(self.probabilities)
        if tuple(probabilities) != self.inputs.camera_ids:
            raise ValueError(
                "Line probabilities must preserve the exact detector-input camera order."
            )
        for camera_id, probability in probabilities.items():
            if (
                not isinstance(camera_id, str)
                or not isinstance(probability, np.ndarray)
                or probability.dtype != np.float32
                or probability.ndim != 2
                or min(probability.shape) < 2
                or not np.isfinite(probability).all()
                or np.any(probability < 0.0)
                or np.any(probability > 1.0)
            ):
                raise ValueError(
                    f"Invalid court-line probability for camera {camera_id!r}."
                )
        object.__setattr__(self, "probabilities", MappingProxyType(probabilities))


class MeasuredAlignmentEvidenceSource:
    """Deterministic fit/holdout evidence over explicit images and public geometry."""

    def __init__(
        self,
        settings: AlignmentEvidenceSettings,
        detector: LineProbabilityDetector,
        policy: AlignmentAcceptancePolicy,
        *,
        input_source: AlignmentLineInputSource,
        holdout_camera_prefix_count: int | None = None,
    ) -> None:
        if not callable(getattr(input_source, "preflight", None)) or not callable(
            getattr(input_source, "load", None)
        ):
            raise TypeError(
                "Measured alignment requires an explicit line-input source."
            )
        self._settings = settings
        self._detector = detector
        self._policy = policy
        self._input_source = input_source
        selected_count = (
            settings.camera_prefix_count
            if holdout_camera_prefix_count is None
            else holdout_camera_prefix_count
        )
        if (
            isinstance(selected_count, bool)
            or not isinstance(selected_count, int)
            or not settings.camera_prefix_count <= selected_count <= 96
        ):
            raise ValueError(
                "holdout_camera_prefix_count must lie between "
                f"{settings.camera_prefix_count} and 96."
            )
        self._holdout_camera_prefix_count = selected_count

    @property
    def input_source(self) -> AlignmentLineInputSource:
        """Return the explicit image authority bound at composition time."""
        return self._input_source

    def preflight(self, scene: StandardSceneExport) -> None:
        """Validate all real evidence and model requirements before mutation."""
        selected = _fixed_camera_selection(
            scene.cameras,
            settings=self._settings,
            camera_prefix_count=self._holdout_camera_prefix_count,
        ).ordered_cameras
        _partition_cameras_with_holdout_tail(selected, settings=self._settings)
        minimum_points = max(
            self._settings.ground_plane.minimum_candidate_points,
            self._settings.ground_plane.minimum_support_points,
        )
        if scene.point_count < minimum_points:
            raise ValueError(
                "NHT scene has too few public sparse points for ground fitting: "
                f"{scene.point_count} < {minimum_points}."
            )
        self._input_source.preflight(scene, selected)
        self._detector.preflight()

    def collect(self, scene: StandardSceneExport) -> AlignmentEvidence:
        """Measure lines and build disjoint metric correspondences without fallback."""
        return self.collect_evaluated(scene).evidence

    def collect_evaluated(self, scene: StandardSceneExport) -> EvaluatedAlignment:
        """Measure and evaluate the fixed evidence exactly once."""
        self.preflight(scene)
        return self._collect_after_preflight(scene)

    def _collect_after_preflight(
        self,
        scene: StandardSceneExport,
    ) -> EvaluatedAlignment:
        """Collect after input/model checks; production preflight caches this result."""
        fixed = _fixed_camera_selection(
            scene.cameras,
            settings=self._settings,
            camera_prefix_count=self._holdout_camera_prefix_count,
        )
        selected = fixed.ordered_cameras
        inputs = self._input_source.load(scene, selected)
        if inputs.camera_ids != tuple(camera.camera_id for camera in selected):
            raise ValueError(
                "Alignment line input source changed the fixed selected-camera order."
            )
        inference = self._predict_probabilities(scene, inputs)
        probabilities = inference.probabilities
        fit_assigned, holdout_assigned = _partition_cameras_with_holdout_tail(
            selected,
            settings=self._settings,
        )
        plane = _estimate_ground_plane(
            np.asarray(scene.points_scene[:, :3], dtype=np.float64),
            fit_assigned,
            seed=self._settings.seed,
            settings=self._settings.ground_plane,
        )
        projected_by_camera = {
            camera.camera_id: _project_probability_to_ground(
                probabilities[camera.camera_id],
                camera=camera,
                input_geometry=self._detector.input_geometry(
                    (camera.height, camera.width)
                ),
                plane=plane,
                model_settings=self._settings.line_model,
                projection_settings=self._settings.projection,
            )
            for camera in fit_assigned + holdout_assigned
        }
        observable = _classify_observable_cameras(
            fit_assigned,
            holdout_assigned,
            projected_by_camera=projected_by_camera,
            settings=self._settings,
        )
        _require_observable_camera_minima(observable, settings=self._settings)
        excluded_ids = {item.camera_id for item in observable.exclusions}
        selection = FixedCameraSelectionDiagnostics(
            policy=CameraSelectionPolicy.NESTED_UNIFORM_PREFIX_V1,
            ownership_rule=(
                CameraOwnershipRule.FIXED_UNIT_EVEN_HOLDOUT_SLOTS_V1
                if self._holdout_camera_prefix_count
                == self._settings.camera_prefix_count
                else CameraOwnershipRule.FIXED_UNIT_EVEN_HOLDOUT_TAIL_V1
            ),
            requested_camera_count=self._holdout_camera_prefix_count,
            available_camera_count=len(scene.cameras),
            partition_unit_count=self._settings.camera_partition_unit_count(),
            fit_cameras_per_unit=self._settings.minimum_fit_cameras,
            holdout_cameras_per_unit=self._settings.minimum_holdout_cameras,
            camera_prefix_ids=tuple(camera.camera_id for camera in selected),
            fit_camera_ids=tuple(camera.camera_id for camera in fit_assigned),
            holdout_camera_ids=tuple(camera.camera_id for camera in holdout_assigned),
            observed_camera_ids=tuple(
                camera.camera_id
                for camera in selected
                if camera.camera_id not in excluded_ids
            ),
            excluded_cameras=observable.exclusions,
        )
        try:
            evidence = _alignment_evidence_for_fixed_selection(
                scene=scene,
                plane=plane,
                fit_cameras=observable.fit,
                holdout_cameras=observable.holdout,
                probabilities=probabilities,
                line_inputs=inputs,
                projected_by_camera=projected_by_camera,
                settings=self._settings,
                policy=self._policy,
                selection=selection,
                determinism=self._detector.determinism_diagnostics(),
            )
            result = fit_alignment(evidence, policy=self._policy)
        except ValueError as error:
            raise ValueError(
                "Fixed-camera alignment evaluation failed without holdout-driven "
                f"reselection or refit: {type(error).__name__}: {error}"
            ) from error
        heatmaps = _alignment_line_heatmaps(
            camera_prefix=selected,
            probabilities=probabilities,
            line_inputs=inputs,
            projected_by_camera=projected_by_camera,
            metric_adapter=evidence.metric_adapter,
            ground_plane_frame=evidence.ground_plane_frame,
            settings=self._settings.projection,
            aggregate_camera_ids=tuple(camera.camera_id for camera in observable.fit),
        )
        return EvaluatedAlignment(
            evidence=evidence,
            result=result,
            heatmaps=heatmaps,
        )

    def _predict_probabilities(
        self,
        scene: StandardSceneExport,
        inputs: AlignmentLineInputBatch,
    ) -> _LineInferenceBatch:
        del scene
        return _LineInferenceBatch(
            inputs=inputs,
            probabilities={
                view.camera.camera_id: self._detector.predict_probability(
                    view.image_rgb
                )
                for view in inputs.views
            },
        )


class ProductionAlignmentEvidenceSource(MeasuredAlignmentEvidenceSource):
    """Public constructor that always uses the configured trained line detector."""

    def __init__(
        self,
        settings: AlignmentEvidenceSettings,
        resolver: PathResolver,
        policy: AlignmentAcceptancePolicy,
        *,
        input_source: AlignmentLineInputSource,
    ) -> None:
        camera_prefix_count_text = os.environ.get(
            _HOLDOUT_CAMERA_PREFIX_COUNT_OVERRIDE_ENV
        )
        holdout_camera_prefix_count: int | None = None
        if camera_prefix_count_text is not None:
            try:
                holdout_camera_prefix_count = int(camera_prefix_count_text)
            except ValueError as error:
                raise ValueError(
                    f"{_HOLDOUT_CAMERA_PREFIX_COUNT_OVERRIDE_ENV} must be an integer."
                ) from error
            if not (settings.camera_prefix_count <= holdout_camera_prefix_count <= 96):
                raise ValueError(
                    f"{_HOLDOUT_CAMERA_PREFIX_COUNT_OVERRIDE_ENV} must lie between "
                    f"{settings.camera_prefix_count} and 96."
                )
        super().__init__(
            settings,
            ProductionCourtLineDetector(
                settings.line_model, resolver, seed=settings.seed
            ),
            policy,
            holdout_camera_prefix_count=holdout_camera_prefix_count,
            input_source=input_source,
        )
        self._cached_scene_key: tuple[str, Path] | None = None
        self._cached_evaluation: EvaluatedAlignment | None = None

    def preflight(self, scene: StandardSceneExport) -> None:
        """Measure complete evidence so invalidation cannot conceal an evidence failure."""
        key = (scene.scene_id, scene.scene_path)
        if self._cached_scene_key == key and self._cached_evaluation is not None:
            return
        super().preflight(scene)
        evaluation = self._collect_after_preflight(scene)
        self._cached_scene_key = key
        self._cached_evaluation = evaluation

    def collect_evaluated(self, scene: StandardSceneExport) -> EvaluatedAlignment:
        """Return the one evaluation proven during preflight."""
        key = (scene.scene_id, scene.scene_path)
        if self._cached_scene_key != key or self._cached_evaluation is None:
            self.preflight(scene)
        evaluation = self._cached_evaluation
        if evaluation is None:
            raise RuntimeError(
                "Production alignment preflight did not retain an evaluation."
            )
        return evaluation

    def collect(self, scene: StandardSceneExport) -> AlignmentEvidence:
        """Return evidence proven during preflight, measuring if called standalone."""
        return self.collect_evaluated(scene).evidence

    def _predict_probabilities(
        self,
        scene: StandardSceneExport,
        inputs: AlignmentLineInputBatch,
    ) -> _LineInferenceBatch:
        """Persist raw detector outputs outside the alignment transaction."""
        raw = load_or_predict_line_probabilities(
            scene=scene,
            inputs=inputs,
            detector_identity=self._detector.inference_cache_identity(),
            predict_probability=self._detector.predict_probability,
        )
        if not isinstance(raw, dict):
            raise TypeError("Court-line probability cache must return a dictionary.")
        result: dict[str, NDArray[np.float32]] = {}
        for camera_id, probability in raw.items():
            if not isinstance(camera_id, str) or not isinstance(
                probability, np.ndarray
            ):
                raise TypeError(
                    "Court-line probability cache entries must be string/array pairs."
                )
            result[camera_id] = probability
        return _LineInferenceBatch(inputs=inputs, probabilities=result)


def create_production_alignment_handler(
    *,
    settings: AlignmentEvidenceSettings,
    policy: AlignmentAcceptancePolicy,
    resolver: PathResolver,
    input_source: AlignmentLineInputSource,
) -> AlignmentStageHandler:
    """Bind the executable measured evidence source into the canonical stage."""
    return AlignmentStageHandler(
        evidence_source=ProductionAlignmentEvidenceSource(
            settings,
            resolver,
            policy,
            input_source=input_source,
        ),
        policy=policy,
    )


def _plain_mapping(value: Mapping[object, object]) -> dict[str, Any]:
    return {str(key): _plain_value(item) for key, item in value.items()}


def _plain_value(value: object) -> Any:
    if isinstance(value, Mapping):
        return _plain_mapping(value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_plain_value(item) for item in value]
    return value


__all__ = [
    "MeasuredAlignmentEvidenceSource",
    "ProductionAlignmentEvidenceSource",
    "create_production_alignment_handler",
]
