"""Evidence-independent camera prefix, fit/holdout ownership and observability."""

from __future__ import annotations

import heapq
from collections.abc import Mapping
from dataclasses import dataclass

from src.synthetic_data_generation.alignment.contracts import (
    CameraEvidencePartition,
    CameraExclusionReason,
    ExcludedCameraDiagnostics,
)
from src.synthetic_data_generation.alignment.line_projection import (
    _ProjectedLineEvidence,
)
from src.synthetic_data_generation.alignment.settings import AlignmentEvidenceSettings
from src.synthetic_data_generation.scene_contract import SceneCamera


@dataclass(frozen=True, slots=True)
class _FixedCameraSelection:
    """One evidence-independent nested-uniform prefix."""

    ordered_cameras: tuple[SceneCamera, ...]


@dataclass(frozen=True, slots=True)
class _ObservableCameraSelection:
    """Measured retained/excluded cameras without evidence-driven replacement."""

    fit: tuple[SceneCamera, ...]
    holdout: tuple[SceneCamera, ...]
    exclusions: tuple[ExcludedCameraDiagnostics, ...]


def _select_cameras(
    cameras: tuple[SceneCamera, ...],
    *,
    maximum: int,
) -> tuple[SceneCamera, ...]:
    ordered = tuple(
        sorted(cameras, key=lambda item: (item.source_frame_index, item.camera_id))
    )
    if not ordered:
        raise ValueError("NHT scene has no public cameras for alignment evidence.")
    if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 1:
        raise TypeError("maximum must be a positive integer.")
    selection_order = _farthest_gap_indices(len(ordered))
    return tuple(ordered[index] for index in selection_order[:maximum])


def _fixed_camera_selection(
    cameras: tuple[SceneCamera, ...],
    *,
    settings: AlignmentEvidenceSettings,
    camera_prefix_count: int | None = None,
) -> _FixedCameraSelection:
    """Build exactly one evidence-independent nested-uniform prefix."""
    requested = (
        settings.camera_prefix_count
        if camera_prefix_count is None
        else camera_prefix_count
    )
    if (
        isinstance(requested, bool)
        or not isinstance(requested, int)
        or requested < settings.camera_prefix_count
    ):
        raise ValueError(
            "camera_prefix_count must be at least the configured fit prefix count."
        )
    if len(cameras) < requested:
        raise ValueError(
            "NHT scene has too few cameras for fixed alignment selection: "
            f"{len(cameras)} < {requested}."
        )
    return _FixedCameraSelection(
        ordered_cameras=_select_cameras(cameras, maximum=requested),
    )


def _farthest_gap_indices(total: int) -> tuple[int, ...]:
    """Return a nested uniform order by deterministic temporal gap bisection."""
    if isinstance(total, bool) or not isinstance(total, int) or total < 1:
        raise TypeError("total must be a positive integer.")
    if total == 1:
        return (0,)
    result = [0, total - 1]
    intervals: list[tuple[int, int, int]] = [(-(total - 1), 0, total - 1)]
    while intervals:
        _negative_width, lower, upper = heapq.heappop(intervals)
        midpoint = (lower + upper) // 2
        if midpoint == lower:
            continue
        result.append(midpoint)
        if midpoint - lower > 1:
            heapq.heappush(
                intervals,
                (-(midpoint - lower), lower, midpoint),
            )
        if upper - midpoint > 1:
            heapq.heappush(
                intervals,
                (-(upper - midpoint), midpoint, upper),
            )
    if len(result) != total or len(set(result)) != total:
        raise RuntimeError("Farthest-gap camera ordering lost an index.")
    return tuple(result)


def _partition_cameras(
    cameras: tuple[SceneCamera, ...],
    *,
    settings: AlignmentEvidenceSettings,
) -> tuple[tuple[SceneCamera, ...], tuple[SceneCamera, ...]]:
    unit = settings.minimum_fit_cameras + settings.minimum_holdout_cameras
    if len(cameras) != settings.camera_prefix_count:
        raise ValueError(
            "Fixed alignment partition requires the exact selected camera count: "
            f"{len(cameras)} != {settings.camera_prefix_count}."
        )
    holdout_slots = set(_even_indices(unit, settings.minimum_holdout_cameras))
    holdout_indices = {
        index for index in range(len(cameras)) if index % unit in holdout_slots
    }
    fit = tuple(
        camera for index, camera in enumerate(cameras) if index not in holdout_indices
    )
    holdout = tuple(
        camera for index, camera in enumerate(cameras) if index in holdout_indices
    )
    unit_count = len(cameras) // unit
    if (len(fit), len(holdout)) != (
        unit_count * settings.minimum_fit_cameras,
        unit_count * settings.minimum_holdout_cameras,
    ):
        raise ValueError(
            "Deterministic camera partitioning violated fixed-unit ownership."
        )
    return fit, holdout


def _partition_cameras_with_holdout_tail(
    cameras: tuple[SceneCamera, ...],
    *,
    settings: AlignmentEvidenceSettings,
) -> tuple[tuple[SceneCamera, ...], tuple[SceneCamera, ...]]:
    """Keep the configured fit prefix immutable and assign its tail to holdout."""
    if len(cameras) < settings.camera_prefix_count:
        raise ValueError(
            "Holdout-expanded alignment selection is shorter than its fit prefix: "
            f"{len(cameras)} < {settings.camera_prefix_count}."
        )
    fixed_prefix = cameras[: settings.camera_prefix_count]
    fit, holdout = _partition_cameras(fixed_prefix, settings=settings)
    return fit, (*holdout, *cameras[settings.camera_prefix_count :])


def _retain_observable_cameras(
    fit_cameras: tuple[SceneCamera, ...],
    holdout_cameras: tuple[SceneCamera, ...],
    *,
    projected_by_camera: Mapping[str, _ProjectedLineEvidence],
    settings: AlignmentEvidenceSettings,
) -> tuple[
    tuple[SceneCamera, ...],
    tuple[SceneCamera, ...],
    tuple[ExcludedCameraDiagnostics, ...],
]:
    """Exclude unobservable cameras without repartitioning or replacement."""
    observable = _classify_observable_cameras(
        fit_cameras,
        holdout_cameras,
        projected_by_camera=projected_by_camera,
        settings=settings,
    )
    _require_observable_camera_minima(observable, settings=settings)
    return observable.fit, observable.holdout, observable.exclusions


def _classify_observable_cameras(
    fit_cameras: tuple[SceneCamera, ...],
    holdout_cameras: tuple[SceneCamera, ...],
    *,
    projected_by_camera: Mapping[str, _ProjectedLineEvidence],
    settings: AlignmentEvidenceSettings,
) -> _ObservableCameraSelection:
    """Classify every immutable assignment without enforcing aggregate minima."""
    minimum_points = settings.projection.minimum_projected_points_per_camera
    retained: dict[CameraEvidencePartition, list[SceneCamera]] = {
        CameraEvidencePartition.FIT: [],
        CameraEvidencePartition.HOLDOUT: [],
    }
    exclusions: list[ExcludedCameraDiagnostics] = []
    for partition, cameras in (
        (CameraEvidencePartition.FIT, fit_cameras),
        (CameraEvidencePartition.HOLDOUT, holdout_cameras),
    ):
        for camera in cameras:
            if camera.camera_id not in projected_by_camera:
                raise ValueError(
                    "Selected camera is missing measured projection evidence: "
                    f"{camera.camera_id!r}."
                )
            projected = projected_by_camera[camera.camera_id]
            projected_count = len(projected.points_nht_scene)
            if projected_count >= minimum_points:
                retained[partition].append(camera)
                continue
            exclusions.append(
                ExcludedCameraDiagnostics(
                    camera_id=camera.camera_id,
                    original_partition=partition,
                    selected_line_pixel_count=projected.selected_line_pixel_count,
                    projected_line_point_count=projected_count,
                    reason=(
                        CameraExclusionReason.NO_DETECTED_LINE_PIXELS
                        if projected.selected_line_pixel_count == 0
                        else CameraExclusionReason.INSUFFICIENT_PROJECTED_POINTS
                    ),
                )
            )
    return _ObservableCameraSelection(
        fit=tuple(retained[CameraEvidencePartition.FIT]),
        holdout=tuple(retained[CameraEvidencePartition.HOLDOUT]),
        exclusions=tuple(exclusions),
    )


def _require_observable_camera_minima(
    observable: _ObservableCameraSelection,
    *,
    settings: AlignmentEvidenceSettings,
) -> None:
    """Fail explicitly when exclusions make either immutable aggregate too small."""
    if (
        len(observable.fit) < settings.minimum_fit_cameras
        or len(observable.holdout) < settings.minimum_holdout_cameras
    ):
        rendered = ";".join(
            (
                f"{item.camera_id}({item.original_partition.value},"
                f"selected={item.selected_line_pixel_count},"
                f"projected={item.projected_line_point_count},"
                f"reason={item.reason.value})"
            )
            for item in observable.exclusions
        )
        raise ValueError(
            "Observable alignment camera aggregate is below configured minima: "
            f"fit={len(observable.fit)}/{settings.minimum_fit_cameras},"
            f"holdout={len(observable.holdout)}/{settings.minimum_holdout_cameras};"
            f"exclusions=[{rendered}]."
        )


def _even_indices(total: int, count: int) -> tuple[int, ...]:
    if count < 1 or count > total:
        raise ValueError("Even-index selection requires 1 <= count <= total.")
    return tuple((2 * index + 1) * total // (2 * count) for index in range(count))
