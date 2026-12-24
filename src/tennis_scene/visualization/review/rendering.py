"""Registry of component renderers and the drawing helpers they share."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np

from src.tennis_scene.pipeline.contracts import STANDARD_COMPONENTS
from src.utils.schema.court import HALF_DOUBLES_WIDTH, HALF_LENGTH

plt.switch_backend("Agg")

# Components of a match store that the standard recipe does not run, in production order.
MATCH_COMPONENTS = (
    "external_ball_positions", "external_ball_camera_geometry",
    "multiview_pose", "multiview_tracking", "multiview_scene_inputs",
)
COMPONENTS = (*STANDARD_COMPONENTS, *MATCH_COMPONENTS)

RenderResult = tuple[list[str], list[tuple[str, str]]]
Renderer = Callable[[Any, str, str, dict[str, Any]], RenderResult]
# component -> stored schema -> (understood versions, renderer)
RENDERERS: dict[str, dict[str, tuple[tuple[int, ...], Renderer]]] = {}

COLORS_MPL = ("#ed8151", "#4bb985", "#9b70d7", "#4c92d5")


def renders(component: str, schema: str, *versions: int) -> Callable[[Renderer], Renderer]:
    """Register the renderer of one component output schema and the versions it understands."""
    def register(function: Renderer) -> Renderer:
        if component not in COMPONENTS:
            raise ValueError(f"Renderer for an undeclared component: {component}")
        if not versions or schema in RENDERERS.get(component, {}):
            raise ValueError(f"Renderer needs versions and a schema of its own: {component} {schema}")
        RENDERERS.setdefault(component, {})[schema] = (versions, function)
        return function
    return register


def as_array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return cast(np.ndarray, value.detach().cpu().numpy())
    array: np.ndarray = np.asarray(value)
    return array


def count_true(mask: Any) -> int:
    return int(np.count_nonzero(as_array(mask)))


def save_plot(path: Path, draw: Callable[[Any], None], *, figsize: tuple[float, float] = (10, 5)) -> str:
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    try:
        draw(ax)
        fig.savefig(path, dpi=140)
    finally:
        plt.close(fig)
    return str(path.name)


def court_axes(ax: Any) -> None:
    width, length = HALF_DOUBLES_WIDTH, HALF_LENGTH
    ax.plot([-width, width, width, -width, -width], [-length, -length, length, length, -length], color="#596b72")
    ax.plot([-width, width], [0, 0], color="#596b72", linestyle="--")
    ax.set_xlim(-width - 5, width + 5)
    ax.set_ylim(-length - 5, length + 5)
    ax.set_aspect("equal")
    ax.set_xlabel("court x (m)")
    ax.set_ylabel("court y (m)")
    ax.grid(alpha=.15)


def ball_events(scene: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the ball events saved with a scene in frame order, as text for the page."""
    if scene.get("ball_event_kind") is None:
        return []
    names = scene["metadata"]["ball_events"]

    def column(name: str) -> np.ndarray | None:
        value = scene.get(name)
        return None if value is None else as_array(value)

    frames, kinds = as_array(scene["ball_event_frame"]), as_array(scene["ball_event_kind"])
    subtypes, statuses, sides = (column(f"ball_event_{name}") for name in ("subtype", "status", "side"))
    margins, scores = column("ball_event_frame_uncertainty"), column("ball_event_score")
    rows: list[dict[str, Any]] = []
    for index in np.argsort(frames, kind="stable"):
        kind = names["classes"][int(kinds[index])]
        parts = [kind]
        if subtypes is not None and (subtype := names["subtypes"][int(subtypes[index])]) not in (None, kind):
            parts.append(subtype)
        if sides is not None and sides[index]:
            parts.append(f"side {int(sides[index]):+d}")
        if statuses is not None:
            parts.append(names["statuses"][int(statuses[index])])
        if margins is not None and margins[index]:
            parts.append(f"±{int(margins[index])} frames")
        if scores is not None:
            parts.append(f"score {float(scores[index]):.2f}")
        rows.append({"frame": int(frames[index]), "kind": kind, "label": " · ".join(parts)})
    return rows
