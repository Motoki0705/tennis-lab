"""The numbers of the page: those that the study has aggregated, and no others.

``steps.json`` has for every measure 17 values, one for the estimate of each step and the
last one for the scene itself. The page gets the means of both sets and the values of the
views that it shows. Nothing is computed here. A value of another shape stops the build,
and a measure that the page has a place for but the file does not is named on the page.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from src.tennis_scene.analytics.ingest.input_files import json_object

from ...evaluation.metrics import PRIMARY, Metrics
from ...features.inputs import Row

MAIN, GEOMETRY, HALFWAY = "main", "geometry", "halfway"
GENERATIONS = (MAIN, GEOMETRY, HALFWAY)
DIFFERENCE = f"{MAIN} minus {GEOMETRY}"
# The places of the page. Everything else in the file stands below them.
PLACES: dict[str, tuple[str, ...]] = dict(
    errors=PRIMARY,
    projected=("ball_px", "pelvis_px", "smpl22_px"),
    moves=(
        *("move_ball_m", "gain_ball_m", "cosine_ball"),
        *("move_pelvis_m", "gain_pelvis_m", "cosine_pelvis"),
        *("move_pose_mm", "gain_pose_mm"),
    ),
    natural=(
        *("motion_mps2", "acceleration_mps2"),
        *("change_kept/shot", "change_kept/bounce"),
        *("smpl22_accel_mm", "shake_px"),
    ),
)


def of_teacher(own: Row, what: str) -> Row:
    """One number for each measure that the teacher has."""
    wrong = [k for k, v in own.items() if not isinstance(v, (int, float, type(None)))]
    if wrong:
        raise ValueError(f"{what}: expected one number of the teacher for {wrong}")
    return own


def rounded(
    values: Sequence[float | None], length: int, what: str
) -> list[float | None]:
    if len(values) != length:
        raise ValueError(f"{what}: {len(values)} values, and not {length}")
    return [None if v is None else float(f"{v:.6g}") for v in values]


class Numbers:
    def __init__(self, path: Path, steps: int, drawn: Iterable[int]):
        """``drawn`` are the steps whose estimates the registered sampler has drawn."""
        self.file: Row = json_object(path.read_bytes(), "steps")
        self.length = steps + 1
        self.metrics: dict[str, Row] = self.file["metrics"]
        if self.file["s"] != [i / steps for i in range(self.length)]:
            raise ValueError(f"{path}: other steps")
        read = [i in set(drawn) for i in range(self.length)]
        for name, own in self.file["generations"].items():
            expected = [False] * self.length if name == GEOMETRY else read
            if name not in GENERATIONS or own["reads_drawing"] != expected:
                raise ValueError(f"{path}: {name} is another generation")
        if not set(PRIMARY) <= self.metrics.keys():
            raise ValueError(f"{path}: expected {', '.join(PRIMARY)}")
        for key, metric in self.metrics.items():
            if (
                not {"title", "unit", "digits", "better", "of"} <= metric.keys()
                or metric["better"] not in ("low", "high", "one", None)
                or metric["of"] not in ("estimate", "move")
            ):
                raise ValueError(f"{path}: {key} is not described as expected")
        # The first step, against the same one of the job behind the tables.
        self.first: Row = self.file.get("checks", {}).get("one_step", {})
        if type(self.first.get("same_bits")) is not bool or (
            self.first.get("largest", {}).keys() != set(PRIMARY)
        ):
            raise ValueError(f"{path}: does not say how close the two jobs are")

    @property
    def missing(self) -> list[str]:
        places = [key for own in PLACES.values() for key in own]
        return [key for key in places if key not in self.metrics]

    def require_all(
        self, generations: Iterable[str], scored: Mapping[str, Sequence[Row]]
    ) -> None:
        """Every generation in every view of both sets."""
        wanted = {r["file"]: part for part, rows in scored.items() for r in rows}
        views = self.file["views"]
        if {file: own["set"] for file, own in views.items()} != wanted:
            raise ValueError(f"Expected the numbers of {len(wanted)} views")
        if {k: own["views"] for k, own in self.file["sets"].items()} != {
            part: len(rows) for part, rows in scored.items()
        }:
            raise ValueError("Expected the means over all views of both sets")
        for key in generations:
            if any(key not in own["scores"] for own in views.values()):
                raise ValueError(f"The numbers of {key} are not there")

    def errors(self, file: str, generation: str) -> list[Metrics]:
        """The main errors of a view, for every step and the end."""
        scores = self.file["views"][file]["scores"][generation]
        found = {k: rounded(scores[k], self.length, f"{file}, {k}") for k in PRIMARY}
        return [{k: v[i] for k, v in found.items()} for i in range(self.length)]

    def end(self, part: str) -> Metrics:
        """The means of the registered generation at the end."""
        scores = self.file["sets"][part]["scores"][MAIN]
        return {k: scores[k]["mean"][-1] for k in PRIMARY}

    def of_page(self, generations: Sequence[str], files: Mapping[str, str]) -> Row:
        """``files`` are the shown views, by their short names on the page."""

        def row(own: Row, what: str) -> Row:
            unknown = own.keys() - self.metrics.keys()
            if unknown:
                raise ValueError(f"{what}: {sorted(unknown)} without a title")
            return {
                key: rounded(x, self.length, f"{what}, {key}")
                if isinstance(x, list)
                else {
                    k: rounded(v, self.length, f"{what}, {key}") for k, v in x.items()
                }
                for key, x in own.items()
            }

        sets = {}
        for part, own in self.file["sets"].items():
            sets[part] = dict(
                views=own["views"],
                clips=own["clips"],
                teacher=of_teacher(own["teacher"], part),
                scores={k: row(own["scores"][k], f"{part}, {k}") for k in generations},
                difference=row(own["differences"][DIFFERENCE], f"{part}, {DIFFERENCE}"),
            )
        views = {}
        for short, file in files.items():
            own = self.file["views"][file]
            views[short] = dict(
                teacher=of_teacher(own["teacher"], file),
                scores={k: row(own["scores"][k], f"{file}, {k}") for k in generations},
            )
        # The page has one word for a step.
        labels = {
            k: self.file["generations"][k]["label"].replace("歩", "ステップ")
            for k in generations
        }
        return dict(
            labels=labels,
            metrics=self.metrics,
            places=PLACES,
            missing=self.missing,
            first={k: self.first[k] for k in ("same_bits", "largest")},
            sets=sets,
            views=views,
        )
