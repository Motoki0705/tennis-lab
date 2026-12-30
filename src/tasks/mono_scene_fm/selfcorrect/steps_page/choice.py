"""Which of the views that E035.md registered go on the page. Written before the scores.

``tables`` lists five views for each main error and set: the three with the largest
error, the one in the middle and the one with the smallest. The page has room for fewer.
It leaves out the second and the third largest, and takes ``COUNT`` views of each set in
the ``ORDER`` below. Half of the nine places would show one error only, so the first six
give every role twice and every error twice. A view that has a place already is skipped,
and the next place is taken.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ...allmatch.tables import file_of
from ...features.inputs import Row

BAD, MIDDLE, GOOD = "bad", "middle", "good"
ROLES = (BAD, MIDDLE, GOOD)
ORDER = (
    ("ball_m", BAD),
    ("pelvis_m", MIDDLE),
    ("mpjpe_mm", GOOD),
    ("pelvis_m", BAD),
    ("mpjpe_mm", MIDDLE),
    ("ball_m", GOOD),
    ("mpjpe_mm", BAD),
    ("ball_m", MIDDLE),
    ("pelvis_m", GOOD),
)
COUNT = 6


def rank_of(role: str, of: int) -> int:
    """Ranks count from the largest error, as in ``tables.to_show``."""
    return {BAD: 1, MIDDLE: of // 2 + 1, GOOD: of}[role]


def chosen(shown: Mapping[str, Sequence[Row]], count: int = COUNT) -> dict[str, Row]:
    """By file name the place of each view, and every reason why ``tables`` lists it.

    The views come in the order of the roles, the largest errors first.
    """
    places: dict[str, tuple[str, str]] = {}
    for metric, role in ORDER:
        views = {view["rank"]: view for view in shown[metric]}
        if not views or len(places) == count:
            continue
        of = next(iter(views.values()))["of"]
        places.setdefault(file_of(views[rank_of(role, of)]), (metric, role))
    result: dict[str, Row] = {}
    for file, (metric, role) in sorted(
        places.items(), key=lambda item: ROLES.index(item[1][1])
    ):
        reasons = [
            dict(metric=name, **{k: view[k] for k in ("rank", "of", "error", "times")})
            for name, views in shown.items()
            for view in views
            if file_of(view) == file
        ]
        result[file] = dict(metric=metric, role=role, reasons=reasons)
    return result
