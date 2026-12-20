"""Japanese words the point review page shows for outcome and event codes.

Every code a review row can contain must have a word here. The checks below
fail at import when a vocabulary gains a code that the page cannot name.
"""

from __future__ import annotations

import re
from types import MappingProxyType
from typing import Any, get_args

from src.tennis_scene.analytics.ingest.annotation import SERVE_SUBTYPES
from src.tennis_scene.analytics.metrics import TerminalCause
from src.tennis_scene.analytics.point_outcome.ground_truth import UNRETURNED_DETAILS
from src.tennis_scene.ball_event_labels import EVENT_SUBTYPES_V4

CAUSE_LABELS = MappingProxyType({
    "net_error": "ネットミス",
    "out_long": "バックアウト",
    "out_wide": "サイドアウト",
    "out_both": "バック・サイドアウト",
    "double_fault": "ダブルフォルト",
    "unreturned": "返球なし",
    "other": "その他",
    "unknown": "判定できない",
})
UNRETURNED_DETAIL_LABELS = MappingProxyType({
    "serve_ace": "サービスエース",
    "rally_untouched": "ラリーで触れず",
})
# Codes for ``other`` that the point rules already produce.
OTHER_DETAIL_LABELS = MappingProxyType({
    "failed_to_clear_no_net": "ネットに届かず自分の側に落ちた",
})
# Full name, and the short word drawn on the timeline.
SUBTYPE_LABELS = MappingProxyType({
    "serve_overhead": ("オーバーハンドサーブ", "サーブ"),
    "serve_underhand": ("アンダーハンドサーブ", "サーブ"),
    "groundstroke_forehand": ("フォアハンド", "フォア"),
    "groundstroke_backhand": ("バックハンド", "バック"),
    "volley_forehand": ("フォアボレー", "ボレー"),
    "volley_backhand": ("バックボレー", "ボレー"),
    "volley_center": ("ボレー", "ボレー"),
    "smash": ("スマッシュ", "スマッシュ"),
    "service_let": ("サービスのネット（レット）", "レット"),
    "net_in": ("ネットイン", "ネット"),
    "net_fault": ("ネットにかかった", "ネット"),
    "bounce": ("バウンド", "バウンド"),
    "unknown": ("種類不明の出来事", "不明"),
})

if set(CAUSE_LABELS) != set(get_args(TerminalCause)):
    raise RuntimeError("The point review page must name every terminal cause")
if tuple(UNRETURNED_DETAIL_LABELS) != UNRETURNED_DETAILS:
    raise RuntimeError("The point review page must name every unreturned detail")
if set(SUBTYPE_LABELS) != set(EVENT_SUBTYPES_V4) or not set(SERVE_SUBTYPES) <= set(EVENT_SUBTYPES_V4):
    raise RuntimeError("The point review page must name every event subtype")

_SCORE_NOTE = re.compile(
    r"\s*手動得点は ([AB]) \(([+-]1)Y\)。(?:\s*映像判定の得点側は ([+-]1)Y。)?\s*$"
)
_FRAME_REFERENCE = re.compile(r"(?<![0-9A-Za-z_])f([0-9]+)(?![0-9A-Za-z_])")


def page_labels() -> dict[str, Any]:
    return {
        "causes": dict(CAUSE_LABELS),
        "unreturned_details": dict(UNRETURNED_DETAIL_LABELS),
        "other_details": dict(OTHER_DETAIL_LABELS),
        "subtypes": {code: list(names) for code, names in SUBTYPE_LABELS.items()},
        "serve_subtypes": list(SERVE_SUBTYPES),
    }


def explain_rationale(text: str, fps: float) -> dict[str, Any]:
    """Split the AI explanation into its observation and the appended score check.

    The draft builder appends ``手動得点は A (+1Y)。 映像判定の得点側は +1Y。``.
    That suffix is returned as values so the page can name pairs instead of
    court axes. Frame references such as ``f833`` become clip seconds. Text
    without the exact suffix is kept whole, with ``score`` set to ``None``.
    """
    observation, score = text, None
    if (found := _SCORE_NOTE.search(text)) is not None:
        observation = text[: found.start()]
        score = {
            "manual_team": found[1],
            "manual_side": int(found[2]),
            "visual_side": None if found[3] is None else int(found[3]),
        }
    observation = _FRAME_REFERENCE.sub(
        lambda frame: f"{int(frame[1]) / fps:.2f}秒", observation
    ).strip()
    return {"observation": observation, "score": score}
