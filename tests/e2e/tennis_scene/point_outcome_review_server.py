"""Serve the point outcome review for a disposable fixture match.

``point_outcome_review_browser.mjs`` starts this. The match is built from test
fixtures in a temporary directory, so a save can never reach a real match. The
fixture media are byte stubs, so each review video is a synthetic test pattern
with the frame size and count the real encoder would produce.

``serve_review`` prints the URL on stderr. After a successful save this prints
the saved round as one JSON line on stdout, and the temporary match is removed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from src.tennis_scene import point_outcome_review as review
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.point_outcome_review.server import serve_review
from src.tennis_scene.point_outcomes import read_match_point_outcomes
from tests.support.tennis_scene.analytics_identity import make_reviewable_match

FPS = 30.0
# clip_009: the far pair (B, +1) hits into the net. clip_012: the near pair
# (B, -1) passes an untouched return. clip_030 stays undetermined.
POINTS = {
    "clip_009": {
        "terminal_cause": "net_error", "undetermined_reason": None,
        "deciding_contact_event_id": "e006", "deciding_contact_side": 1,
        "terminal_event_id": "e007", "terminal_frame": 26, "terminal_time_s": 26 / FPS,
        "winner_side": -1, "winner_team": "A", "confidence": "high",
        "rationale": "cam0で返球がネットにかかる。 手動得点は A (-1Y)。 映像判定の得点側は -1Y。",
        "evidence": {"cameras": ["cam0"], "frames": [21, 26]},
    },
    "clip_012": {
        "terminal_cause": "unreturned", "cause_detail": "rally_untouched", "undetermined_reason": None,
        "deciding_contact_event_id": "e095", "deciding_contact_side": -1,
        "terminal_event_id": "e096", "terminal_frame": 23, "terminal_time_s": 23 / FPS,
        "winner_side": -1, "winner_team": "B", "confidence": "medium",
        "rationale": "cam0でバックハンドが相手コートに落ち、相手は触れない。 手動得点は B (-1Y)。",
        "evidence": {"cameras": ["cam0"], "frames": [18, 23]},
    },
}


def _synthetic_video(clip: ClipManifest, _layout: MatchLayout, start: int, stop: int, dst: Path) -> None:
    (width, height), _ = review.review_tiles(clip.camera_ids)
    rate = Fraction(clip.fps).limit_denominator(1001)
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi",
        "-i", f"testsrc2=size={width}x{height}:rate={rate}", "-frames:v", str(stop - start),
        "-pix_fmt", "yuv420p", "-g", str(review.REVIEW_KEYFRAME_INTERVAL), "-movflags", "+faststart", str(dst),
    ], check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="point-review-browser-") as temporary:
        layout = make_reviewable_match(Path(temporary), POINTS)
        outcome = read_match_point_outcomes(layout)
        review._review_video = _synthetic_video  # type: ignore[assignment]
        serve_review(layout, outcome, outcome.unreviewed_clips(), port=args.port)
        saved = read_match_point_outcomes(layout).review.rounds[-1]
        print(json.dumps(saved.model_dump(mode="json"), ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
