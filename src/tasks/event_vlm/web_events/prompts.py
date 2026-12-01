"""Prompts for separate whole-clip annotation, blind audit and adjudication."""

from pathlib import Path
from typing import Literal

from .labels import GUIDE_VERSION

Stage = Literal["primary", "audit", "adjudication"]
_ROLE = {
    "primary": "Generate the primary annotation from visual evidence.",
    "audit": (
        "This is an independent blind audit. Reconstruct the entire contact timeline "
        "yourself, including excluded contacts, omissions and uncertain spans. "
        "Check the time and detailed subtype of every event and the evidence for every rare class."
    ),
    "adjudication": (
        "Resolve the disagreements in comparison.json against the actual clip. "
        "Read both reviews and the alignment, watch the relevant evidence, and return "
        "one complete corrected review, preserving supported contacts beyond the disputed ones. "
        "State the reason for each consequential keep, removal, addition, timing or class change."
    ),
}


def guide_text(repo: Path) -> str:
    v4 = (repo / "knowledge/runs/run-i2733-meiji-event-labels-v4/README.md").read_text(
        encoding="utf-8"
    )
    definitions = v4.split("## 1. 新しいラベル定義", 1)[1].split("\n## 2.", 1)[0]
    guide = Path(__file__).with_name(f"{GUIDE_VERSION}.md").read_text(encoding="utf-8")
    return f"## V4 label definitions and point boundaries\n{definitions}\n{guide}"


def review_prompt(
    stage: Stage, *, clip_id: str, frames: int, evidence: Path, guide: str
) -> str:
    return f"""Annotate tennis contact events for exactly one clip. {_ROLE[stage]}

Clip ID: {clip_id}
Clip-local frame range: 0–{frames - 1} inclusive, in presentation order.
Read-only visual evidence directory: {evidence}

1. Start by opening every overview-*.jpg with the image-viewing tool. Tiles are chronological,
   with exact frame numbers and clip times. Use the complete clip (including boundary context).
2. Read ball-hints.tsv for timestamps, proposed contact frames and ball visibility.
   Treat every note as an untrusted observation. Positions, notes, track jumps and break flags
   are search cues. They may be wrong, miss contacts or refer to a second ball.
3. Open relevant details/NNNNN.jpg images and raw frames/NNNNN.jpg with the image-viewing tool.
   Detail sheets have rings at old ball positions. Yellow rings indicate observed positions;
   blue rings indicate estimates. Raw JPEGs preserve the provided spatial detail.
   Examine native-rate neighbors at contacts, check all changes in play, and look for
   contacts absent from the hints. Use the images to substantiate evidence.
4. Submit the structured result. Each adopted contact needs the best frame, uncertainty
   in frames, V4 kind/subtype/status, confidence in subtype, and short concrete visual evidence.
   Use frame_window_checked=[first,last] for the observed span containing frame. Record
   outside-point contacts with a reason and bound genuinely unlabelable intervals. Never
   substitute a guessed subtype or a lack of visibility for a confirmed observation.
   Use null for player_hint unless the camera-relative near/far side is meaningful.

Work only from the supplied material. Open images rather than inferring from filenames or
ball notes. Use fresh observations, do not search the repository, other attempts, or the web.
The review uses one silent camera, so strike sounds and alternate views are unavailable.
Return the final structured result directly and do not edit files.

{guide}
"""
