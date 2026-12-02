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
    overview = ", ".join(path.name for path in sorted(evidence.glob("overview-*.jpg")))
    detail = ", ".join(
        path.stem for path in sorted((evidence / "details").glob("*.jpg"))
    )
    if stage == "adjudication":
        inspection = """Read the comparison first. Batch the images around the disputed
events and boundaries. The unchanged, independently corroborated spans can be
carried forward. Refer back to an overview when a cut or point boundary is disputed."""
    else:
        inspection = """Open all overview sheets in one batch. Follow each point across
the complete clip and record the candidate contacts, including those absent from
the hints. Use the detail sheets and the nearest raw frames for contact timing,
subtype and point boundaries. Inspect all potential rare subtypes."""
    return f"""Annotate tennis contact events for exactly one clip. {_ROLE[stage]}

Clip ID: {clip_id}
Clip-local frame range: 0–{frames - 1} inclusive, in presentation order.
Read-only visual evidence directory: {evidence}

Overview sheets in chronological order: {overview}
Candidate detail sheets (details/NNNNN.jpg): {detail}
Full-resolution frames (frames/NNNNN.jpg) and the auxiliary ball-hints.tsv are available.

{inspection}
Each tile shows its frame and time. Yellow rings are previously observed ball
positions and blue rings are estimates. Treat positions, breaks and notes as
untrusted search cues. Inspect the relevant TSV rows only when they help resolve
ambiguity. Use visual evidence for the result.

Batch images in the same tool call, for example collect the named paths,
call tools.view_image for them with Promise.allSettled, and return each image in
order. Use up to four additional image batches after the first batch. Group
neighboring contacts and reserve the final batch for ambiguities. Use the
supplied views directly and do not render new mosaics, output base64 text, scan
tools or dependencies, or search the repository, other attempts or the web.
Use the saved uncertainty fields for timing that remains imprecise.

Return the complete structured result after this pass. Provide frame,
frame_uncertainty, V4 kind/subtype/status, confidence in subtype, short concrete
visual evidence, and frame_window_checked=[first,last] for every adopted contact.
Include observed outside-point contacts with reasons and bounded unlabelable
intervals. Use player_hint only for a shot with a visible near/far hitter, and
use null for all bounce, net and unknown contacts. The single camera is silent.
A shot with unsupported subtype belongs in a narrowly unlabelable span. Do not
edit files.

{guide}
"""
