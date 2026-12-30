"""Count what is recorded about the contacts, and which clips lack a look at the video."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.io import save_json

from ..allmatch.inputs import AllMatchInputs
from ..features.inputs import Row
from .sources import FPS, KINDS, ClipRecord, RecordedContacts


def counted(record: ClipRecord) -> Row:
    """One clip. ``hidden`` is the time in play that the annotator could not judge."""
    inside = record.inside()
    kinds = Counter(c.kind for c in inside)
    shots = [c for c in inside if c.kind == "shot"]
    frames = {f for a, b in record.play for f in range(a, b + 1)}
    hidden = {f for a, b in record.unlabelable for f in range(a, b + 1)} & frames
    return dict(
        clip=record.clip,
        match=record.match,
        split=record.split,
        source=record.source,
        doubles=record.players_per_side == 2,
        plays=len(record.play),
        seconds=record.frames / FPS,
        play_seconds=len(frames) / FPS,
        hidden_seconds=len(hidden) / FPS,
        **{kind: kinds[kind] for kind in KINDS},
        doubtful=sum(not c.certain for c in inside),
        # More than two frames as filmed are more than one frame of the model.
        coarse=sum(c.half_width is None or c.half_width > 2 for c in inside),
        beyond_play=sum(c.in_play for c in record.contacts) - len(inside),
        side_known=sum(c.side is not None for c in shots),
        stroke_known=sum(c.subtype is not None for c in shots),
    )


def table(records: Sequence[ClipRecord]) -> pd.DataFrame:
    return pd.DataFrame([counted(r) for r in records])


def summary(clips: pd.DataFrame) -> pd.DataFrame:
    groups = clips.groupby(["split", "match", "source", "doubles"])
    return pd.concat(
        [groups.size().rename("clips"), groups.sum(numeric_only=True)], axis=1
    ).reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True, help="inputs-lock.json")
    parser.add_argument("--match001", type=Path, required=True, help="ball_events")
    parser.add_argument("--imports", type=Path, required=True, help="match_NNN/*.json")
    parser.add_argument("--output", type=Path, required=True, help="a new directory")
    args = parser.parse_args()
    lock = FileRef(args.lock, file_sha256(args.lock))
    source = RecordedContacts(
        AllMatchInputs(args.inputs), lock, args.match001, args.imports
    )
    clips = table(source.all())
    args.output.mkdir(parents=True)
    clips.to_csv(args.output / "clips.csv", index=False, float_format="%.3f")
    summary(clips).to_csv(args.output / "matches.csv", index=False, float_format="%.1f")
    save_json(
        dict(
            inputs_sha256=source.inputs.manifest_sha,
            lock_sha256=lock.sha256,
            pins=source.pins,
        ),
        args.output / "manifest.json",
    )
    print(summary(clips).to_string(index=False, float_format="%.1f"))


if __name__ == "__main__":
    main()
