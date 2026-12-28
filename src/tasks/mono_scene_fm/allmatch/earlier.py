"""The views that two older input versions already hold, for what was computed there.

Features and ball points of match_001 and of the first three-camera recordings name the
rows of their own inputs. They are used here only for the same video at the same frames
and times. The camera may differ: match_001 was calibrated again.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ..features.inputs import FilmedInputs, Row, VideoInputs
from ..generate_dataset.inputs import Arrays
from ..multiview.inputs import MeijiInputs

TIMES = ("frame", "pts", "patch_center_s", "num_frames")


class Found(NamedTuple):
    row: Row
    table: Arrays


def same_film(source: FilmedInputs, old: Row, row: Row, table: Arrays) -> Arrays:
    """The older table of ``row``, if it shows the same frames at the same times."""
    before = source.read(old)
    media = old.get("media_sha256") or source.video(old).sha256
    if (
        media != row["media_sha256"]
        or old["frames"] != row["frames"]
        or any(not np.array_equal(before[k], table[k]) for k in TIMES)
    ):
        raise ValueError(f"{row['file']}: the older version shows other pictures")
    return before


class Earlier:
    def __init__(self, match001: VideoInputs, meiji3: MeijiInputs):
        self.match001, self.meiji3 = match001, meiji3
        self.rows: dict[tuple[str, str], tuple[FilmedInputs, Row]] = {}
        for prefix, source in (("match_001-", match001), ("", meiji3)):
            for row in source.rows:
                self.rows[prefix + row["clip"], row["camera"]] = source, row

    def source(self, row: Row) -> FilmedInputs | None:
        """The older version with this view, or None: it was first read here."""
        found = self.rows.get((row["clip"], row["camera"]))
        return None if found is None else found[0]

    def find(self, row: Row, table: Arrays) -> Found:
        source, old = self.rows[row["clip"], row["camera"]]
        return Found(old, same_film(source, old, row, table))
