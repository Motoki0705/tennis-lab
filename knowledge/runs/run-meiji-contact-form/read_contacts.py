"""Read the contacts with a resolved hitter, their fitted contact and the pose generation's player."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from sqlalchemy import create_engine, text

CONTACTS = """
SELECT json_agg(r) FROM (
  SELECT e.id, split_part(c.clip_id, '/', 2) AS clip, c.fps, e.frame, e.subtype,
         h.local_player_index AS slot, h.selected_landmark AS landmark, p.player_id AS player,
         jsonb_build_object('contact', g.quality_json -> 'contact') AS quality_json
  FROM ball_events e
  JOIN clips c ON c.id = e.clip_id
  JOIN shot_hitter_estimates h
    ON h.ball_event_id = e.id AND h.resolution_status = 'resolved' AND h.local_player_index IS NOT NULL
  JOIN shot_geometry_features g ON g.ball_event_id = e.id AND g.definition_version = 's4_geometry.v6'
  JOIN (SELECT DISTINCT ON (ball_event_id) ball_event_id, player_id
        FROM shot_pose_samples ORDER BY ball_event_id, id DESC) p ON p.ball_event_id = e.id
  WHERE e.kind = 'shot'
  ORDER BY e.id
) r
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with create_engine(os.environ["DATABASE_URL"]).connect() as connection:
        connection.execute(text("SET TRANSACTION READ ONLY"))
        contacts = connection.execute(text(CONTACTS)).scalar_one()
    args.output.write_text(json.dumps(contacts), encoding="utf-8")


if __name__ == "__main__":
    main()
