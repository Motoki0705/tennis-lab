"""Names and versions shared by analytics storage and the Web contract."""

from typing import Final, Literal

PositionPhase = Literal["serve_contact", "shot_contact", "point_end"]
PositionOutcome = Literal["won", "lost"]
PositionZone = Literal[
    "net_to_service_line", "service_line_to_baseline", "behind_baseline"
]
# The observation exposed by /positions is independent of the extraction
# generation, which also pins the private estimation support.
POSITION_OBSERVATION_VERSION = "player_position.v1"
POSITION_VERSION = "player_position.v3"
ZONE_VERSION = "player_position_zone.v1"
COORDINATE_SYSTEM: Final = "court_pair_a_negative_y"
POSITION_TABLE = "player_position_samples"
POSITION_METRIC = "position.zone_share"
