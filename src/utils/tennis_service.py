"""Service attempts and replays after a fault or an adjudicated let."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

ServiceCall = Literal["in", "fault", "let", "net_in"]


@dataclass(frozen=True, slots=True)
class ServiceState:
    number: int = 1
    replay_index: int = 0
    in_play: bool = False

    def __post_init__(self) -> None:
        if (
            type(self.number) is not int
            or self.number < 1
            or type(self.replay_index) is not int
            or self.replay_index < 0
            or type(self.in_play) is not bool
        ):
            raise ValueError(
                "A service requires a positive attempt and non-negative replays"
            )

    def after_attempt(
        self, call: ServiceCall, *, attempts: int, net_service_let: bool
    ) -> ServiceState | None:
        """Apply one call. The last fault loses the point and returns None."""
        if self.in_play:
            raise ValueError("A new serve is illegal while the ball is in play")
        if self.number > attempts:
            raise ValueError("Service attempt exceeds the rule limit")
        if call == "let" or (call == "net_in" and net_service_let):
            return replace(self, replay_index=self.replay_index + 1)
        if call in ("in", "net_in"):
            return replace(self, in_play=True)
        if call == "fault":
            return ServiceState(self.number + 1) if self.number < attempts else None
        raise ValueError(f"Unknown service call: {call!r}")
