"""Versioned competition rules shared by scoring and point observations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Sport = Literal["soft_tennis", "tennis"]
Discipline = Literal["singles", "doubles"]
MatchFormat = Literal["game_match", "set_match"]
PointScoring = Literal["advantage", "no_ad"]
SetScoring = Literal["tie_break", "advantage"]
FinalSet = Literal[
    "tie_break",
    "advantage",
    "final_set_tie_break_10",
    "match_tie_break_7",
    "match_tie_break",
]

JSTA_HANDBOOK = (
    "https://saga-sta.com/wp-content/uploads/2022/04/"
    "%EF%BD%BF%EF%BE%8C%EF%BE%84%EF%BE%83%EF%BE%86%EF%BD%BD%EF%BE%8A%EF%BE%9D"
    "%EF%BE%84%EF%BE%9E%EF%BE%8C%EF%BE%9E%EF%BD%AF%EF%BD%B821"
    "%E6%94%B9%E8%A8%8222%E4%BF%AE%E6%AD%A3%E4%BD%90%E8%B3%80%E7%9C%8C%E7%89%88.pdf"
)
ITF_RULES = "https://www.itftennis.com/media/7221/2026-rules-of-tennis-english.pdf"
STANDARD_SERVICE_ATTEMPTS = 2


@dataclass(frozen=True, slots=True)
class EndChanges:
    """After odd completed games and at the given point intervals inside a break."""

    first_break_point: int
    break_interval: int

    def after_break_point(self, point_number: int) -> bool:
        return (point_number - self.first_break_point) % self.break_interval == 0


@dataclass(frozen=True, slots=True)
class RuleCitation:
    rule: str
    clause: str
    url: str


@dataclass(frozen=True, slots=True)
class RuleProfile:
    sport: Sport
    version: str
    service_attempts: int
    doubles_service: Literal["two_points_in_game", "one_game_in_set"]
    opening_break_service_points: Literal[1, 2]
    end_changes: EndChanges
    sources: tuple[RuleCitation, ...]


JSTA_2021 = RuleProfile(
    sport="soft_tennis",
    version="jsta-2021.v1",
    service_attempts=STANDARD_SERVICE_ATTEMPTS,
    doubles_service="two_points_in_game",
    opening_break_service_points=2,
    end_changes=EndChanges(2, 4),
    sources=(
        RuleCitation(
            "match_format, score", "Doubles Arts. 18–21", JSTA_HANDBOOK + "#page=10"
        ),
        RuleCitation(
            "discipline, singles service",
            "Singles Arts. 1, 4–5",
            JSTA_HANDBOOK + "#page=20",
        ),
        RuleCitation(
            "service courts, doubles service",
            "Doubles Arts. 25–26",
            JSTA_HANDBOOK + "#page=11",
        ),
        RuleCitation(
            "service faults and lets", "Doubles Arts. 27–29", JSTA_HANDBOOK + "#page=12"
        ),
        RuleCitation(
            "opening service and ends, changes",
            "Doubles Arts. 33–34",
            JSTA_HANDBOOK + "#page=13",
        ),
        RuleCitation("point replay", "Doubles Art. 38", JSTA_HANDBOOK + "#page=16"),
    ),
)
ITF_2026 = RuleProfile(
    sport="tennis",
    version="itf-2026.v1",
    service_attempts=STANDARD_SERVICE_ATTEMPTS,
    doubles_service="one_game_in_set",
    opening_break_service_points=1,
    end_changes=EndChanges(6, 6),
    sources=(
        RuleCitation(
            "game and tie-break score and service", "Rule 5", ITF_RULES + "#page=8"
        ),
        RuleCitation(
            "match format, sets, opening service and ends",
            "Rules 6–9",
            ITF_RULES + "#page=9",
        ),
        RuleCitation(
            "changes of ends and doubles order", "Rules 10, 14", ITF_RULES + "#page=10"
        ),
        RuleCitation(
            "service courts and faults", "Rules 17, 19", ITF_RULES + "#page=11"
        ),
        RuleCitation("second service and lets", "Rules 20–23", ITF_RULES + "#page=12"),
        RuleCitation(
            "loss of point on second fault", "Rule 24(a)", ITF_RULES + "#page=13"
        ),
        RuleCitation(
            "no-ad", "Appendix VI, Rule 5 alternative", ITF_RULES + "#page=29"
        ),
        RuleCitation(
            "deciding tie-break, alternative changes of ends, no-let",
            "Appendix VI §§3–5 and Rules 10, 22 alternatives",
            ITF_RULES + "#page=30",
        ),
        RuleCitation(
            "one match tie-break", "Appendix VIII, 10 and Under", ITF_RULES + "#page=35"
        ),
    ),
)
ITF_ALTERNATIVE_ENDS = EndChanges(1, 4)
_PROFILES = {profile.version: profile for profile in (JSTA_2021, ITF_2026)}


def rule_profile(version: str) -> RuleProfile:
    try:
        return _PROFILES[version]
    except KeyError as error:
        raise ValueError(f"Unknown competition rules version: {version!r}") from error


def standard_rule_profile(sport: Sport) -> RuleProfile:
    """The fixed profile for score records written without a version."""
    if sport == "soft_tennis":
        return JSTA_2021
    if sport == "tennis":
        return ITF_2026
    raise ValueError(f"Unknown sport: {sport!r}")


@dataclass(frozen=True, slots=True)
class ScoringRules:
    profile: RuleProfile
    match_format: MatchFormat
    games_to_win: int
    sets_to_win: int | None
    point_scoring: PointScoring = "advantage"
    standard_set: SetScoring | None = None
    final_set: FinalSet | None = None
    match_tie_break_points: Literal[7, 10] | None = None
    net_service_let: bool = True
    tie_break_end_changes: EndChanges | None = None

    def __post_init__(self) -> None:
        if rule_profile(self.profile.version) != self.profile:
            raise ValueError(
                "Competition rules differ from the registered profile version"
            )
        if self.match_format not in ("game_match", "set_match"):
            raise ValueError(f"Unknown match format: {self.match_format!r}")
        if type(self.games_to_win) is not int or self.games_to_win < 1:
            raise ValueError("必要なゲーム数は正の整数を指定してください。")
        if self.match_format == "set_match":
            if type(self.sets_to_win) is not int or self.sets_to_win not in (2, 3):
                raise ValueError(
                    "セットマッチは 2 または 3 セット先取を指定してください。"
                )
        elif self.sets_to_win is not None:
            raise ValueError("ゲームマッチには必要なセット数を指定できません。")
        if self.point_scoring not in ("advantage", "no_ad"):
            raise ValueError(f"Unknown point scoring: {self.point_scoring!r}")
        if type(self.net_service_let) is not bool:
            raise ValueError("net_service_let must be a boolean")
        if self.profile.sport == "soft_tennis":
            if self.games_to_win not in (2, 3, 4, 5):
                raise ValueError("JSTA matches require three, five, seven or nine games")
            if (
                self.point_scoring != "advantage"
                or not self.net_service_let
                or self.standard_set is not None
                or self.final_set is not None
                or self.match_tie_break_points is not None
                or self.tie_break_end_changes is not None
            ):
                raise ValueError(
                    "JSTA matches use advantage, a final game and JSTA service rules"
                )
        elif self.match_format == "game_match":
            if (
                self.games_to_win != 1
                or self.match_tie_break_points not in (7, 10)
                or self.standard_set is not None
                or self.final_set is not None
                or self.point_scoring != "advantage"
            ):
                raise ValueError(
                    "ITF Appendix VIII game matches require one 7- or 10-point tie-break"
                )
        elif (
            self.games_to_win != 6
            or self.standard_set not in ("tie_break", "advantage")
            or self.final_set
            not in (
                "tie_break",
                "advantage",
                "final_set_tie_break_10",
                "match_tie_break_7",
                "match_tie_break",
            )
            or self.match_tie_break_points is not None
        ):
            raise ValueError(
                "ITF set matches require six-game sets and an explicit final-set format"
            )
        if self.tie_break_end_changes not in (None, ITF_ALTERNATIVE_ENDS):
            raise ValueError(
                "Select the profile's change of ends or the ITF Appendix VI alternative"
            )

    @property
    def sport(self) -> Sport:
        return self.profile.sport

    @property
    def ends(self) -> EndChanges:
        return self.tie_break_end_changes or self.profile.end_changes

    @classmethod
    def soft_tennis(
        cls,
        match_games: int,
        *,
        best_of_sets: int | None = None,
        profile: RuleProfile = JSTA_2021,
    ) -> ScoringRules:
        if profile.sport != "soft_tennis":
            raise ValueError("Soft tennis requires a soft tennis rules profile")
        if type(match_games) is not int or match_games < 1 or not match_games % 2:
            raise ValueError("マッチのゲーム数は正の奇数を指定してください。")
        if best_of_sets is not None and (
            type(best_of_sets) is not int or best_of_sets not in (3, 5)
        ):
            raise ValueError("JSTA long matches require three or five sets")
        return cls(
            profile,
            "game_match" if best_of_sets is None else "set_match",
            (match_games + 1) // 2,
            (best_of_sets + 1) // 2 if best_of_sets is not None else None,
        )

    @classmethod
    def tennis(
        cls,
        best_of: int,
        no_ad: bool,
        final_set: FinalSet,
        *,
        standard_set: SetScoring = "tie_break",
        net_service_let: bool = True,
        tie_break_end_changes: EndChanges | None = None,
        profile: RuleProfile = ITF_2026,
    ) -> ScoringRules:
        if profile.sport != "tennis":
            raise ValueError("Tennis requires a tennis rules profile")
        if type(best_of) is not int or best_of not in (3, 5):
            raise ValueError("硬式のセット数は 3 または 5 を指定してください。")
        if type(no_ad) is not bool:
            raise ValueError("no_ad は真偽値を指定してください。")
        return cls(
            profile,
            "set_match",
            6,
            (best_of + 1) // 2,
            "no_ad" if no_ad else "advantage",
            standard_set,
            final_set,
            net_service_let=net_service_let,
            tie_break_end_changes=tie_break_end_changes,
        )
