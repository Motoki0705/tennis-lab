"""One match's sources, rally boundaries and point scoring."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from src.tennis_scene.match_layout import (
    camera_filename,
    validate_clip_name,
    validate_match_id,
)
from src.utils.tennis_rules import ScoringRules, rule_profile, standard_rule_profile
from src.utils.tennis_scoring import (
    CountPair,
    ScoreCount,
    Side,
    require_side,
    server_at,
    validate_before,
)

IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

ScoreStatus = Literal["auto", "confirmed", "unknown", "not_point", "multiple_points"]
BeforeSource = Literal["chain", "anchor"]
ServerSource = Literal["auto", "manual"]


def _require_exact_keys(data: dict[str, Any], expected: set[str], *, name: str) -> None:
    if not isinstance(data, dict):
        raise ValueError(f"{name} must be an object")
    actual = set(data)
    if actual != expected:
        raise ValueError(
            f"{name} keys must be exactly {sorted(expected)}, got {sorted(actual)}"
        )


def _validate_identifier(value: str, *, field_name: str) -> str | None:
    if not value:
        return f"{field_name} must be non-empty"
    if IDENTIFIER_PATTERN.fullmatch(value) is None:
        return (
            f"{field_name} must start with an ASCII letter or digit and contain "
            f"only letters, digits, '.', '_' or '-', got {value!r}"
        )
    return None


def score_rules_from_dict(raw: object) -> ScoringRules:
    """Decode the scoring fields stored by Human Annotation and analytics."""
    if not isinstance(raw, dict):
        raise ValueError("match.rules must be an object")
    sport = raw.get("type")
    if sport == "soft_tennis":
        keys = {"type", "match_games"}
    elif sport == "tennis":
        keys = {"type", "best_of", "no_ad", "final_set"}
    else:
        raise ValueError(f"未対応の採点方式です: {sport!r}")
    if "version" in raw:
        keys.add("version")
    _require_exact_keys(raw, keys, name="match.rules")

    if "version" in raw:
        version = raw["version"]
        if not isinstance(version, str):
            raise ValueError("match.rules.version must be a string")
        profile = rule_profile(version)
        if profile.sport != sport:
            raise ValueError(
                f"Competition rules version {version!r} does not match sport {sport!r}"
            )
    else:
        profile = standard_rule_profile(sport)
    if sport == "soft_tennis":
        return ScoringRules.soft_tennis(raw["match_games"], profile=profile)
    if raw["final_set"] not in ("tie_break", "match_tie_break", "advantage"):
        raise ValueError(f"未対応の最終セット形式です: {raw['final_set']!r}")
    return ScoringRules.tennis(
        raw["best_of"], raw["no_ad"], raw["final_set"], profile=profile
    )


@dataclass(frozen=True)
class MatchSettings:
    """One video's scoring rules and the two fixed sides."""

    side_a: str
    side_b: str
    rules: ScoringRules
    first_server: Side
    store_rule_version: bool = field(default=False, compare=False)

    def __post_init__(self) -> None:
        if any(
            not isinstance(name, str) or not name.strip()
            for name in (self.side_a, self.side_b)
        ):
            raise ValueError("選手・ペア A / B の表示名を入力してください。")
        require_side(self.first_server, "最初のサーブ側")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MatchSettings:
        _require_exact_keys(data, {"sides", "rules", "first_server"}, name="match")
        sides = data["sides"]
        _require_exact_keys(sides, {"A", "B"}, name="match.sides")
        rules = score_rules_from_dict(data["rules"])
        return cls(
            sides["A"],
            sides["B"],
            rules,
            data["first_server"],
            store_rule_version="version" in data["rules"],
        )

    def to_dict(self) -> dict[str, Any]:
        rules = self.rules
        if rules.sport == "soft_tennis":
            raw_rules: dict[str, Any] = {
                "type": "soft_tennis", "match_games": 2 * rules.games_to_win - 1
            }
        elif rules.sets_to_win is not None:
            raw_rules = {
                "type": "tennis",
                "best_of": 2 * rules.sets_to_win - 1,
                "no_ad": rules.point_scoring == "no_ad",
                "final_set": rules.final_set,
            }
        else:
            raise ValueError("Human Annotation cannot store this match format")
        if self.store_rule_version:
            raw_rules["version"] = rules.profile.version
        if score_rules_from_dict(raw_rules) != rules:
            raise ValueError("Human Annotation cannot store these competition rules")
        return {
            "sides": {"A": self.side_a, "B": self.side_b},
            "rules": raw_rules,
            "first_server": self.first_server,
        }


def count_from_dict(data: object) -> ScoreCount:
    if not isinstance(data, dict):
        raise ValueError("開始前カウントを指定してください。")
    keys = {"games", "points"}
    if "sets" in data:
        keys.add("sets")
    _require_exact_keys(data, keys, name="score.before")

    def pair(name: str) -> CountPair:
        raw = data[name]
        if not isinstance(raw, list) or len(raw) != 2:
            raise ValueError(f"{name} は A / B の 2 個の整数を指定してください。")
        return raw[0], raw[1]

    return ScoreCount(
        pair("games"), pair("points"), pair("sets") if "sets" in data else None
    )


def count_to_dict(count: ScoreCount) -> dict[str, list[int]]:
    data = {"games": list(count.games), "points": list(count.points)}
    if count.sets is not None:
        data["sets"] = list(count.sets)
    return data


@dataclass(frozen=True)
class ClipScore:
    """A saved annotation, with the before-count absent for non-point clips."""

    status: ScoreStatus
    before: ScoreCount | None
    before_source: BeforeSource
    server: Side
    server_source: ServerSource
    winner: Side | None
    note: str

    def __post_init__(self) -> None:
        if self.status not in (
            "auto",
            "confirmed",
            "unknown",
            "not_point",
            "multiple_points",
        ):
            raise ValueError(f"未対応のカウント状態です: {self.status!r}")
        if (self.status == "not_point") != (self.before is None):
            raise ValueError("ポイント外のクリップ以外は開始前カウントが必須です。")
        if self.before_source not in ("chain", "anchor"):
            raise ValueError(
                "before_source は chain または anchor を指定してください。"
            )
        if self.server_source not in ("auto", "manual"):
            raise ValueError("server_source は auto または manual を指定してください。")
        require_side(self.server, "サーブ側")
        if self.status == "confirmed":
            require_side(self.winner, "得点側")
        elif self.winner is not None:
            raise ValueError("得点側を指定できるのは確定のクリップだけです。")
        if not isinstance(self.note, str):
            raise ValueError("理由・メモは文字列で入力してください。")
        if (
            self.status in ("unknown", "not_point", "multiple_points")
            and not self.note.strip()
        ):
            raise ValueError("この状態には理由を入力してください。")

    def validate(self, match: MatchSettings | None) -> None:
        if match is None:
            raise ValueError("カウントを入力するには試合設定が必要です。")
        if self.before is not None:
            validate_before(match.rules, self.before)
            if (
                self.server_source == "auto"
                and self.before.sets in (None, (0, 0))
                and self.server
                != server_at(match.rules, self.before, match.first_server)
            ):
                raise ValueError("自動サーブ側が採点ルールと一致しません。")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ClipScore:
        keys = {"status", "before_source", "server", "server_source", "winner", "note"}
        if isinstance(data, dict) and data.get("status") != "not_point":
            keys.add("before")
        _require_exact_keys(data, keys, name="clip.score")
        return cls(
            status=data["status"],
            before=count_from_dict(data["before"]) if "before" in data else None,
            before_source=data["before_source"],
            server=data["server"],
            server_source=data["server_source"],
            winner=data["winner"],
            note=data["note"],
        )

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "status": self.status,
            "before_source": self.before_source,
            "server": self.server,
            "server_source": self.server_source,
            "winner": self.winner,
            "note": self.note,
        }
        if self.before is not None:
            data["before"] = count_to_dict(self.before)
        return data


@dataclass
class ClipSource:
    """One camera source and its offset on the video's shared timeline."""

    path: Path
    camera_id: str
    offset_sec: float = 0.0



@dataclass
class Clip:
    """A half-open segment ``[start_sec, end_sec)`` in one video."""

    name: str
    start_sec: float
    end_sec: float
    score: ClipScore | None = None
    key: str | None = None

    @property
    def clip_key(self) -> str:
        """Stable directory name, independent of the editable label."""
        return self.key or self.name

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec

    def contains(self, global_sec: float) -> bool:
        return self.start_sec <= global_sec < self.end_sec

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "clip_key": self.clip_key,
            "start_sec": float(self.start_sec),
            "end_sec": float(self.end_sec),
            "score": self.score.to_dict() if self.score is not None else None,
        }

@dataclass
class HumanAnnotationProject:
    """Editable state for one raw multi-camera video."""

    match_id: str = ""
    sources: list[ClipSource] = field(default_factory=list)
    clips: list[Clip] = field(default_factory=list)
    match: MatchSettings | None = None
    recorded_on: str | None = None
    venue: str | None = None

    def validate(self) -> list[str]:
        errors: list[str] = []
        try:
            validate_match_id(self.match_id)
        except ValueError as error:
            errors.append(str(error))
        if not self.sources:
            errors.append("project must contain at least one source")
        camera_ids = [source.camera_id for source in self.sources]
        if len(set(camera_ids)) != len(camera_ids):
            errors.append(f"camera_ids must be unique, got {camera_ids}")
        for source in self.sources:
            try:
                camera_filename(source.camera_id)
            except ValueError as error:
                errors.append(str(error))
            if not math.isfinite(source.offset_sec):
                errors.append(
                    f"offset_sec must be finite for {source.camera_id}, got {source.offset_sec}"
                )
        clip_names = [clip.name for clip in self.clips]
        if len(set(clip_names)) != len(clip_names):
            errors.append(f"clip names must be unique, got {clip_names}")
        keys = [clip.clip_key for clip in self.clips]
        if len(set(keys)) != len(keys):
            errors.append(f"clip keys must be unique, got {keys}")
        for clip in self.clips:
            try:
                validate_clip_name(clip.clip_key)
            except ValueError as error:
                errors.append(str(error))
            clip_error = _validate_identifier(clip.name, field_name="clip name")
            if clip_error is not None:
                errors.append(clip_error)
            if not (math.isfinite(clip.start_sec) and math.isfinite(clip.end_sec)):
                errors.append(f"clip '{clip.name}' has non-finite bounds")
            elif clip.end_sec <= clip.start_sec:
                errors.append(
                    f"clip '{clip.name}' must have end_sec > start_sec, "
                    f"got [{clip.start_sec}, {clip.end_sec})"
                )
            if clip.score is not None:
                try:
                    clip.score.validate(self.match)
                except ValueError as error:
                    errors.append(f"clip '{clip.name}': {error}")
        return errors

    def next_clip_name(self, reserved: Iterable[str] = ()) -> str:
        used = {clip.clip_key for clip in self.clips} | set(reserved)
        used.update(clip.name for clip in self.clips)
        index = 0
        while f"clip_{index:03d}" in used:
            index += 1
        return f"clip_{index:03d}"

    def clip_index_by_name(self, name: str) -> int:
        for index, clip in enumerate(self.clips):
            if clip.name == name:
                return index
        raise KeyError(f"clip '{name}' not found")
