"""Language-specific screening of citable wide-text sections."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Literal
from unicodedata import normalize

from .schemas import Language, Sport

Topic = Literal[
    "rules", "technique", "equipment", "tactics", "tournament_match", "player", "other"
]
Disposition = Literal["candidate", "held", "excluded", "archive_only"]

_TOPICS: dict[Language, dict[Topic, str]] = {
    "en": {
        "rules": r"\b(?:rules?|let rule|scoring system|tie[- ]?break|line call|foot fault)\b",
        "technique": r"\b(?:strokes?|grips?|forehand|backhand|volley|volleys|smash|serve|serves|serving|"
        r"groundstroke|drop shot|lob|slice|topspin|footwork|swing|biomechanic\w*)\b",
        "equipment": r"\b(?:rackets?|racquets?|strings?|balls?|court surfaces?|clay court|hardcourt|grass court|equipment)\b",
        "tactics": r"\b(?:tactics?|strateg(?:y|ies)|doubles formation|serve[- ]and[- ]volley|court positioning|approach shot)\b",
        "tournament_match": r"\b(?:tournaments?|matches?|championships?|cup|[a-z]+ open)\b",
        "player": r"\b(?:biography|early life|personal life|career statistics|tennis players)\b",
        "other": r"(?!)",
    },
    "ja": {
        "rules": r"ルール|競技規則|審判|タイブレーク|得点法|フットフォルト",
        "technique": r"打法|フォーム|ストローク|サービ[スン]|サーブ|ボレー|スマッシュ|フォアハンド|"
        r"バックハンド|打点|フットワーク|ドロップショット|ロブ|スイング|回転をかけ",
        "equipment": r"用具|ラケット|ガット|ストリング|ボールの[規材大重]|コートの[種大表寸]|クレーコート|ハードコート|芝のコート",
        "tactics": r"戦術|戦略|ポジショニング|雁行陣|平行陣|サーブ[・アンド]*ボレー|前衛と後衛|陣形",
        "tournament_match": r"選手権|大会|トーナメント|[選手]権|対戦|総体",
        "player": r"経歴|生い立ち|人物|選手生活|成績一覧|テニス選手",
        "other": r"(?!)",
    },
}
_SOFT: dict[Language, str] = {
    "en": r"\bsoft[-\s]+tennis\b",
    "ja": r"ソフトテニス|軟式(?:テニス|庭球)",
}
_OTHER_SPORT: dict[Language, str] = {
    "en": r"\b(?:table|beach|real|platform|paddle|jorkyball) tennis\b|"
    r"\btennis[- ](?:elbow|leg|(?:racket|racquet|ball)[- ]shaped)\b",
    "ja": r"卓球|ビーチテニス|リアルテニス|プラットフォームテニス|テニス肘",
}
_HARD: dict[Language, str] = {"en": r"\btennis\b", "ja": r"テニス|庭球"}
_HARD_EXPLICIT: dict[Language, str] = {
    "en": r"\b(?:lawn tennis|hard[- ](?:ball )?tennis|regular tennis)\b",
    "ja": r"硬式(?:テニス|庭球)|硬球[をで]用",
}
_APPLICATION: dict[Language, str] = {
    "en": r"\b(?:must|shall|required|permitted|not allowed|fault|replay the point|plays a let)\b",
    "ja": r"なければならない|ねばならない|義務付け|認められ|反則|フォールト|"
    r"レット[とをがの場合]|無効|打ち直[しす]",
}
_PLAY_CONTEXT: dict[Language, str] = {
    "en": r"\b(?:rall(?:y|ies)|return(?:ed|ing)? (?:the|a) (?:ball|serve)|"
    r"hits? the ball|hit(?:ting)? (?:with|from)|(?:court|net) position|"
    r"baseline|net play|ball toss|bounc(?:es?|ed|ing)|shot selection|"
    r"(?:first|second) serve|break(?:s|ing)? serve)\b",
    "ja": r"ラリー|球を打|打球|返球|打ち返|ネット際|ベースライン|"
    r"トス|バウンド|先に跳ね|着地|ポジション|ボールを[投捕当]",
}
_CONTACT = (
    r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|(?:\+\d{1,3}[ -]|\b0\d{1,4}-)\d{2,4}-\d{4}\b"
)
_KANA = r"[\u3041-\u309f\u30a0-\u30ff]"
_CJK = r"[\u3400-\u9fff]"
_WORDS = r"[A-Za-z]+(?:['’][A-Za-z]+)?"
_EN_FUNCTION_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "in",
    "is",
    "of",
    "on",
    "or",
    "that",
    "the",
    "these",
    "this",
    "to",
    "was",
    "were",
    "which",
    "with",
}
_DIRECT_RULE: dict[Language, str] = {
    "en": r"\b(?:is a fault|service fault|foot fault|loss of (?:the|a) point|replay the point|is not allowed)\b",
    "ja": r"(?:フォールト|反則|レット|無効)(?:に|と)(?:な|し)|失点とな|ポイントを失|プレーをやり直",
}


@dataclass(frozen=True)
class ScreenSettings:
    min_en_words: int = 12
    min_ja_chars: int = 20
    min_en_rule_words: int = 6
    min_ja_rule_chars: int = 10

    def __post_init__(self) -> None:
        if not 3 <= self.min_en_rule_words <= self.min_en_words:
            raise ValueError("English prose thresholds are inconsistent")
        if not 4 <= self.min_ja_rule_chars <= self.min_ja_chars:
            raise ValueError("Japanese prose thresholds are inconsistent")

    def manifest(self) -> dict:
        return {
            "thresholds": asdict(self),
            "topics": _TOPICS,
            "play_context": _PLAY_CONTEXT,
            "sport": {
                "soft": _SOFT,
                "hard": _HARD,
                "hard_explicit": _HARD_EXPLICIT,
                "other": _OTHER_SPORT,
            },
            "version_sensitive": _APPLICATION,
            "contacts": _CONTACT,
            "language": {
                "kana": _KANA,
                "cjk": _CJK,
                "latin_word": _WORDS,
                "minimum_kana": 2,
                "minimum_english_words": 3,
                "kana_cjk_vs_latin_letter_ratio": 0.2,
                "english_function_words": sorted(_EN_FUNCTION_WORDS),
            },
            "direct_rule_application": _DIRECT_RULE,
        }


@dataclass(frozen=True)
class Selection:
    language: Language | None
    sport: Sport | None
    topic: Topic
    disposition: Disposition
    reason: str
    risks: tuple[str, ...] = ()


DEFAULT_SETTINGS = ScreenSettings()


def detect_language(text: str) -> Language | None:
    text = normalize("NFKC", text)
    kana = len(re.findall(_KANA, text))
    cjk = len(re.findall(_CJK, text))
    words = re.findall(_WORDS, text)
    latin = sum(map(len, words))
    if kana >= 2 and kana + cjk >= latin * 0.2:
        return "ja"
    if (
        len(words) >= 3
        and kana + cjk <= latin * 0.2
        and sum(word.lower() in _EN_FUNCTION_WORDS for word in words)
        >= min(2, len(words) - 2)
    ):
        return "en"
    return None


def _sport(
    language: Language, context: str, text: str, declared: Sport | None
) -> Sport | None:
    topical = f"{context}\n{text}"
    soft = re.search(_SOFT[language], topical, re.IGNORECASE)
    context_other = re.search(_OTHER_SPORT[language], context, re.IGNORECASE)
    explicit_hard = re.search(_HARD_EXPLICIT[language], topical, re.IGNORECASE)
    if soft:
        return None if explicit_hard else "soft_tennis"
    if declared == "soft_tennis":
        return None if explicit_hard or context_other else declared
    if context_other and not explicit_hard:
        return None
    clean = re.sub(_OTHER_SPORT[language], "", topical, flags=re.IGNORECASE)
    return (
        "tennis"
        if declared == "tennis" or re.search(_HARD[language], clean, re.IGNORECASE)
        else None
    )


def _topic(language: Language, title: str, heading: str, text: str) -> Topic:
    patterns = _TOPICS[language]
    for scope in (heading, title):
        if re.search(patterns["player"], scope, re.IGNORECASE):
            return "player"
        for topic, pattern in patterns.items():
            if re.search(pattern, scope, re.IGNORECASE):
                return topic
    for topic in ("rules", "tactics", "technique", "equipment"):
        if re.search(patterns[topic], text, re.IGNORECASE):
            return topic
    return "other"


def screen_section(
    text: str,
    *,
    declared_language: Language,
    declared_sport: Sport | None,
    title: str,
    heading: str,
    version: str | None,
    additional_risks: tuple[str, ...] = (),
    settings: ScreenSettings = DEFAULT_SETTINGS,
) -> Selection:
    folded = normalize("NFKC", text)
    title = normalize("NFKC", title)
    heading = normalize("NFKC", heading)
    language = detect_language(folded)
    sport = _sport(declared_language, f"{title}\n{heading}", folded, declared_sport)
    topic = _topic(declared_language, title, heading, folded)
    if language != declared_language:
        return Selection(
            language, sport, topic, "held", "language_unconfirmed_or_mismatch"
        )
    if sport is None or (declared_sport is not None and sport != declared_sport):
        return Selection(
            language, sport, topic, "held", "sport_unconfirmed_or_mismatch"
        )
    if re.search(_CONTACT, folded):
        return Selection(
            language, sport, topic, "excluded", "unnecessary_contact_information"
        )
    if re.search(r"\{\{|\[\[|\|\}|<\/?(?:table|ref|math)\b|\ufffd", folded):
        return Selection(language, sport, topic, "held", "unresolved_extraction_markup")

    rules = bool(
        re.search(_DIRECT_RULE[language], folded, re.IGNORECASE)
        or (
            topic == "rules"
            and re.search(_APPLICATION[language], folded, re.IGNORECASE)
        )
    )
    if rules and version is None:
        return Selection(
            language, sport, topic, "held", "rule_application_version_unknown"
        )
    minimum = (
        (settings.min_en_rule_words if rules else settings.min_en_words)
        if language == "en"
        else (settings.min_ja_rule_chars if rules else settings.min_ja_chars)
    )
    units = (
        len(re.findall(_WORDS, folded))
        if language == "en"
        else len(re.sub(r"\s", "", folded))
    )
    if units < minimum:
        return Selection(language, sport, topic, "excluded", "insufficient_prose")

    patterns = _TOPICS[language]
    in_play = any(
        re.search(pattern, folded, re.IGNORECASE)
        for pattern in (
            _PLAY_CONTEXT[language],
            patterns["technique"],
            patterns["tactics"],
        )
    )
    informative = in_play or (
        topic in {"rules", "equipment"}
        and re.search(patterns[topic], folded, re.IGNORECASE) is not None
    )
    if not informative:
        disposition: Disposition = (
            "archive_only" if topic in {"player", "tournament_match"} else "excluded"
        )
        return Selection(language, sport, topic, disposition, "no_play_description")
    risks = (*additional_risks, *(("rule_application",) if rules else ()))
    if sport == "soft_tennis" and topic in {
        "rules",
        "technique",
        "tactics",
        "equipment",
    }:
        risks += ("sparse_soft_tennis_topic",)
    return Selection(language, sport, topic, "candidate", "context_relevant", risks)
