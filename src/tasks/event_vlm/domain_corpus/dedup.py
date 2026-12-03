"""Exact representatives and review candidates for document and section deduplication."""

from __future__ import annotations

import random
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2b, sha256
from itertools import combinations
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .extract import normalize_text
from .schemas import CleanDocument, Language, Sport

_PRIME = (1 << 31) - 1
_ROLLING_MASK = (1 << 64) - 1
_ROLLING_BASE = 1_000_003


@dataclass(frozen=True)
class MinHashProfile:
    ngram: int
    min_shingles: int
    permutations: int
    threshold: float
    long_match_tokens: int

    def __post_init__(self) -> None:
        if not (1 <= self.ngram <= self.long_match_tokens and self.min_shingles > 0):
            raise ValueError("invalid shingle or long-match size")
        if not (self.permutations > 0 and 0 < self.threshold <= 1):
            raise ValueError("invalid MinHash permutations or threshold")


DEFAULT_PROFILES: Mapping[Language, MinHashProfile] = {
    "en": MinHashProfile(5, 12, 64, 0.80, 64),
    "ja": MinHashProfile(7, 24, 64, 0.80, 128),
}


@dataclass(frozen=True)
class UnitRef:
    source_id: str
    locator: str | None = None


@dataclass(frozen=True)
class DuplicateMatch:
    left: UnitRef
    right: UnitRef
    method: Literal["raw_exact", "text_exact", "minhash", "long_overlap"]
    similarity: float | None


@dataclass(frozen=True)
class DuplicateReport:
    representatives: tuple[UnitRef, ...]
    exact: tuple[DuplicateMatch, ...]
    review: tuple[DuplicateMatch, ...]


@dataclass(frozen=True)
class _Unit:
    ref: UnitRef
    text: str
    language: Language
    sport: Sport
    edition: str | None
    year: int | None
    raw_hash: str | None


def _units(
    documents: Iterable[CleanDocument], scope: Literal["document", "section"]
) -> list[_Unit]:
    result = []
    for document in documents:
        context = (
            document.language,
            document.sport,
            document.edition,
            document.effective_year,
        )
        if scope == "document":
            result.append(
                _Unit(
                    UnitRef(document.source_id),
                    document.text,
                    *context,
                    document.raw_hash,
                )
            )
        else:
            result.extend(
                _Unit(
                    UnitRef(document.source_id, section.locator),
                    section.text,
                    *context,
                    None,
                )
                for section in document.sections
            )
    if len({unit.ref for unit in result}) != len(result):
        raise ValueError(
            "duplicate source ID or section locator in deduplication input"
        )
    return result


def _hash(value: str) -> int:
    return int.from_bytes(blake2b(value.encode(), digest_size=8).digest(), "big")


@lru_cache(maxsize=8)
def _coefficients(count: int) -> NDArray[np.uint64]:
    randomizer = random.Random(20261202)
    return np.array(
        [
            (randomizer.randrange(1, _PRIME), randomizer.randrange(_PRIME))
            for _ in range(count)
        ],
        dtype=np.uint64,
    ).T


def _minhash(
    tokens: Sequence[str], profile: MinHashProfile
) -> NDArray[np.uint64] | None:
    shingles = {
        _hash("\0".join(gram)) % _PRIME for gram in _ngrams(tokens, profile.ngram)
    }
    if len(shingles) < profile.min_shingles:
        return None
    values = np.array(sorted(shingles), dtype=np.uint64)
    coeff, offsets = _coefficients(profile.permutations)
    signature: NDArray[np.uint64] = np.full(
        profile.permutations, _PRIME, dtype=np.uint64
    )
    # Bound temporary memory independently of the length of a full document.
    for start in range(0, len(values), 4096):
        batch = values[start : start + 4096]
        hashes = (coeff[:, None] * batch + offsets[:, None]) % _PRIME
        np.minimum(signature, hashes.min(axis=1), out=signature)
    return signature


def _tokens(text: str, language: Language) -> list[str]:
    return (
        re.findall(r"\w+|[^\w\s]", text)
        if language == "en"
        else list(re.sub(r"\s+", "", text))
    )


def _ngrams(tokens: Sequence[str], size: int) -> set[tuple[str, ...]]:
    return {
        tuple(tokens[index : index + size]) for index in range(len(tokens) - size + 1)
    }


def _long_windows(tokens: Sequence[str], size: int) -> set[int]:
    if len(tokens) < size:
        return set()
    values = [_hash(token) for token in tokens]
    prefix_weight = pow(_ROLLING_BASE, size - 1, 1 << 64)
    rolling = 0
    for token in values[:size]:
        rolling = (rolling * _ROLLING_BASE + token) & _ROLLING_MASK
    windows = {rolling}
    for first, last in zip(values, values[size:], strict=False):
        rolling = (
            (rolling - first * prefix_weight) * _ROLLING_BASE + last
        ) & _ROLLING_MASK
        windows.add(rolling)
    return windows


@dataclass(frozen=True)
class _OverlapFeatures:
    text: str
    ngrams: set[tuple[str, ...]]
    signature: NDArray[np.uint64] | None
    windows: set[int]


def _overlap_features(text: str, lang: Language) -> _OverlapFeatures:
    normalized = " ".join(normalize_text(text).split())
    tokens = _tokens(normalized, lang)
    profile = DEFAULT_PROFILES[lang]
    return _OverlapFeatures(
        normalized,
        _ngrams(tokens, profile.ngram),
        _minhash(tokens, profile),
        _long_windows(tokens, profile.long_match_tokens),
    )


class HoldoutIndex:
    """Compare only against dev/test with the same language profiles as dedup."""

    def __init__(self, sections: Iterable[tuple[Language, str]]) -> None:
        self._sections = [
            (lang, _overlap_features(text, lang)) for lang, text in sections
        ]

    def unsupported_overlap(
        self, text: str, language: Language, cited_texts: Sequence[str]
    ) -> str | None:
        candidate = _overlap_features(text, language)
        cited = [_overlap_features(body, language) for body in cited_texts]
        supported_grams = set().union(*(piece.ngrams for piece in cited))
        supported_windows = set().union(*(piece.windows for piece in cited))
        for lang, held in self._sections:
            if lang != language:
                continue
            for shorter, longer in ((candidate, held), (held, candidate)):
                if (
                    shorter.ngrams
                    and shorter.text in longer.text
                    and all(shorter.text not in piece.text for piece in cited)
                ):
                    return "holdout_text_exact"
            if (
                candidate.signature is not None
                and held.signature is not None
                and float(np.mean(candidate.signature == held.signature))
                >= DEFAULT_PROFILES[lang].threshold
                and (candidate.ngrams & held.ngrams) - supported_grams
            ):
                return "holdout_text_near"
            if (candidate.windows & held.windows) - supported_windows:
                return "holdout_long_overlap"
        return None


def scan_duplicates(
    documents: Iterable[CleanDocument],
    *,
    scope: Literal["document", "section"] = "document",
    profiles: Mapping[Language, MinHashProfile] = DEFAULT_PROFILES,
    confirmed: Mapping[UnitRef, UnitRef] | None = None,
    preserve_input_order: bool = False,
) -> DuplicateReport:
    """Select exact representatives, by source ID unless given a preferred input order."""
    if scope not in {"document", "section"}:
        raise ValueError("deduplication scope must be document or section")
    ordered = (
        documents
        if preserve_input_order
        else sorted(documents, key=lambda doc: doc.source_id)
    )
    units = _units(ordered, scope)
    normalized = [normalize_text(unit.text) for unit in units]
    text_hashes = [sha256(text.encode()).hexdigest() for text in normalized]
    raw_index: dict[str, int] = {}
    text_index: dict[str, int] = {}
    context_index: set[tuple[str, Language, Sport, str | None, int | None]] = set()
    exact = []
    review = []
    representatives = []

    for index, (unit, digest) in enumerate(zip(units, text_hashes, strict=True)):
        raw_match = (
            raw_index.setdefault(unit.raw_hash, index) if unit.raw_hash else index
        )
        text_match = text_index.setdefault(digest, index)
        if raw_match != index:
            exact.append(
                DuplicateMatch(units[raw_match].ref, unit.ref, "raw_exact", 1.0)
            )
        if text_match != index and raw_match != text_match:
            exact.append(
                DuplicateMatch(units[text_match].ref, unit.ref, "text_exact", 1.0)
            )
        context = (digest, unit.language, unit.sport, unit.edition, unit.year)
        if context not in context_index:
            context_index.add(context)
            representatives.append(unit.ref)

    # Keep exact-match provenance per source. Equal normalized texts share fingerprints.
    feature_cache: dict[
        tuple[str, Language], tuple[NDArray[np.uint64] | None, set[int]]
    ] = {}
    for unit, text, digest in zip(units, normalized, text_hashes, strict=True):
        key = (digest, unit.language)
        if key not in feature_cache:
            tokens = _tokens(text, unit.language)
            profile = profiles[unit.language]
            feature_cache[key] = (
                _minhash(tokens, profile),
                _long_windows(tokens, profile.long_match_tokens),
            )
    for left, right in combinations(range(len(units)), 2):
        first, second = units[left], units[right]
        if (
            first.language != second.language
            or text_hashes[left] == text_hashes[right]
            or (first.raw_hash is not None and first.raw_hash == second.raw_hash)
        ):
            continue
        first_hash, first_windows = feature_cache[text_hashes[left], first.language]
        second_hash, second_windows = feature_cache[text_hashes[right], second.language]
        if first_hash is not None and second_hash is not None:
            similarity = float(np.mean(first_hash == second_hash))
            if similarity >= profiles[first.language].threshold:
                review.append(
                    DuplicateMatch(first.ref, second.ref, "minhash", similarity)
                )
                continue
        if not first_windows.isdisjoint(second_windows):
            review.append(DuplicateMatch(first.ref, second.ref, "long_overlap", None))

    # Only drop a reviewed unit in favor of a directly matching survivor.
    if confirmed:
        by_ref = {unit.ref: unit for unit in units}
        matches = {frozenset((match.left, match.right)) for match in review}
        for removed, kept in confirmed.items():
            if (
                removed not in representatives
                or kept not in representatives
                or kept in confirmed
                or frozenset((removed, kept)) not in matches
            ):
                raise ValueError(
                    "each confirmed duplicate requires a direct match to a survivor"
                )
            first, second = by_ref[removed], by_ref[kept]
            if (first.sport, first.edition, first.year) != (
                second.sport,
                second.edition,
                second.year,
            ):
                raise ValueError("reviewed removal must preserve sport and edition")
        representatives = [rep for rep in representatives if rep not in confirmed]
    return DuplicateReport(tuple(representatives), tuple(exact), tuple(review))
