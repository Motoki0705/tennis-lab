"""Fingerprint local evaluation assets without exposing them to corpus authors."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from hashlib import file_digest, sha256
from pathlib import Path
from typing import Any

from src.utils.io import load_json, read_jsonl

from .dedup import HoldoutIndex
from .extract import normalize_text
from .schemas import Language, SourceRecord, public_url

_TEXT_FIELDS = {
    "content",
    "description",
    "evidence",
    "explanation",
    "notes",
    "rationale",
    "reason",
    "recheck_notes",
    "text",
}
_SENTENCES = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])|\n+")
_THRESHOLD = 0.80
_ANNOTATION_HASH_FIELD = {
    "meiji_event_labels.v1": "source_v1_annotation_sha256",
    "meiji_event_labels.v2": "annotation_sha256",
}


def file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def _text_values(value: object, *, text_field: bool = False) -> Iterator[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _text_values(child, text_field=key in _TEXT_FIELDS)
    elif isinstance(value, list):
        for child in value:
            yield from _text_values(child, text_field=text_field)
    elif text_field and isinstance(value, str):
        yield from _sentences(value)


def _normalized(text: str) -> str:
    return " ".join(normalize_text(text).casefold().split())


def _sentences(text: str, min_chars: int = 8) -> Iterator[str]:
    for sentence in _SENTENCES.split(normalize_text(text).casefold()):
        folded = " ".join(sentence.split())
        if len(folded) >= min_chars:
            yield folded


def _shingles(text: str) -> set[str]:
    compact = "".join(text.split())
    return {compact[i : i + 7] for i in range(len(compact) - 6)}


@dataclass(frozen=True)
class EvaluationIndex:
    clip_ids: frozenset[str]
    asset_hashes: frozenset[str]
    texts: tuple[str, ...]
    input_hashes: dict[str, str]
    gt_annotations: int
    teacher_files: int
    sft_evaluation_examples: int = 0
    asset_urls: frozenset[str] = frozenset()

    def blocked_source(self, source: SourceRecord) -> bool:
        return bool(
            (source.dataset_origin and source.dataset_origin.is_meiji_evaluation)
            or (source.raw and source.raw.content_hash in self.asset_hashes)
            or source.url in self.asset_urls
            or self.mentions_clip(" ".join((source.url or "", source.title, source.id)))
        )

    def mentions_clip(self, text: str) -> bool:
        normalized = text.lower().replace("%2f", "/")
        return any(clip.lower() in normalized for clip in self.clip_ids)

    @cached_property
    def _near_index(self) -> tuple[dict[str, set[int]], list[set[str]]]:
        index: dict[str, set[int]] = defaultdict(set)
        expected = [_shingles(text) for text in self.texts]
        for idx, grams in enumerate(expected):
            if len(self.texts[idx]) >= 32:
                for gram in grams:
                    index[gram].add(idx)
        return index, expected

    def text_matches(
        self,
        texts: Sequence[str],
        *,
        cited_texts: Sequence[Sequence[str]] | None = None,
        min_exact_chars: int = 8,
    ) -> dict[int, str]:
        """Find evaluation text that cannot be traced to the cited source passages."""
        if cited_texts is not None and len(cited_texts) != len(texts):
            raise ValueError("supply cited passages for each candidate")
        index, expected = self._near_index
        matches = {}
        for idx, text in enumerate(texts):
            if self.mentions_clip(text):
                matches[idx] = "evaluation_clip_id"
                continue
            cited = tuple(
                _normalized(body)
                for body in (cited_texts[idx] if cited_texts is not None else ())
            )
            normalized = _normalized(text)
            if any(
                len(value) >= min_exact_chars
                and value in normalized
                and all(value not in body for body in cited)
                for value in self.texts
            ):
                matches[idx] = "evaluation_text_exact"
                continue
            for sentence in _sentences(text, 32):
                grams = _shingles(sentence)
                shared = Counter(
                    expected_id for gram in grams for expected_id in index.get(gram, ())
                )
                if any(
                    common / max(len(grams), len(expected[expected_id])) >= _THRESHOLD
                    and all(self.texts[expected_id] not in body for body in cited)
                    for expected_id, common in shared.items()
                ):
                    matches[idx] = "evaluation_text_near"
                    break
        return matches


@dataclass(frozen=True)
class TrainingExclusion:
    evaluation: EvaluationIndex
    holdout: HoldoutIndex

    def match(
        self, text: str, language: Language, cited_texts: Sequence[str]
    ) -> str | None:
        return self.evaluation.text_matches((text,), cited_texts=(cited_texts,)).get(
            0
        ) or self.holdout.unsupported_overlap(text, language, cited_texts)


def load_meiji_evaluation(
    manifest_path: Path,
    annotation_dirs: Sequence[Path],
    teacher_paths: Sequence[Path] = (),
) -> EvaluationIndex:
    manifest = load_json(manifest_path)
    if manifest["benchmark_id"] != "meiji_4cam/multiview-v4":
        raise ValueError("expected the Meiji multiview-v4 benchmark manifest")
    val, test = (set(manifest["splits"][name]["clip_ids"]) for name in ("val", "test"))
    clips = val | test
    if not val or not test or val & test:
        raise ValueError("Meiji val/test must be nonempty and disjoint")
    records = {row["clip_id"]: row for row in manifest["clips"]}
    if not clips <= records.keys() or not annotation_dirs:
        raise ValueError("Meiji clip inventory or GT annotation paths are incomplete")
    sums_path = manifest_path.with_name("SHA256SUMS")
    assets = set()
    for line in sums_path.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if any(f"/{clip}/" in "/" + name for clip in clips) or any(
            f"/{clip.replace('/', '/clips/')}/" in "/" + name for clip in clips
        ):
            assets.add(digest)
    if not assets:
        raise ValueError("no declared Meiji evaluation asset checksums")
    inputs = {
        "meiji_manifest": file_hash(manifest_path),
        "meiji_sha256sums": file_hash(sums_path),
    }
    texts: set[str] = set()
    for index, directory in enumerate(annotation_dirs):
        hashes = []
        for clip in sorted(clips):
            annotation = records[clip]["ball_events"]
            name = annotation["annotation_file"]
            path = directory / name
            detail = load_json(path)
            if detail["clip_id"] != clip:
                raise ValueError(f"Meiji GT annotation does not match clip {clip}")
            field = _ANNOTATION_HASH_FIELD.get(detail["schema"])
            digest = file_hash(path)
            if not field or digest != annotation[field]:
                raise ValueError(
                    f"Meiji GT annotation changed: {clip} ({directory.name})"
                )
            hashes.append(digest)
            texts.update(_text_values(detail))
        inputs[f"meiji_gt_{index + 1}"] = sha256("".join(hashes).encode()).hexdigest()
    for index, path in enumerate(teacher_paths):
        teacher = list(read_jsonl(path)) if path.suffix == ".jsonl" else load_json(path)
        texts.update(_text_values(teacher))
        inputs[f"meiji_teacher_{index + 1}"] = file_hash(path)
    return EvaluationIndex(
        frozenset(clips),
        frozenset(assets),
        tuple(sorted(texts)),
        inputs,
        len(clips) * len(annotation_dirs),
        len(teacher_paths),
    )


def _sft_partition_lineage(
    part: Mapping[str, Any], recordings: Mapping[str, str], split: str
) -> tuple[set[str], set[str], set[str]]:
    web, meiji = part["web_clips"], part["meiji_clips"]
    if web.keys() & meiji.keys():
        raise ValueError(f"repeated media lineage for SFT evaluation: {split}")
    hashes: set[str] = set()
    urls: set[str] = set()
    for clip in web.values():
        if clip["split"] != split:
            raise ValueError(f"incorrect Web media lineage for SFT evaluation: {split}")
        urls.add(public_url(clip["source_url"]))
        hashes.update(
            clip[key]
            for key in ("source_sha256", "prepared_clip_sha256", "labels_sha256")
        )
    for clip_id, clip in meiji.items():
        spans = clip["source_spans"]
        if (
            clip["split"] != split
            or not spans
            or any(
                (span["clip_id"], span["split"]) != (clip_id, split) for span in spans
            )
        ):
            raise ValueError(
                f"incorrect Meiji media lineage for SFT evaluation: {split}"
            )
        hashes.update(recordings[span["recording"]] for span in spans)
        hashes.update(clip[key]["sha256"] for key in ("clip", "event_component"))
    if any(re.fullmatch(r"[0-9a-f]{64}", digest) is None for digest in hashes):
        raise ValueError(f"invalid SFT evaluation media checksum: {split}")
    return web.keys() | meiji.keys(), hashes, urls


def with_sft_evaluation(
    index: EvaluationIndex,
    manifest_path: Path,
    *,
    manifest_sha256: str,
    checksums_sha256: str,
) -> EvaluationIndex:
    """Index the pinned val/test examples, distribution files and media lineage."""
    sums_path = manifest_path.with_name("SHA256SUMS")
    for path, expected in (
        (manifest_path, manifest_sha256),
        (sums_path, checksums_sha256),
    ):
        if file_hash(path) != expected:
            raise ValueError(f"SFT evaluation SHA-256 differs: {path.name}")
    manifest = load_json(manifest_path)
    if manifest["schema_version"] != "event_vlm.sft_dataset.v1":
        raise ValueError("expected the frozen SFT dataset manifest")
    sums = {}
    for line in sums_path.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if name.startswith(("val/", "test/")):
            if name in sums or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                raise ValueError("invalid or repeated SFT evaluation checksum")
            sums[name] = digest

    inputs = index.input_hashes | {
        "sft_eval_manifest": manifest_sha256,
        "sft_eval_sha256sums": checksums_sha256,
    }
    texts = set(index.texts)
    clips: set[str] = set()
    asset_hashes = set(index.asset_hashes)
    asset_hashes.update(sums.values())
    asset_urls = set(index.asset_urls)
    examples = 0
    for split in ("val", "test"):
        part = manifest["partitions"][split]
        lineage_clips, lineage_hashes, lineage_urls = _sft_partition_lineage(
            part, manifest["meiji_recordings"], split
        )
        relative_path = f"{split}/examples.jsonl"
        digest = part["examples"]["sha256"]
        if (
            part["examples"]["path"] != relative_path
            or sums.get(relative_path) != digest
            or file_hash(manifest_path.parent / relative_path) != digest
        ):
            raise ValueError(f"SFT evaluation examples changed: {split}")
        count = 0
        split_clips = set()
        for row in read_jsonl(manifest_path.parent / relative_path):
            candidate, window = row["candidate"], row["window"]
            clip = candidate["clip_id"]
            if (
                candidate["split"] != split
                or window["split"] != split
                or window["clip_id"] != clip
                or not isinstance(clip, str)
                or not clip
            ):
                raise ValueError(f"SFT example has incorrect clip or split: {split}")
            split_clips.add(clip)
            texts.update(_text_values(row))
            count += 1
        if (
            count == 0
            or count != part["candidate_count"]
            or not split_clips <= lineage_clips
            or lineage_clips & clips
        ):
            raise ValueError(f"SFT evaluation inventory differs: {split}")
        clips.update(lineage_clips)
        asset_hashes.update(lineage_hashes)
        asset_urls.update(lineage_urls)
        examples += count
        inputs[f"sft_eval_{split}"] = digest
    return replace(
        index,
        clip_ids=index.clip_ids | frozenset(clips),
        asset_hashes=frozenset(asset_hashes),
        asset_urls=frozenset(asset_urls),
        texts=tuple(sorted(texts)),
        input_hashes=inputs,
        sft_evaluation_examples=examples,
    )
