"""Build and read the fixed Meiji/Web SFT dataset."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import Any, TypeVar, get_args

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file, verify_file
from src.tasks.event_vlm.dataset import CANDIDATES_JSONL, DATASET_SCHEMA, WINDOWS_JSONL
from src.tasks.event_vlm.frozen_meiji import MATCH_ID, frozen_recording_camera
from src.tasks.event_vlm.inputs import (
    DEFAULT_AFTER_S,
    DEFAULT_BEFORE_S,
    presentation_span,
)
from src.tasks.event_vlm.schema import (
    Asset,
    Candidate,
    PresentationClock,
    Record,
    Split,
    Teacher,
    Window,
    require_training_split,
)
from src.tasks.event_vlm.sources import (
    SourceSpan,
    SourceView,
    from_web_annotation,
    published_web_partition,
    within,
)
from src.tasks.event_vlm.teacher.report import verify_release as verify_teacher_release
from src.tasks.event_vlm.web_events import SPLIT_USES
from src.tennis_scene.match_layout import MatchLayout
from src.utils.inference_benchmark_inputs import read_pinned_bytes, read_pinned_json
from src.utils.io import read_jsonl, write_json_atomic, write_jsonl

from . import INPUT_PINS, TEACHER_VERSION, V4_VERSION, VERSION, WEB_VERSION
from .chat import Example, Variant, make_example
from .isolation import ClipOrigin, check_isolation
from .statistics import data_card, summarize
from .web_windows import WEB_WINDOWS_SCHEMA, checked_json

SCHEMA = "event_vlm.sft_dataset.v1"
SPLITS: tuple[Split, ...] = get_args(Split)
CLIPS = {"train": (47, 180), "val": (11, 41), "test": (11, 37)}
WEB_EVENTS = {"train": 2446, "val": 608, "test": 460}
# Original event-vlm-sft-v1 manifest's meiji_recordings.
MEIJI_RECORDING_SHA256 = {
    "video_000/cam0": "c4df264f85d249c68250cb073cd8e2aa0e07cdf7e9e9bbde5b334a017ee6aa22",
    "video_000/cam1": "cc038f75ab5d938ef99e69e78efcf0a65b4532f3385f0f6b38d6007535c9e2a5",
    "video_000/cam2": "63f4ace62370aed78e3045a8838aaa3644e45efb2668efa0c0aef897fee7e463",
    "video_000/cam3": "f6ad0465adf70d9d5a38639b1f4daff6114cae6f58fcdf18ede4e7850f4c9364",
}
T = TypeVar("T", bound=Record)


def _rows(
    root: Path, ref: dict[str, Any], record: type[T], *, split: Split | None = None
) -> list[T]:
    asset = Asset.model_validate(ref)
    path = within(root, asset.path)
    content = read_pinned_bytes(path, asset.sha256).decode("utf-8")
    with StringIO(content, newline=None) as handle:
        return [
            record.model_validate_json(line)
            for line in handle
            if split is None or json.loads(line)["split"] == split
        ]


def _index(records: Iterable[Candidate | Window | Teacher]) -> dict[str, Any]:
    result = {}
    for record in records:
        if record.candidate_id in result:
            raise ValueError(f"Repeated record for {record.candidate_id}")
        result[record.candidate_id] = record
    return result


def _asset(root: Path, name: str) -> dict[str, Any]:
    asset: dict[str, Any] = Asset(
        path=name, sha256=sha256_file(root / name)
    ).model_dump(mode="json")
    return asset


@dataclass(frozen=True)
class FrozenInputs:
    root: Path
    web_campaign: Path
    manifests: dict[str, Any]

    @classmethod
    def load(cls, root: Path, web_campaign: Path) -> FrozenInputs:
        pins = {
            name: read_pinned_json(within(root, f"{name}/manifest.json"), digest)
            for name, digest in INPUT_PINS.items()
        }
        if pins[V4_VERSION]["schema_version"] != DATASET_SCHEMA:
            raise ValueError("Unexpected Meiji window dataset schema")
        return cls(root, web_campaign, pins)

    def file(self, release: str, name: str) -> dict[str, Any]:
        manifest = self.manifests[release]
        key = "records" if release == V4_VERSION else "files"
        asset: dict[str, Any] = next(
            asset for asset in manifest[key] if asset["path"] == name
        )
        return asset

    def v4(self, split: Split) -> tuple[dict[str, Any], list[Candidate], list[Window]]:
        clips = {
            clip_id: row
            for clip_id, row in self.manifests[V4_VERSION]["clips"].items()
            if row["split"] == split
        }
        root = self.root / V4_VERSION
        candidates = _rows(
            root, self.file(V4_VERSION, CANDIDATES_JSONL), Candidate, split=split
        )
        windows = _rows(root, self.file(V4_VERSION, WINDOWS_JSONL), Window, split=split)
        if len(clips) != CLIPS[split][0] or len(candidates) != sum(
            self.manifests[V4_VERSION]["counts"]["by_split"][split][key]
            for key in ("oracle", "upstream_candidates")
        ):
            raise ValueError(f"Unexpected Meiji membership in {split}")
        return clips, candidates, windows

    def web_partition(self, split: Split) -> list[dict[str, Any]]:
        partition: tuple[Path, list[dict[str, Any]]] = published_web_partition(
            self.root / WEB_VERSION, INPUT_PINS[WEB_VERSION], split
        )
        _, rows = partition
        if len(rows) != CLIPS[split][1]:
            raise ValueError(f"Unexpected Web membership in {split}")
        return rows

    def web_inventory(self) -> dict[str, dict[str, Any]]:
        ledger = checked_json(
            self.web_campaign, self.manifests[WEB_VERSION]["campaign"]["inventory.json"]
        )
        rows = {row["clip_id"]: row for row in ledger["clips"]}
        by_source: dict[str, str] = {}
        if len(rows) != self.manifests[WEB_VERSION]["target_clips"]:
            raise ValueError("Web inventory differs from the frozen campaign")
        for row in rows.values():
            split = row["split"]
            for key in (row["youtube_id"], row["source_video_sha256"]):
                if by_source.setdefault(key, split) != split:
                    raise ValueError(
                        f"Source recording crosses the frozen Web split: {key}"
                    )
        return rows

    def teachers(
        self,
    ) -> tuple[dict[str, Teacher], list[dict[str, Any]], dict[str, Any]]:
        teacher_root = self.root / TEACHER_VERSION
        counts = verify_teacher_release(
            self.root / V4_VERSION, INPUT_PINS[V4_VERSION], teacher_root
        )
        teachers = _rows(
            teacher_root, self.file(TEACHER_VERSION, "teachers.jsonl"), Teacher
        )
        if counts["teachers"] != len(teachers):
            raise ValueError("Unexpected number of reasoning teachers")
        cases = read_jsonl(teacher_root / "cases.jsonl")
        report = checked_json(teacher_root, self.file(TEACHER_VERSION, "report.json"))
        return {teacher.candidate_id: teacher for teacher in teachers}, cases, report


def _examples(
    candidates: list[Candidate],
    windows: list[Window],
    teachers: dict[str, Teacher],
    cases: list[dict[str, Any]],
) -> list[Example]:
    joined = _index(windows)
    if joined.keys() != _index(candidates).keys():
        raise ValueError("Candidate IDs and window IDs differ")
    disputed = {
        (candidate.clip_id, candidate.ground_truth.event_id)
        for candidate in candidates
        if candidate.ground_truth is not None
        and any(
            case["candidate_id"] == candidate.candidate_id
            and case["disposition"] == "label_issue"
            for case in cases
        )
    }
    return [
        make_example(
            candidate,
            joined[candidate.candidate_id],
            teachers.get(candidate.candidate_id),
            label_disputed=candidate.ground_truth is not None
            and (candidate.clip_id, candidate.ground_truth.event_id) in disputed,
        )
        for candidate in candidates
    ]


def _origins(
    partitions: dict[Split, Any], recordings: dict[str, str]
) -> dict[str, ClipOrigin]:
    origins = {}
    for split, partition in partitions.items():
        for clip_id, clip in partition["meiji_clips"].items():
            spans = tuple(SourceSpan(**ref) for ref in clip["source_spans"])
            if not spans or any(
                (row.clip_id, row.split) != (clip_id, split) for row in spans
            ):
                raise ValueError(f"Meiji source spans disagree with {clip_id}")
            if clip_id in origins:
                raise ValueError(f"Repeated clip {clip_id}")
            origins[clip_id] = ClipOrigin(
                split, tuple(recordings[row.recording] for row in spans), spans
            )
        for clip_id, clip in partition["web_clips"].items():
            if clip_id in origins or clip["split"] != split or not clip["youtube_id"]:
                raise ValueError(f"Invalid Web source origin for {clip_id}")
            origins[clip_id] = ClipOrigin(
                split, (clip["source_sha256"],), youtube_id=clip["youtube_id"]
            )
    return origins


def _window_digests(rows: Iterable[Example], *, web: bool) -> dict[str, str]:
    refs: dict[str, str] = {}
    for row in rows:
        if (row.sport == "tennis") != web:
            continue
        for view in row.window.camera_views:
            if refs.setdefault(view.video.path, view.video.sha256) != view.video.sha256:
                raise ValueError(f"Conflicting SHA-256 for {view.video.path}")
    return refs


def _check_web_clip_refs(
    rows: list[dict[str, Any]],
    clips: dict[str, Any],
    inventory: dict[str, dict[str, Any]],
) -> None:
    if {row["clip_id"] for row in rows} != clips.keys():
        raise ValueError("Web window clips differ from the fixed annotation partition")
    for row in rows:
        clip_id = row["clip_id"]
        clip, original = clips[clip_id], inventory[clip_id]
        expected = {
            "split": row["split"],
            "labels_sha256": row["labels"]["sha256"],
            "youtube_id": row["youtube_id"],
            "channel": row["channel"],
            "source_url": original["source_url"],
            "source_sha256": original["source_video_sha256"],
            "prepared_clip_sha256": original["prepared_clip_sha256"],
            "prepared_manifest": {
                "path": original["prepared_manifest"],
                "sha256": original["prepared_manifest_sha256"],
            },
        }
        if any(clip[key] != value for key, value in expected.items()) or (
            clip["split"],
            clip["youtube_id"],
        ) != (original["split"], original["youtube_id"]):
            raise ValueError(
                f"Web clip lineage differs from the pinned inventory: {clip_id}"
            )


def _check_web_labels(
    sources: FrozenInputs,
    split: Split,
    rows: list[Example],
    clips: dict[str, Any],
) -> None:
    by_clip: dict[str, list[Example]] = defaultdict(list)
    for row in rows:
        by_clip[row.candidate.clip_id].append(row)
    for clip_id, examples in by_clip.items():
        window = examples[0].window
        view = window.camera_views[0]
        clock = view.source_clock
        if (
            not isinstance(clock, PresentationClock)
            or view.size != (1280, 720)
            or view.source.sha256 != clips[clip_id]["prepared_clip_sha256"]
        ):
            raise ValueError(
                f"Web window does not refer to the pinned native clock: {clip_id}"
            )
        if any(
            row.window.camera_views[0].source_clock != clock
            or row.window.camera_views[0].source != view.source
            or row.window.original_fps != window.original_fps
            or (row.window.source_start, row.window.source_stop)
            != presentation_span(
                clock, row.candidate.original_frame, DEFAULT_BEFORE_S, DEFAULT_AFTER_S
            )
            for row in examples
        ):
            raise ValueError(f"Web windows disagree on their source clock: {clip_id}")
        expected = from_web_annotation(
            sources.root / WEB_VERSION,
            manifest_sha256=INPUT_PINS[WEB_VERSION],
            clip_id=clip_id,
            split=split,
            fps=window.original_fps,
            frames=window.clip_frames,
            camera_views=(
                SourceView(view.camera_id, view.source, view.source_clock, view.size),
            ),
        )
        if list(expected) != [row.candidate for row in examples]:
            raise ValueError(f"Web candidates differ from the frozen labels: {clip_id}")


def read_partition_examples(
    root: Path, partition: dict[str, Any], split: Split
) -> list[Example]:
    ref = partition["examples"]
    if (
        partition["use"] != SPLIT_USES[split]
        or ref["path"] != f"{split}/examples.jsonl"
    ):
        raise ValueError(f"Unexpected dataset partition: {split}")
    examples = _rows(root, ref, Example)
    if any(row.candidate.split != split for row in examples):
        raise ValueError(f"Candidate is outside its declared {split} partition")
    return examples


@dataclass(frozen=True)
class Release:
    root: Path
    inputs: Path
    manifest: dict[str, Any]

    @classmethod
    def load(cls, root: Path, inputs: Path, sha256: str) -> Release:
        manifest = read_pinned_json(within(root, "manifest.json"), sha256)
        if (
            manifest["schema_version"] != SCHEMA
            or manifest["version"] != VERSION
            or manifest["inputs"] != INPUT_PINS
        ):
            raise ValueError("Unsupported SFT dataset version or input pins")
        return cls(root, inputs, manifest)

    def _split(self, split: Split) -> list[Example]:
        return read_partition_examples(
            self.root, self.manifest["partitions"][split], split
        )

    def training(self, variant: Variant) -> list[Example]:
        if variant not in ("a1", "a2"):
            raise ValueError(f"Unsupported SFT variant: {variant}")
        rows = self._split("train")
        return (
            rows
            if variant == "a1"
            else [row for row in rows if row.teacher is not None]
        )

    def evaluation(self, split: Split) -> list[Example]:
        if split == "train":
            raise ValueError("Evaluation split must be val or test")
        return self._split(split)

    def media_root(self, row: Example, *, for_training: bool) -> Path:
        split = row.candidate.split
        if for_training:
            require_training_split(split)
        root: Path = (
            self.root / split / "web"
            if row.sport == "tennis"
            else self.inputs / V4_VERSION
        )
        return root


def _files(
    partitions: dict[Split, Any], examples: dict[Split, list[Example]]
) -> dict[str, str]:
    files = {}
    for split, rows in examples.items():
        file = partitions[split]["examples"]
        files[file["path"]] = file["sha256"]
        files.update(
            {
                f"{split}/web/{key}": sha
                for key, sha in _window_digests(rows, web=True).items()
            }
        )
    return files


def _sha256sums(files: dict[str, str]) -> str:
    return "".join(f"{files[name]}  {name}\n" for name in sorted(files))


def _v4_exclusions(
    sources: FrozenInputs, partitions: dict[Split, Any]
) -> dict[Split, dict[str, int]]:
    result = {}
    for split, partition in partitions.items():
        counts: Counter[str] = Counter()
        for clip_id in partition["meiji_clips"]:
            document = checked_json(
                sources.root / V4_VERSION,
                sources.file(V4_VERSION, f"labels/{clip_id}.json"),
            )
            for event in document["excluded_events"]:
                reason = (
                    "previously_out_of_point"
                    if event["old_in_point"] is False
                    else "v4_review_exclusion"
                )
                counts[reason] += 1
            counts["unlabelable_intervals"] += len(document["unlabelable"])
        result[split] = dict(counts)
    return result


def read_meiji_recording_hashes(
    match_directory: Path, recording_ids: Iterable[str]
) -> dict[str, str]:
    layout = MatchLayout(match_directory)
    if layout.match_id != MATCH_ID:
        raise ValueError(f"No fixed Meiji recording mapping for {layout.match_id}")
    layout.relative(layout.match_json)
    registration = json.loads(layout.match_json.read_bytes())
    if not isinstance(registration, dict) or registration.get("match_id") != MATCH_ID:
        raise ValueError(f"Match registration ID must be {MATCH_ID}")
    recordings = {}
    for key in sorted(set(recording_ids)):
        path = layout.raw_video(frozen_recording_camera(key))
        layout.relative(path)
        expected = MEIJI_RECORDING_SHA256[key]
        verify_file(path, expected)
        recordings[key] = expected
    return recordings


def assemble(
    sources: FrozenInputs,
    web: Path,
    web_sha256: str,
    match_directory: Path,
    output: Path,
) -> str:
    if output.exists():
        raise FileExistsError(output)
    cache = read_pinned_json(within(web, "manifest.json"), web_sha256)
    if (
        cache["schema"] != WEB_WINDOWS_SCHEMA
        or cache["scope"] != "full"
        or cache["source_manifest_sha256"] != INPUT_PINS[WEB_VERSION]
        or cache["window_seconds"] != [DEFAULT_BEFORE_S, DEFAULT_AFTER_S]
        or cache["counts"] != WEB_EVENTS
    ):
        raise ValueError(
            "The SFT release requires the complete, pinned Web short windows"
        )
    teachers, cases, teacher_report = sources.teachers()
    inventory = sources.web_inventory()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as tmp:
        stage = Path(tmp)
        partitions: dict[Split, Any] = {}
        examples: dict[Split, list[Example]] = {}
        for split in SPLITS:
            clips, candidates, windows = sources.v4(split)
            web_partition = cache["partitions"][split]
            web_clips = web_partition["clips"]
            _check_web_clip_refs(sources.web_partition(split), web_clips, inventory)
            web_rows = _examples(
                _rows(web, web_partition["candidates"], Candidate),
                _rows(web, web_partition["windows"], Window),
                {},
                [],
            )
            if len(web_rows) != WEB_EVENTS[split] or any(
                row.candidate.split != split or row.sport != "tennis"
                for row in web_rows
            ):
                raise ValueError(f"Unexpected Web short-window records in {split}")
            _check_web_labels(sources, split, web_rows, web_clips)
            rows = (
                _examples(
                    candidates,
                    windows,
                    teachers if split == "train" else {},
                    cases if split == "train" else [],
                )
                + web_rows
            )
            examples[split] = rows
            for name, digest in _window_digests(web_rows, web=True).items():
                dest = stage / split / "web" / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                copyfile(within(web / split, name), dest)
                verify_file(dest, digest)
            path = f"{split}/examples.jsonl"
            write_jsonl(
                stage / path,
                (row.model_dump(mode="json", exclude_none=True) for row in rows),
            )
            partitions[split] = {
                "use": SPLIT_USES[split],
                "examples": _asset(stage, path),
                "candidate_count": len(rows),
                "teacher_count": sum(row.teacher is not None for row in rows),
                "meiji_clips": clips,
                "web_clips": web_clips,
            }
            print(f"{split} records={len(rows)}", flush=True)
        recording_ids = {
            ref["recording"]
            for partition in partitions.values()
            for clip in partition["meiji_clips"].values()
            for ref in clip["source_spans"]
        }
        recordings = read_meiji_recording_hashes(match_directory, recording_ids)
        origins = _origins(partitions, recordings)
        isolation = check_isolation(examples, origins, set(teachers))
        web_report = checked_json(
            sources.root / WEB_VERSION, sources.manifests[WEB_VERSION]["report"]
        )
        stats = summarize(
            examples,
            cases,
            teacher_report,
            web_report,
            sources.manifests[WEB_VERSION],
            partitions,
            _v4_exclusions(sources, partitions),
        )
        write_json_atomic(stage / "statistics.json", stats)
        write_json_atomic(stage / "split-isolation.json", isolation)
        (stage / "DATA_CARD.md").write_text(data_card(stats), encoding="utf-8")
        reports = {
            name: _asset(stage, name)
            for name in ("statistics.json", "split-isolation.json", "DATA_CARD.md")
        }
        write_json_atomic(
            stage / "manifest.json",
            {
                "schema_version": SCHEMA,
                "version": VERSION,
                "inputs": INPUT_PINS,
                "web_windows_manifest_sha256": web_sha256,
                "web_encoding": cache["encoding"],
                "partitions": partitions,
                "meiji_recordings": recordings,
                "reports": reports,
            },
        )
        manifest = _asset(stage, "manifest.json")
        files = _files(partitions, examples)
        files.update({asset["path"]: asset["sha256"] for asset in reports.values()})
        files[manifest["path"]] = manifest["sha256"]
        (stage / "SHA256SUMS").write_text(_sha256sums(files), encoding="utf-8")
        stage.rename(output)
    print(f"{manifest['sha256']}  {output / 'manifest.json'}", flush=True)
    return str(manifest["sha256"])


def verify(
    sources: FrozenInputs,
    release: Release,
    sha256: str,
) -> dict[str, Any]:
    partitions = release.manifest["partitions"]
    teachers, cases, _ = sources.teachers()
    inventory = sources.web_inventory()
    examples = {}
    for split in SPLITS:
        rows = release.training("a1") if split == "train" else release.evaluation(split)
        partition = partitions[split]
        if (partition["candidate_count"], partition["teacher_count"]) != (
            len(rows),
            sum(row.teacher is not None for row in rows),
        ):
            raise ValueError(f"Manifest row counts disagree for {split}")
        meiji = [row for row in rows if row.sport == "soft_tennis"]
        web = [row for row in rows if row.sport == "tennis"]
        clips, candidates, windows = sources.v4(split)
        expected = _examples(
            candidates,
            windows,
            teachers if split == "train" else {},
            cases if split == "train" else [],
        )
        if meiji != expected or partitions[split]["meiji_clips"] != clips:
            raise ValueError(f"Meiji membership, labels or windows changed for {split}")
        if len(web) != WEB_EVENTS[split]:
            raise ValueError(f"Web candidate count changed for {split}")
        web_clips = partitions[split]["web_clips"]
        _check_web_clip_refs(sources.web_partition(split), web_clips, inventory)
        _check_web_labels(sources, split, web, web_clips)
        examples[split] = rows
    isolation = check_isolation(
        examples,
        _origins(partitions, release.manifest["meiji_recordings"]),
        set(teachers),
    )
    reports = release.manifest["reports"]
    if isolation != checked_json(release.root, reports["split-isolation.json"]):
        raise ValueError("Split audit does not reproduce the published result")
    files = _files(partitions, examples)
    files.update({asset["path"]: asset["sha256"] for asset in reports.values()})
    files["manifest.json"] = sha256
    checksum_path = within(release.root, "SHA256SUMS")
    if checksum_path.read_text(encoding="utf-8") != _sha256sums(files):
        raise ValueError("SHA256SUMS differs from the release records")
    actual = {
        path.relative_to(release.root).as_posix()
        for path in release.root.rglob("*")
        if path.is_file()
    }
    if actual != {*files, "SHA256SUMS"}:
        raise ValueError("Dataset file membership differs from SHA256SUMS")
    for name, digest in files.items():
        verify_file(within(release.root, name), digest)
    meiji_refs = _window_digests(
        (row for rows in examples.values() for row in rows), web=False
    )
    for name, digest in meiji_refs.items():
        verify_file(within(sources.root / V4_VERSION, name), digest)
    return {
        **isolation,
        "local_files_verified": len(files),
        "meiji_window_files_verified": len(meiji_refs),
        "manifest_sha256": sha256,
        "sha256sums_sha256": sha256_file(checksum_path),
    }
