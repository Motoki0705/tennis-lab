"""Prepare and load mixed A1 (2-4 camera Meiji + Web) + DB-QA prepared caches for M2 SFT."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any

from torch.utils.data import Dataset

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.tasks.event_vlm.camera_layout import VideoLayout, sample_cameras
from src.tasks.event_vlm.db_qa.bundle import (
    load_bundled_video_payloads,
    record_sha256,
    validate_bundle_records,
)
from src.tasks.event_vlm.db_qa.schema import QA_RECORD_ADAPTER, QaRecord
from src.tasks.event_vlm.db_qa.sft_bridge import encode_db_qa_for_sft
from src.tasks.event_vlm.inputs import InputSettings
from src.tasks.event_vlm.schema import require_training_split
from src.tasks.event_vlm.sft.adapters import EncodedChat, ModelAdapter
from src.tasks.event_vlm.sft.chat import Chat, Example, prepare_chat
from src.utils.inference_benchmark_inputs import read_pinned_bytes, read_pinned_json
from src.utils.io import write_json_atomic

from .bundle import load_train_release, training_rows
from .config import training_model_spec
from .prepared import (
    PreparedExample,
    PreparedInputs,
    TensorFile,
    VisionExample,
    _example_path,
    _pad_id,
    _read_tensors,
    _text_entries,
    _write_tensors,
    processor_versions,
    validate_optional_identity,
)

_VISION_KEYS = {"pixel_values_videos", "video_grid_thw"}
_TEXT_KEYS = {"input_ids", "attention_mask", "mm_token_type_ids", "labels"}
_MEIJI_CAMERAS: tuple[str, ...] = ("cam0", "cam1", "cam2", "cam3")
MIXED_CAMERA_SEED = 3696
MIXED_MIN_CAMERAS = 2
MIXED_MAX_CAMERAS = 4


def _meiji_cell_size_for_layout(layout: VideoLayout) -> tuple[int, int]:
    if layout == "separate":
        return (640, 360)
    if layout in ("horizontal_3", "grid_2x2"):
        return (480, 288)
    raise ValueError(f"Unsupported layout: {layout}")


def prepare_mixed_a1_chat(
    row: Example,
    *,
    camera_seed: int,
    min_cameras: int,
    max_cameras: int,
    for_training: bool = True,
) -> Chat:
    if row.sport == "tennis":
        return prepare_chat(row, "a1", for_training=for_training)
    cameras, layout = sample_cameras(
        _MEIJI_CAMERAS,
        key=row.candidate.candidate_id,
        seed=camera_seed,
        min_cameras=min_cameras,
        max_cameras=max_cameras,
    )
    settings = InputSettings(
        before_s=1.0,
        after_s=1.0,
        sample_fps=(8, 1),
        camera_ids=cameras,
        size=_meiji_cell_size_for_layout(layout),
    )
    return prepare_chat(
        row, "a1", for_training=for_training, settings=settings, layout=layout
    )


def _copy_or_link_tensor(
    src_root: Path,
    src_index: int,
    src_entry: TensorFile,
    dst_root: Path,
    dst_index: int,
) -> tuple[str, int]:
    src_path = _example_path(src_root, src_index)
    payload = read_pinned_bytes(src_path, src_entry.sha256)
    if len(payload) != src_entry.bytes:
        raise ValueError(
            f"Existing cache tensor size mismatch for {src_entry.candidate_id}"
        )
    dst_path = _example_path(dst_root, dst_index)
    try:
        os.link(src_path, dst_path)
    except OSError:
        dst_path.write_bytes(payload)
    return src_entry.sha256, src_entry.bytes


def _save_example(
    stage: Path, index: int, example_id: str, encoded: EncodedChat
) -> tuple[VisionExample, PreparedExample]:
    visual = {key: encoded.batch[key] for key in _VISION_KEYS}
    text = {key: encoded.batch[key] for key in _TEXT_KEYS}
    vision_sha, vision_bytes = _write_tensors(stage / "vision", index, visual)
    text_sha, text_bytes = _write_tensors(stage / "tool_call", index, text)
    return (
        VisionExample(
            example_id, vision_sha, vision_bytes, visual["video_grid_thw"].tolist()
        ),
        PreparedExample(example_id, text_sha, text_bytes, encoded.tokens),
    )


def _reuse_example(
    *,
    source: Path,
    source_index: int,
    vision: VisionExample,
    text: PreparedExample,
    stage: Path,
    index: int,
    example_id: str,
) -> tuple[VisionExample, PreparedExample]:
    vision_sha, vision_bytes = _copy_or_link_tensor(
        source / "vision", source_index, vision, stage / "vision", index
    )
    text_sha, text_bytes = _copy_or_link_tensor(
        source / "tool_call", source_index, text, stage / "tool_call", index
    )
    return (
        VisionExample(example_id, vision_sha, vision_bytes, vision.video_grid_thw),
        PreparedExample(example_id, text_sha, text_bytes, text.tokens),
    )


@dataclass(frozen=True)
class MixedEntryMeta:
    example_id: str
    source_kind: str
    question_type: str
    camera_count: int
    layout: str
    cameras: tuple[str, ...]


def _mixed_identity(
    a1_train_sha256: str,
    db_qa_jsonl_sha256: str,
    db_qa_bundle_sha256: str,
    model: str,
) -> dict[str, Any]:
    spec = training_model_spec(model)
    return {
        "schema_version": f"{model.lower()}_mixed_sft.v1",
        "model": spec.repo_id,
        "model_revision": spec.revision,
        "enable_thinking": False,
        "a1_train_manifest_sha256": a1_train_sha256,
        "db_qa_jsonl_sha256": db_qa_jsonl_sha256,
        "db_qa_bundle_sha256": db_qa_bundle_sha256,
        "processor_versions": processor_versions(),
    }


def prepare_mixed_inputs(
    *,
    a1_data_root: Path,
    a1_manifest_sha256: str,
    db_qa_balanced_jsonl: Path,
    db_qa_bundle_dir: Path,
    db_qa_bundle_sha256: str,
    cache: Path,
    output: Path,
    max_length: int = 8192,
    model: str = "M2",
    meiji_camera_seed: int = MIXED_CAMERA_SEED,
    min_cameras: int = MIXED_MIN_CAMERAS,
    max_cameras: int = MIXED_MAX_CAMERAS,
    reuse_web_prepared: tuple[Path, str] | None = None,
) -> dict[str, Any]:
    """Build a unified mixed SFT prepared cache (Web A1 + 2-4cam Meiji A1 + 2-4cam DB QA)."""
    training_model_spec(model)
    if output.exists():
        raise FileExistsError(output)
    started = monotonic()

    db_qa_records: list[tuple[int, QaRecord]] = []
    qa_jsonl = db_qa_balanced_jsonl.read_bytes()
    db_qa_jsonl_sha256 = hashlib.sha256(qa_jsonl).hexdigest()
    for line_idx, line in enumerate(qa_jsonl.decode("utf-8").splitlines()):
        if not line.strip():
            continue
        raw_obj = json.loads(line)
        rec = QA_RECORD_ADAPTER.validate_python(raw_obj.get("record", raw_obj))
        require_training_split(rec.split)
        db_qa_records.append((line_idx, rec))
    if not db_qa_records:
        raise ValueError(f"No train DB QA records found in {db_qa_balanced_jsonl}")
    bundle_manifest = read_pinned_json(
        db_qa_bundle_dir / "manifest.json", db_qa_bundle_sha256
    )
    validate_bundle_records([rec for _, rec in db_qa_records], bundle_manifest)

    release = load_train_release(a1_data_root, a1_manifest_sha256)
    a1_rows = training_rows(release)
    web_prepared = None
    if reuse_web_prepared is not None:
        web_prepared = PreparedInputs(
            *reuse_web_prepared,
            a1_manifest_sha256,
            [row.candidate.candidate_id for row in a1_rows],
            max_length,
            model=model,
            answer_format="tool_call",
        )

    adapter = ModelAdapter.load(model, cache, contact_tool=True)
    pad_id = _pad_id(adapter.inputs, max_length)
    if web_prepared is not None and (
        web_prepared.context_length,
        web_prepared.pad_token_id,
    ) != (adapter.inputs.context_length, pad_id):
        raise ValueError(
            "Web prepared context_length or pad_token_id differs from the processor"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    vision_entries: list[VisionExample] = []
    text_entries: list[PreparedExample] = []
    meta_entries: list[MixedEntryMeta] = []

    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "mixed"
        (stage / "vision").mkdir(parents=True, mode=0o700)
        (stage / "tool_call").mkdir(parents=True, mode=0o700)

        for out_idx, row in enumerate(a1_rows):
            cid = row.candidate.candidate_id
            chat = prepare_mixed_a1_chat(
                row,
                camera_seed=meiji_camera_seed,
                min_cameras=min_cameras,
                max_cameras=max_cameras,
            )
            if row.sport == "tennis" and web_prepared is not None:
                ve, te = _reuse_example(
                    source=web_prepared.text.parent,
                    source_index=out_idx,
                    vision=web_prepared.visual_entries[out_idx],
                    text=web_prepared.entries[out_idx],
                    stage=stage,
                    index=out_idx,
                    example_id=cid,
                )
            else:
                encoded = adapter.encode(
                    chat,
                    release.media_root(row, for_training=True),
                    max_length=max_length,
                    contact_tool=True,
                )
                ve, te = _save_example(stage, out_idx, cid, encoded)
            vision_entries.append(ve)
            text_entries.append(te)
            cameras = tuple(view.camera_id for view in chat.plan.views)
            meta_entries.append(
                MixedEntryMeta(
                    cid,
                    "web_a1" if row.sport == "tennis" else "meiji_a1_multicam",
                    "contact_classification",
                    len(cameras),
                    chat.layout,
                    cameras,
                )
            )

        encoded_qa_cache: dict[str, tuple[int, VisionExample, PreparedExample]] = {}
        for out_idx, (line_idx, rec) in enumerate(db_qa_records, start=len(a1_rows)):
            example_id = f"dbqa:{line_idx:05d}:{rec.variant_id}"
            cache_key = record_sha256(rec)
            if (cached := encoded_qa_cache.get(cache_key)) is not None:
                src_idx, src_ve, src_te = cached
                ve, te = _reuse_example(
                    source=stage,
                    source_index=src_idx,
                    vision=src_ve,
                    text=src_te,
                    stage=stage,
                    index=out_idx,
                    example_id=example_id,
                )
            else:
                payloads = load_bundled_video_payloads(
                    rec, db_qa_bundle_dir, bundle_manifest
                )
                encoded = encode_db_qa_for_sft(
                    rec,
                    adapter,
                    payloads,
                    max_length=max_length,
                    contact_tool=(rec.answer.answer_type == "contact_a1"),
                )
                ve, te = _save_example(stage, out_idx, example_id, encoded)
                encoded_qa_cache[cache_key] = (out_idx, ve, te)

            vision_entries.append(ve)
            text_entries.append(te)
            meta_entries.append(
                MixedEntryMeta(
                    example_id,
                    "db_qa",
                    rec.question_type,
                    len(rec.window.camera_ids),
                    rec.window.layout,
                    rec.window.camera_ids,
                )
            )

        ident = _mixed_identity(
            a1_manifest_sha256, db_qa_jsonl_sha256, db_qa_bundle_sha256, model
        )
        vision_manifest = stage / "vision" / "manifest.json"
        write_json_atomic(
            vision_manifest,
            {
                **ident,
                "content": "vision",
                "examples": [asdict(e) for e in vision_entries],
            },
        )
        vision_sha = sha256_file(vision_manifest)

        text_manifest = stage / "tool_call" / "manifest.json"
        write_json_atomic(
            text_manifest,
            {
                **ident,
                "content": "tool_call",
                "vision_manifest_sha256": vision_sha,
                "answer_format": "tool_call",
                "context_length": adapter.inputs.context_length,
                "pad_token_id": pad_id,
                "max_length": max_length,
                "db_qa_bundle_schema_version": bundle_manifest["schema_version"],
                "meiji_camera_seed": meiji_camera_seed,
                "meiji_min_cameras": min_cameras,
                "meiji_max_cameras": max_cameras,
                "examples": [asdict(e) for e in text_entries],
                "metadata": [asdict(m) for m in meta_entries],
            },
        )
        text_sha = sha256_file(text_manifest)

        receipt = {
            "manifest_sha256": text_sha,
            "vision_manifest_sha256": vision_sha,
            "a1_train_manifest_sha256": a1_manifest_sha256,
            "db_qa_jsonl_sha256": db_qa_jsonl_sha256,
            "db_qa_bundle_sha256": db_qa_bundle_sha256,
            "examples": len(text_entries),
            "source_counts": dict(
                sorted(Counter(m.source_kind for m in meta_entries).items())
            ),
            "layout_counts": dict(
                sorted(Counter(m.layout for m in meta_entries).items())
            ),
            "camera_counts": dict(
                sorted(Counter(str(m.camera_count) for m in meta_entries).items())
            ),
            "tokens": sum(e.tokens.total for e in text_entries),
            "visual_tokens": sum(e.tokens.video for e in text_entries),
            "supervised_tokens": sum(e.tokens.output for e in text_entries),
            "max_tokens": max(e.tokens.total for e in text_entries),
            "min_tokens": min(e.tokens.total for e in text_entries),
            "vision_bytes": sum(e.bytes for e in vision_entries),
            "text_bytes": sum(e.bytes for e in text_entries),
            "elapsed_seconds": monotonic() - started,
        }
        write_json_atomic(stage / "tool_call" / "receipt.json", receipt)
        stage.rename(output)
    return receipt


class MixedPreparedInputs(Dataset[EncodedChat]):
    """Load a pinned mixed SFT cache, optionally requiring its preparation length."""

    def __init__(
        self,
        root: Path,
        sha256: str,
        max_length: int | None,
        *,
        a1_train_manifest_sha256: str,
        model: str = "M2",
    ) -> None:
        self.revision = training_model_spec(model).revision
        self.text = root / "tool_call"
        manifest = read_pinned_json(self.text / "manifest.json", sha256)
        identity = {
            "schema_version": f"{model.lower()}_mixed_sft.v1",
            "model_revision": self.revision,
            "a1_train_manifest_sha256": a1_train_manifest_sha256,
            "processor_versions": processor_versions(),
        }
        settings: dict[str, Any] = {
            **identity,
            "answer_format": "tool_call",
        }
        prepared_max_length = manifest["max_length"]
        if type(prepared_max_length) is not int or prepared_max_length < 1:
            raise ValueError("Mixed manifest max_length must be a positive integer")
        if max_length is not None:
            settings["max_length"] = max_length
        for key, expected in settings.items():
            if manifest.get(key) != expected:
                raise ValueError(f"Mixed manifest {key} mismatch")
        validate_optional_identity(manifest, model, a1_train_manifest_sha256)

        self.vision = root / "vision"
        vis_manifest = read_pinned_json(
            self.vision / "manifest.json", manifest["vision_manifest_sha256"]
        )
        for key, expected in identity.items():
            if vis_manifest.get(key) != expected:
                raise ValueError(f"Mixed vision manifest {key} mismatch")
        validate_optional_identity(vis_manifest, model, a1_train_manifest_sha256)
        self.visual_entries = [VisionExample(**e) for e in vis_manifest["examples"]]
        self.entries = _text_entries(manifest)
        if [e.candidate_id for e in self.visual_entries] != [
            e.candidate_id for e in self.entries
        ]:
            raise ValueError("Mixed vision and text example order mismatch")
        self.context_length: int = manifest["context_length"]
        self.pad_token_id: int = manifest["pad_token_id"]
        self.manifest: dict[str, Any] = manifest

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> EncodedChat:
        entry = self.entries[index]
        text = _read_tensors(self.text, index, entry)
        vision = _read_tensors(self.vision, index, self.visual_entries[index])
        return EncodedChat(
            entry.candidate_id,
            self.revision,
            self.context_length,
            {**text, **vision},
            entry.tokens,
        )
