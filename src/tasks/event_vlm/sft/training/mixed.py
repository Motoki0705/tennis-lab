"""Prepare and load mixed A1 (2-4 camera Meiji + Web) + DB-QA prepared caches for M2 SFT."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any

from safetensors.torch import load, save
from torch import Tensor
from torch.utils.data import Dataset

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.tasks.event_vlm.camera_layout import VideoLayout, sample_cameras
from src.tasks.event_vlm.db_qa.bundle import load_bundled_video_payloads
from src.tasks.event_vlm.db_qa.schema import QA_RECORD_ADAPTER, QaRecord
from src.tasks.event_vlm.db_qa.sft_bridge import encode_db_qa_for_sft
from src.tasks.event_vlm.inputs import InputSettings
from src.tasks.event_vlm.schema import require_training_split
from src.tasks.event_vlm.sft.adapters import ChatTokens, EncodedChat, ModelAdapter
from src.tasks.event_vlm.sft.chat import prepare_chat
from src.utils.inference_benchmark_inputs import read_pinned_bytes, read_pinned_json
from src.utils.io import write_json_atomic

from .bundle import load_train_release, training_rows
from .config import training_model_spec
from .prepared import PreparedExample, TensorFile, VisionExample

_VISION_KEYS = {"pixel_values_videos", "video_grid_thw"}
_TEXT_KEYS = {"input_ids", "attention_mask", "mm_token_type_ids", "labels"}
_MEIJI_CAMERAS: tuple[str, ...] = ("cam0", "cam1", "cam2", "cam3")


def _meiji_cell_size_for_layout(layout: VideoLayout) -> tuple[int, int]:
    if layout == "separate":
        return (640, 360)
    if layout in ("horizontal_3", "grid_2x2"):
        return (480, 288)
    raise ValueError(f"Unsupported layout: {layout}")


def _write_tensors(
    root: Path, index: int, tensors: dict[str, Tensor]
) -> tuple[str, int]:
    payload = save({name: tensor.contiguous() for name, tensor in tensors.items()})
    (root / f"{index:06d}.safetensors").write_bytes(payload)
    return hashlib.sha256(payload).hexdigest(), len(payload)


def _read_tensors(root: Path, index: int, entry: TensorFile) -> dict[str, Tensor]:
    payload = read_pinned_bytes(root / f"{index:06d}.safetensors", entry.sha256)
    if len(payload) != entry.bytes:
        raise ValueError(f"Prepared tensor size mismatch for {entry.candidate_id}")
    tensors: dict[str, Tensor] = load(payload)
    return tensors


def _copy_or_link_tensor(
    src_root: Path,
    src_index: int,
    src_entry: TensorFile,
    dst_root: Path,
    dst_index: int,
) -> tuple[str, int]:
    src_path = src_root / f"{src_index:06d}.safetensors"
    payload = read_pinned_bytes(src_path, src_entry.sha256)
    if len(payload) != src_entry.bytes:
        raise ValueError(f"Existing cache tensor size mismatch for {src_entry.candidate_id}")
    dst_path = dst_root / f"{dst_index:06d}.safetensors"
    try:
        os.link(src_path, dst_path)
    except OSError:
        dst_path.write_bytes(payload)
    return src_entry.sha256, src_entry.bytes


@dataclass(frozen=True)
class MixedEntryMeta:
    example_id: str
    source_kind: str
    question_type: str
    camera_count: int
    layout: str


def _mixed_identity(
    a1_train_sha256: str,
    db_qa_jsonl_sha256: str,
    db_qa_bundle_sha256: str,
    model: str,
) -> dict[str, Any]:
    return {
        "schema_version": f"{model.lower()}_mixed_sft.v1",
        "model_revision": training_model_spec(model).revision,
        "a1_train_manifest_sha256": a1_train_sha256,
        "db_qa_jsonl_sha256": db_qa_jsonl_sha256,
        "db_qa_bundle_sha256": db_qa_bundle_sha256,
        "processor_versions": {
            name: version(name)
            for name in ("transformers", "huggingface-hub", "tokenizers", "numpy", "av")
        },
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
    meiji_camera_seed: int = 3696,
    min_cameras: int = 2,
    max_cameras: int = 4,
    reuse_web_prepared: tuple[Path, str] | None = None,
) -> dict[str, Any]:
    """Build a unified mixed SFT prepared cache (Web A1 + 2-4cam Meiji A1 + 2-4cam DB QA)."""
    training_model_spec(model)
    if output.exists():
        raise FileExistsError(output)
    started = monotonic()

    release = load_train_release(a1_data_root, a1_manifest_sha256)
    a1_rows = training_rows(release)

    # Optionally reuse verified Web A1 tensors from existing prepared cache.
    web_reuse_map: dict[str, tuple[int, VisionExample, PreparedExample]] = {}
    web_reuse_root: Path | None = None
    if reuse_web_prepared is not None:
        web_reuse_root, text_sha = reuse_web_prepared
        text_manifest = read_pinned_json(
            web_reuse_root / "tool_call" / "manifest.json", text_sha
        )
        vis_manifest = read_pinned_json(
            web_reuse_root / "vision" / "manifest.json",
            text_manifest["vision_manifest_sha256"],
        )
        for idx, (ve, te) in enumerate(
            zip(vis_manifest["examples"], text_manifest["examples"], strict=True)
        ):
            web_reuse_map[te["candidate_id"]] = (
                idx,
                VisionExample(**ve),
                PreparedExample(
                    te["candidate_id"], te["sha256"], te["bytes"], ChatTokens(**te["tokens"])
                ),
            )

    # Load balanced DB QA train records (strictly split=='train').
    db_qa_jsonl_sha256 = sha256_file(db_qa_balanced_jsonl)
    db_qa_records: list[tuple[int, QaRecord]] = []
    for line_idx, line in enumerate(
        db_qa_balanced_jsonl.read_text(encoding="utf-8").splitlines()
    ):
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

    adapter = ModelAdapter.load(model, cache, contact_tool=True)
    pad_id = adapter.inputs.tokenizer.pad_token_id
    if type(pad_id) is not int or not 1 <= max_length <= adapter.inputs.context_length:
        raise ValueError("Invalid pad_token_id or max_length")

    output.parent.mkdir(parents=True, exist_ok=True)
    vision_entries: list[VisionExample] = []
    text_entries: list[PreparedExample] = []
    meta_entries: list[MixedEntryMeta] = []

    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "mixed"
        (stage / "vision").mkdir(parents=True, mode=0o700)
        (stage / "tool_call").mkdir(parents=True, mode=0o700)

        out_idx = 0

        # 1. Existing A1 train rows (Web reused/1-cam, Meiji resampled 2-4 cams).
        for row in a1_rows:
            cid = row.candidate.candidate_id
            if row.sport == "tennis":
                if web_reuse_root is not None and cid in web_reuse_map:
                    src_idx, src_ve, src_te = web_reuse_map[cid]
                    v_sha, v_bytes = _copy_or_link_tensor(
                        web_reuse_root / "vision", src_idx, src_ve, stage / "vision", out_idx
                    )
                    t_sha, t_bytes = _copy_or_link_tensor(
                        web_reuse_root / "tool_call", src_idx, src_te, stage / "tool_call", out_idx
                    )
                    vision_entries.append(
                        VisionExample(cid, v_sha, v_bytes, src_ve.video_grid_thw)
                    )
                    text_entries.append(
                        PreparedExample(cid, t_sha, t_bytes, src_te.tokens)
                    )
                else:
                    chat = prepare_chat(row, "a1", for_training=True)
                    encoded = adapter.encode(
                        chat,
                        release.media_root(row, for_training=True),
                        max_length=max_length,
                        contact_tool=True,
                    )
                    v_tensors = {k: encoded.batch[k] for k in _VISION_KEYS}
                    t_tensors = {k: encoded.batch[k] for k in _TEXT_KEYS}
                    v_sha, v_bytes = _write_tensors(stage / "vision", out_idx, v_tensors)
                    t_sha, t_bytes = _write_tensors(stage / "tool_call", out_idx, t_tensors)
                    vision_entries.append(
                        VisionExample(
                            cid, v_sha, v_bytes, v_tensors["video_grid_thw"].tolist()
                        )
                    )
                    text_entries.append(PreparedExample(cid, t_sha, t_bytes, encoded.tokens))
                meta_entries.append(
                    MixedEntryMeta(cid, "web_a1", "contact_classification", 1, "separate")
                )
            else:
                cams, layout = sample_cameras(
                    _MEIJI_CAMERAS,
                    key=cid,
                    seed=meiji_camera_seed,
                    min_cameras=min_cameras,
                    max_cameras=max_cameras,
                )
                settings = InputSettings(
                    before_s=1.0,
                    after_s=1.0,
                    sample_fps=(8, 1),
                    camera_ids=cams,
                    size=_meiji_cell_size_for_layout(layout),
                )
                chat = prepare_chat(
                    row, "a1", for_training=True, settings=settings, layout=layout
                )
                encoded = adapter.encode(
                    chat,
                    release.media_root(row, for_training=True),
                    max_length=max_length,
                    contact_tool=True,
                )
                v_tensors = {k: encoded.batch[k] for k in _VISION_KEYS}
                t_tensors = {k: encoded.batch[k] for k in _TEXT_KEYS}
                v_sha, v_bytes = _write_tensors(stage / "vision", out_idx, v_tensors)
                t_sha, t_bytes = _write_tensors(stage / "tool_call", out_idx, t_tensors)
                vision_entries.append(
                    VisionExample(cid, v_sha, v_bytes, v_tensors["video_grid_thw"].tolist())
                )
                text_entries.append(PreparedExample(cid, t_sha, t_bytes, encoded.tokens))
                meta_entries.append(
                    MixedEntryMeta(
                        cid, "meiji_a1_multicam", "contact_classification", len(cams), layout
                    )
                )
            out_idx += 1

        # 2. Balanced DB QA train records (cache encoded tensors by variant_id for fast repeats).
        encoded_qa_cache: dict[str, tuple[int, VisionExample, PreparedExample]] = {}
        for line_idx, rec in db_qa_records:
            example_id = f"dbqa:{line_idx:05d}:{rec.variant_id}"
            if rec.variant_id in encoded_qa_cache:
                src_idx, src_ve, src_te = encoded_qa_cache[rec.variant_id]
                v_sha, v_bytes = _copy_or_link_tensor(
                    stage / "vision", src_idx, src_ve, stage / "vision", out_idx
                )
                t_sha, t_bytes = _copy_or_link_tensor(
                    stage / "tool_call", src_idx, src_te, stage / "tool_call", out_idx
                )
                vision_entries.append(
                    VisionExample(example_id, v_sha, v_bytes, src_ve.video_grid_thw)
                )
                text_entries.append(
                    PreparedExample(example_id, t_sha, t_bytes, src_te.tokens)
                )
            else:
                payloads = load_bundled_video_payloads(rec, db_qa_bundle_dir, bundle_manifest)
                encoded = encode_db_qa_for_sft(
                    rec,
                    adapter,
                    payloads,
                    max_length=max_length,
                    contact_tool=(rec.answer.answer_type == "contact_a1"),
                )
                v_tensors = {k: encoded.batch[k] for k in _VISION_KEYS}
                t_tensors = {k: encoded.batch[k] for k in _TEXT_KEYS}
                v_sha, v_bytes = _write_tensors(stage / "vision", out_idx, v_tensors)
                t_sha, t_bytes = _write_tensors(stage / "tool_call", out_idx, t_tensors)
                ve = VisionExample(
                    example_id, v_sha, v_bytes, v_tensors["video_grid_thw"].tolist()
                )
                te = PreparedExample(example_id, t_sha, t_bytes, encoded.tokens)
                vision_entries.append(ve)
                text_entries.append(te)
                encoded_qa_cache[rec.variant_id] = (out_idx, ve, te)

            meta_entries.append(
                MixedEntryMeta(
                    example_id,
                    "db_qa",
                    rec.question_type,
                    len(rec.window.camera_ids),
                    rec.window.layout,
                )
            )
            out_idx += 1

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
            "source_counts": dict(sorted(Counter(m.source_kind for m in meta_entries).items())),
            "layout_counts": dict(sorted(Counter(m.layout for m in meta_entries).items())),
            "camera_counts": dict(
                sorted(Counter(str(m.camera_count) for m in meta_entries).items())
            ),
            "tokens": sum(e.tokens.total for e in text_entries),
            "visual_tokens": sum(e.tokens.video for e in text_entries),
            "supervised_tokens": sum(e.tokens.output for e in text_entries),
            "max_tokens": max(e.tokens.total for e in text_entries),
            "vision_bytes": sum(e.bytes for e in vision_entries),
            "text_bytes": sum(e.bytes for e in text_entries),
            "elapsed_seconds": monotonic() - started,
        }
        write_json_atomic(stage / "tool_call" / "receipt.json", receipt)
        stage.rename(output)
    return receipt


class MixedPreparedInputs(Dataset[EncodedChat]):
    """Drop-in Dataset[EncodedChat] loader for unified mixed SFT prepared caches."""

    def __init__(
        self,
        root: Path,
        sha256: str,
        max_length: int,
        *,
        model: str = "M2",
    ) -> None:
        self.revision = training_model_spec(model).revision
        self.text = root / "tool_call"
        manifest = read_pinned_json(self.text / "manifest.json", sha256)
        if manifest.get("schema_version") != f"{model.lower()}_mixed_sft.v1":
            raise ValueError(
                f"Mixed manifest schema mismatch: {manifest.get('schema_version')}"
            )
        if manifest.get("model_revision") != self.revision:
            raise ValueError("Mixed manifest model_revision mismatch")
        if manifest.get("max_length") != max_length:
            raise ValueError("Mixed manifest max_length mismatch")

        self.vision = root / "vision"
        vis_manifest = read_pinned_json(
            self.vision / "manifest.json", manifest["vision_manifest_sha256"]
        )
        self.visual_entries = [VisionExample(**e) for e in vis_manifest["examples"]]
        self.entries = [
            PreparedExample(
                row["candidate_id"], row["sha256"], row["bytes"], ChatTokens(**row["tokens"])
            )
            for row in manifest["examples"]
        ]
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
