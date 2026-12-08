"""Unit tests for DB QA media bundling and mixed SFT prepared inputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest
import torch

from src.tasks.event_vlm.db_qa import sha256_file_stream
from src.tasks.event_vlm.db_qa.bundle import (
    load_bundled_video_payloads,
    pack_db_qa_media_bundle,
)
from src.tasks.event_vlm.db_qa.schema import (
    AnswerSpec,
    CameraOriginSpec,
    DbQaRecord,
    EvidenceRef,
    SplitName,
    VideoWindowSpec,
)
from src.tasks.event_vlm.sft.training.mixed import MixedPreparedInputs, _write_tensors

_FAKE_SHA = "a" * 64


def _make_db_qa_record(
    *,
    split: SplitName = "train",
    media_sha256: dict[str, str] | None = None,
) -> DbQaRecord:
    camera_ids = ("cam0", "cam1", "cam2", "cam3")
    origins = {
        f"cam{i}": CameraOriginSpec(
            camera_id=f"cam{i}",
            offset_sec=float(i),
            source_fps=10.0,
            source_frame_start=i * 10,
            source_frame_end=i * 10 + 9,
        )
        for i in range(4)
    }
    spans = {f"cam{i}": (i * 10, i * 10 + 9) for i in range(4)}
    window = VideoWindowSpec(
        clip_id="video_000/clip_000",
        start_frame=0,
        stop_frame=10,
        start_global_sec=0.0,
        stop_global_sec=1.0,
        extends_beyond_clip_end=False,
        next_clip_guard_sec=None,
        fps=10.0,
        sampling_mode="uniform",
        sample_frames=(2, 5, 8),
        sample_relative_sec=(0.2, 0.5, 0.8),
        camera_ids=camera_ids,
        camera_origins=origins,
        camera_physical_frame_spans=spans,
        layout="grid_2x2",
        cell_size=(16, 16),
        composed_size=(32, 32),
        estimated_video_tokens=64,
    )
    return DbQaRecord(
        question_id=f"q_{split}_001",
        variant_id=f"v_{split}_001",
        question_type="contact_classification",
        split=split,
        dataset_id="meiji_4cam",
        video_id="video_000",
        clip_id="video_000/clip_000",
        match_point_key="p001",
        target_frames=(5,),
        question="Classify the ball contact at t=0.5s.",
        answer=AnswerSpec(
            answer_type="contact_a1",
            value={"status": "resolved", "kind": "shot", "subtype": "serve_overhead"},
            answer_bucket="shot/serve_overhead",
        ),
        window=window,
        evidence=(
            EvidenceRef(
                table="ball_events",
                row_id=1001,
                role="anchor",
                provenance="annotation",
            ),
        ),
        provenance_tier="tier1_direct",
        provenance_tags=("annotation",),
        snapshot_sha256=_FAKE_SHA,
        v4_manifest_sha256=_FAKE_SHA,
        gt_release_sha256=None,
        media_sha256=media_sha256 or {},
    )


def _write_color_mp4(path: Path, frame_colors: list[tuple[int, int, int]], fps: int = 10) -> None:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = 16
        stream.height = 16
        stream.pix_fmt = "yuv420p"
        for rgb in frame_colors:
            arr: np.ndarray[Any, Any] = np.zeros((16, 16, 3), dtype=np.uint8)
            arr[:, :, 0] = rgb[0]
            arr[:, :, 1] = rgb[1]
            arr[:, :, 2] = rgb[2]
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def test_pack_and_load_db_qa_media_bundle_sync_and_tamper_check(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    red = (210, 30, 30)
    blue = (30, 30, 210)
    green = (30, 210, 30)
    _write_color_mp4(raw_dir / "cam0.mp4", [red] * 12, fps=10)
    _write_color_mp4(raw_dir / "cam1.mp4", [blue] * 10 + [red] * 12, fps=10)
    _write_color_mp4(raw_dir / "cam2.mp4", [green] * 20 + [red] * 12, fps=10)
    _write_color_mp4(raw_dir / "cam3.mp4", [blue] * 30 + [red] * 12, fps=10)
    media_sha = {f"cam{i}": sha256_file_stream(raw_dir / f"cam{i}.mp4") for i in range(4)}

    recs = [_make_db_qa_record(split="train", media_sha256=media_sha)]
    assert recs

    bundle_dir = tmp_path / "bundle"
    manifest = pack_db_qa_media_bundle(recs, raw_dir, bundle_dir, allowed_splits=("train",))
    assert manifest["unique_variants"] == len({r.variant_id for r in recs})

    for rec in recs:
        payloads = load_bundled_video_payloads(rec, bundle_dir, manifest)
        expected_w, expected_h = rec.window.composed_size
        assert payloads[0].frames.shape[1:] == (expected_h, expected_w, 3)
        # All synced cameras decode RED (R > 150, B < 80) despite different offsets!
        assert float(payloads[0].frames[:, :, :, 0].mean()) > 150.0
        assert float(payloads[0].frames[:, :, :, 2].mean()) < 80.0

    # Tampered file must fail SHA-256 verification.
    first_entry = next(iter(manifest["entries"].values()))
    (bundle_dir / first_entry["path"]).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_bundled_video_payloads(recs[0], bundle_dir, manifest)

    # Test split is strictly rejected.
    with pytest.raises(ValueError, match="test split is strictly forbidden"):
        pack_db_qa_media_bundle(recs, raw_dir, tmp_path / "bad_bundle", allowed_splits=("test",))


def test_mixed_prepared_inputs_loader(tmp_path: Path) -> None:
    root = tmp_path / "mixed_cache"
    (root / "vision").mkdir(parents=True)
    (root / "tool_call").mkdir(parents=True)

    v_tensors = {
        "pixel_values_videos": torch.zeros((4, 8), dtype=torch.float32),
        "video_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
    }
    t_tensors = {
        "input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 1, 1]], dtype=torch.long),
        "mm_token_type_ids": torch.tensor([[0, 0, 0, 0]], dtype=torch.long),
        "labels": torch.tensor([[-100, -100, 3, 4]], dtype=torch.long),
    }
    v_sha, v_bytes = _write_tensors(root / "vision", 0, v_tensors)
    t_sha, t_bytes = _write_tensors(root / "tool_call", 0, t_tensors)

    rev = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    v_manifest_path = root / "vision" / "manifest.json"
    v_manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "m2_mixed_sft.v1",
                "model_revision": rev,
                "examples": [
                    {
                        "candidate_id": "dbqa:00000:test",
                        "sha256": v_sha,
                        "bytes": v_bytes,
                        "video_grid_thw": [[1, 2, 2]],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    v_manifest_sha = sha256_file_stream(v_manifest_path)

    t_manifest_path = root / "tool_call" / "manifest.json"
    t_manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "m2_mixed_sft.v1",
                "model_revision": rev,
                "vision_manifest_sha256": v_manifest_sha,
                "max_length": 8192,
                "context_length": 262144,
                "pad_token_id": 0,
                "examples": [
                    {
                        "candidate_id": "dbqa:00000:test",
                        "sha256": t_sha,
                        "bytes": t_bytes,
                        "tokens": {
                            "total": 4,
                            "image": 0,
                            "video": 1,
                            "text": 1,
                            "output": 2,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    t_manifest_sha = sha256_file_stream(t_manifest_path)

    ds = MixedPreparedInputs(root, t_manifest_sha, 8192, model="M2")
    assert len(ds) == 1
    item = ds[0]
    assert item.candidate_id == "dbqa:00000:test"
    assert item.tokens.output == 2
    assert set(item.batch.keys()) == set(v_tensors.keys()) | set(t_tensors.keys())


def test_eval_vllm_helpers_and_split_guard(tmp_path: Path) -> None:
    from src.tasks.event_vlm.db_qa.eval_vllm import (
        build_vllm_qa_messages,
        extract_contact_tool_answer,
        load_val_records,
    )
    from src.tasks.event_vlm.vlm_inputs import VideoFrames

    raw = '<tool_call>\n{"name": "submit_contact", "arguments": {"status": "contact", "kind": "shot", "subtype": "fh_topspin"}}\n</tool_call>'
    assert (
        extract_contact_tool_answer(raw)
        == '{"status":"contact","kind":"shot","subtype":"fh_topspin"}'
    )
    assert extract_contact_tool_answer("near") == "near"

    val_rec = _make_db_qa_record(split="val")
    val_path = tmp_path / "val.jsonl"
    val_path.write_text(val_rec.model_dump_json() + "\n", encoding="utf-8")
    loaded = load_val_records(val_path)
    assert len(loaded) == 1
    assert loaded[0].question_id == val_rec.question_id

    test_rec = val_rec.model_copy(update={"split": "test"})
    bad_path = tmp_path / "bad.jsonl"
    bad_path.write_text(test_rec.model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="val"):
        load_val_records(bad_path)

    vf = VideoFrames(
        np.zeros((2, 16, 16, 3), dtype=np.uint8), fps=2.0, frame_indices=(0, 15)
    )
    msgs = build_vllm_qa_messages(val_rec, (vf,))
    assert msgs[0]["role"] == "user"
    assert msgs[0]["content"][0]["type"] == "video_url"
    assert msgs[0]["content"][1]["text"] == val_rec.question

    xml_raw = (
        "<tool_call>\n<function=submit_contact>\n"
        "<parameter=status>\nresolved\n</parameter>\n"
        "<parameter=kind>\nshot\n</parameter>\n"
        "<parameter=subtype>\nserve_overhead\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    assert (
        extract_contact_tool_answer(xml_raw)
        == '{"status":"resolved","kind":"shot","subtype":"serve_overhead"}'
    )


def test_pass_at_k_estimator_and_scoring() -> None:
    from src.tasks.event_vlm.evaluation.pass_at_k import (
        compute_pass_at_k,
        score_pass_at_k_rows,
    )

    assert compute_pass_at_k(16, 0, 16) == 0.0
    assert compute_pass_at_k(16, 1, 16) == 1.0
    assert pytest.approx(compute_pass_at_k(16, 8, 1)) == 0.5

    ok_xml = (
        "<tool_call>\n<function=submit_contact>\n"
        "<parameter=status>\nresolved\n</parameter>\n"
        "<parameter=kind>\nshot\n</parameter>\n"
        "<parameter=subtype>\ngroundstroke_forehand\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    wrong_sub_xml = (
        "<tool_call>\n<function=submit_contact>\n"
        "<parameter=status>\nresolved\n</parameter>\n"
        "<parameter=kind>\nshot\n</parameter>\n"
        "<parameter=subtype>\ngroundstroke_backhand\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    rows = [
        {
            "candidate_id": "c1",
            "source": "web_annotation",
            "gt_status": "resolved",
            "gt_kind": "shot",
            "gt_subtype": "groundstroke_forehand",
            "samples": [ok_xml] + [wrong_sub_xml] * 15,
        }
    ]
    report = score_pass_at_k_rows(rows, ks=(1, 4, 16))
    web = report["by_source"]["web_annotation"]
    assert web["kind"]["pass@1"] == 1.0
    assert web["subtype"]["pass@1"] == pytest.approx(1 / 16, abs=1e-5)
    assert web["subtype"]["pass@16"] == 1.0
    assert web["subtype"]["majority_vote"] == 0.0


def test_db_qa_eval_vllm_accepts_verified_merged_checkpoint_without_metadata(
    tmp_path: Path,
) -> None:
    from src.tasks.event_vlm.db_qa.eval_vllm import resolve_eval_model_source
    from src.tasks.event_vlm.evaluation import model_files
    from src.tasks.event_vlm.vlm_inputs import MODEL_SPECS

    spec_m2 = MODEL_SPECS["M2"]
    spec_m4 = MODEL_SPECS["M4"]
    snapshot = (
        tmp_path
        / "hf"
        / ("models--" + str(spec_m2.repo_id).replace("/", "--"))
        / "snapshots"
        / str(spec_m2.revision)
    )
    snapshot.mkdir(parents=True)
    cfg = '{"model_type": "qwen3_5", "text_config": {"hidden_size": 2560}}'
    (snapshot / "config.json").write_text(cfg, encoding="utf-8")

    # Verified merged HF directory without merged_checkpoint.json (e.g., #3585 baseline)
    legacy_ckpt = tmp_path / "legacy-merged"
    legacy_ckpt.mkdir()
    (legacy_ckpt / "config.json").write_text(cfg, encoding="utf-8")
    (legacy_ckpt / "model.safetensors").write_bytes(b"weights")

    # Strict default in model_source still requires merged_checkpoint.json.
    with pytest.raises(ValueError, match="missing base model metadata"):
        model_files.model_source(snapshot, legacy_ckpt, model="M2")

    # DB QA eval_vllm accepts the verified local HF merged directory.
    assert resolve_eval_model_source(snapshot, legacy_ckpt, model="M2") == legacy_ckpt
    assert resolve_eval_model_source(snapshot, None, model="M2") == snapshot

    # Missing *.safetensors weights is rejected (no silent fallback).
    no_weights = tmp_path / "no-weights"
    no_weights.mkdir()
    (no_weights / "config.json").write_text(cfg, encoding="utf-8")
    with pytest.raises(ValueError, match=r"\*\.safetensors"):
        resolve_eval_model_source(snapshot, no_weights, model="M2")

    # Architecture mismatch is still rejected.
    wrong_arch = tmp_path / "wrong-arch"
    wrong_arch.mkdir()
    (wrong_arch / "config.json").write_text(
        '{"model_type": "qwen3_5", "text_config": {"hidden_size": 5120}}',
        encoding="utf-8",
    )
    (wrong_arch / "model.safetensors").write_bytes(b"weights")
    with pytest.raises(ValueError, match="architecture differs"):
        resolve_eval_model_source(snapshot, wrong_arch, model="M2")

    # Unmerged PEFT adapter is still rejected.
    adapter_dir = tmp_path / "peft-adapter"
    adapter_dir.mkdir()
    (adapter_dir / "config.json").write_text(cfg, encoding="utf-8")
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter_dir / "model.safetensors").write_bytes(b"weights")
    with pytest.raises(ValueError, match="Merge the PEFT adapter"):
        resolve_eval_model_source(snapshot, adapter_dir, model="M2")

    # If merged_checkpoint.json IS present, wrong metadata is still rejected.
    wrong_meta = tmp_path / "wrong-meta"
    wrong_meta.mkdir()
    (wrong_meta / "config.json").write_text(cfg, encoding="utf-8")
    (wrong_meta / "model.safetensors").write_bytes(b"weights")
    (wrong_meta / model_files.MERGED_CHECKPOINT_METADATA).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "base_model": spec_m4.repo_id,
                "base_revision": spec_m4.revision,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="base model or revision differs"):
        resolve_eval_model_source(snapshot, wrong_meta, model="M2")
