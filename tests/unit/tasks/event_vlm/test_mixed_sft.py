"""Unit tests for DB QA media bundling and mixed SFT prepared inputs."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import av
import numpy as np
import pytest
import torch
from huggingface_hub.constants import HF_HUB_CACHE
from safetensors.torch import save_file

from src.tasks.event_vlm.camera_layout import (
    composed_frame_size,
    layout_for_camera_count,
)
from src.tasks.event_vlm.contact_tool import parse_contact_tool
from src.tasks.event_vlm.db_qa import __main__ as db_cli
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
from src.tasks.event_vlm.evaluation import __main__ as eval_cli
from src.tasks.event_vlm.evaluation import model_files, pass_at_k
from src.tasks.event_vlm.schema import (
    Asset,
    Candidate,
    FrameClock,
    GroundTruth,
    TargetView,
    Window,
    WindowView,
)
from src.tasks.event_vlm.sft import INPUT_PINS, VERSION
from src.tasks.event_vlm.sft import __main__ as sft_cli
from src.tasks.event_vlm.sft.adapters import ChatTokens, ModelAdapter
from src.tasks.event_vlm.sft.chat import make_example
from src.tasks.event_vlm.sft.release import SCHEMA
from src.tasks.event_vlm.sft.training import bundle as a1_bundle
from src.tasks.event_vlm.sft.training.config import TrainingConfig
from src.tasks.event_vlm.sft.training.mixed import MixedPreparedInputs
from src.tasks.event_vlm.sft.training.prepared import _write_tensors, processor_versions
from src.tasks.event_vlm.vlm_inputs import MODEL_SPECS
from src.tasks.event_vlm.web_events import SPLIT_USES
from src.utils.io import write_json_atomic, write_jsonl

_FAKE_SHA = "a" * 64


def _make_db_qa_record(
    *,
    split: SplitName = "train",
    media_sha256: dict[str, str] | None = None,
    cameras: int = 4,
    cell_size: tuple[int, int] = (16, 16),
) -> DbQaRecord:
    camera_ids = tuple(f"cam{i}" for i in range(cameras))
    layout = layout_for_camera_count(cameras)
    origins = {
        f"cam{i}": CameraOriginSpec(
            camera_id=f"cam{i}",
            offset_sec=float(i),
            source_fps=10.0,
            source_frame_start=i * 10,
            source_frame_end=i * 10 + 9,
        )
        for i in range(cameras)
    }
    spans = {f"cam{i}": (i * 10, i * 10 + 10) for i in range(cameras)}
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
        layout=layout,
        cell_size=cell_size,
        composed_size=composed_frame_size(cell_size, layout),
        estimated_video_tokens=64,
    )
    return DbQaRecord(
        question_id=f"q_{split}_{cameras}",
        variant_id=f"v_{split}_{cameras}",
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


def _write_color_mp4(
    path: Path, frame_colors: list[tuple[int, int, int]], *, first_pts: int = 0
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width = 16
        stream.height = 16
        stream.pix_fmt = "yuv420p"
        for index, rgb in enumerate(frame_colors):
            arr: np.ndarray[Any, Any] = np.zeros((16, 16, 3), dtype=np.uint8)
            arr[:, :, 0] = rgb[0]
            arr[:, :, 1] = rgb[1]
            arr[:, :, 2] = rgb[2]
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            frame.pts = first_pts + index
            frame.time_base = Fraction(1, 10)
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
    _write_color_mp4(raw_dir / "cam0.mp4", [red] * 12)
    _write_color_mp4(raw_dir / "cam1.mp4", [blue] * 10 + [red] * 12)
    _write_color_mp4(raw_dir / "cam2.mp4", [green] * 20 + [red] * 12)
    _write_color_mp4(raw_dir / "cam3.mp4", [blue] * 30 + [red] * 12)
    media_sha = {
        f"cam{i}": sha256_file_stream(raw_dir / f"cam{i}.mp4") for i in range(4)
    }

    recs = [_make_db_qa_record(split="train", media_sha256=media_sha)]
    assert recs

    bundle_dir = tmp_path / "bundle"
    manifest = pack_db_qa_media_bundle(
        recs, raw_dir, bundle_dir, allowed_splits=("train",)
    )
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
    archive_path = bundle_dir / first_entry["path"]
    with np.load(archive_path, allow_pickle=False) as archive:
        assert archive["video_0"].dtype == np.uint8
        offsets = archive["video_0_offsets"]
        assert offsets.dtype == np.int64 and len(offsets) == 4
        assert offsets[0] == 0 and offsets[-1] == len(archive["video_0"])
    archive_path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_bundled_video_payloads(recs[0], bundle_dir, manifest)

    # Test split is strictly rejected.
    with pytest.raises(ValueError, match="test split is strictly forbidden"):
        pack_db_qa_media_bundle(
            recs, raw_dir, tmp_path / "bad_bundle", allowed_splits=("test",)
        )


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

    identity = {
        "schema_version": "m2_mixed_sft.v1",
        "model_revision": MODEL_SPECS["M2"].revision,
        "a1_train_manifest_sha256": _FAKE_SHA,
        "processor_versions": processor_versions(),
    }
    v_manifest_path = root / "vision" / "manifest.json"
    v_manifest_path.write_text(
        json.dumps(
            {
                **identity,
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
                **identity,
                "vision_manifest_sha256": v_manifest_sha,
                "answer_format": "tool_call",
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

    ds = MixedPreparedInputs(
        root, t_manifest_sha, 8192, a1_train_manifest_sha256=_FAKE_SHA
    )
    assert len(ds) == 1
    item = ds[0]
    assert item.candidate_id == "dbqa:00000:test"
    assert item.tokens.output == 2
    assert set(item.batch.keys()) == set(v_tensors.keys()) | set(t_tensors.keys())

    cfg = TrainingConfig(
        model="M2",
        rank=1,
        alpha=2,
        dropout=0.0,
        learning_rate=1e-4,
        warmup_ratio=0.0,
        gradient_accumulation=1,
        epochs=1,
        seed=0,
        max_length=8192,
        checkpoint_every_seconds=60,
    )
    config_path = tmp_path / "training.json"
    write_json_atomic(config_path, cfg.model_dump(mode="json"))
    with pytest.raises(ValueError, match="a1_train_manifest_sha256 mismatch"):
        sft_cli.main(
            [
                "train",
                "--mixed",
                "--inputs",
                str(tmp_path),
                "--manifest-sha256",
                "b" * 64,
                "--prepared-inputs",
                str(root),
                "--prepared-sha256",
                t_manifest_sha,
                "--config",
                str(config_path),
                "--cache",
                str(tmp_path),
                "--commit",
                "c" * 40,
                "--output",
                str(tmp_path / "training"),
            ]
        )
    assert not (tmp_path / "training").exists()


def test_eval_vllm_helpers_and_split_guard(tmp_path: Path) -> None:
    from src.tasks.event_vlm.db_qa.eval_vllm import (
        build_vllm_qa_messages,
        extract_contact_tool_answer,
        load_val_records,
    )
    from src.tasks.event_vlm.db_qa.scoring import score_answer
    from src.tasks.event_vlm.vlm_inputs import VideoFrames

    val_rec = _make_db_qa_record(split="val")
    raw = '<tool_call>\n{"name": "submit_contact", "arguments": {"status": "resolved", "kind": "shot", "subtype": "serve_overhead"}}\n</tool_call>'
    assert score_answer(val_rec.answer, extract_contact_tool_answer(raw))[:2] == (
        True,
        False,
    )
    for bad in (
        raw.replace('"submit_contact"', '"different_tool"'),
        f"some text\n{raw}",
        f"{raw}\nsome text",
        f"{raw}\n{raw}",
        raw.replace('"name":', '"name": "other", "name":'),
        json.dumps(val_rec.answer.value),
    ):
        assert score_answer(val_rec.answer, extract_contact_tool_answer(bad))[:2] == (
            False,
            True,
        )
    invalid_label = {"status": "resolved", "kind": "shot", "subtype": "net_fault"}
    invalid_answer = val_rec.answer.model_copy(update={"value": invalid_label})
    assert score_answer(
        invalid_answer,
        extract_contact_tool_answer(raw.replace("serve_overhead", "net_fault")),
    )[:2] == (False, False)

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
    from src.tasks.event_vlm.evaluation.pass_at_k import score_pass_at_k_rows
    from src.utils.sampling_metrics import compute_pass_at_k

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
    invalid = ok_xml.replace("groundstroke_forehand", "net_fault")
    row = {**rows[0], "samples": [invalid, invalid, ok_xml, "missing call"]}
    overall = score_pass_at_k_rows([row], ks=(1, 4))["overall"]
    assert overall["kind"]["pass@1"] == 0.25
    assert overall["subtype"]["pass@1"] == 0.25
    assert overall["kind"]["majority_vote"] == 1.0
    assert overall["parse_error_rate"] == 0.25
    assert overall["invalid_labels"] == 2


def _write_qa_records(path: Path, records: list[DbQaRecord]) -> None:
    write_jsonl(path, [record.model_dump(mode="json") for record in records])


def _write_a1_release(data_root: Path, split: SplitName) -> tuple[Path, str]:
    root = data_root / VERSION
    path = root / split / "web/window.mp4"
    _write_color_mp4(path, [(180, 35, 40)] * 21)
    asset = Asset(path=path.name, sha256=sha256_file_stream(path))
    clock = FrameClock(first_pts=0, pts_step=1024, time_base=(1, 10240))
    candidate = Candidate(
        candidate_id=f"web/{split}/10",
        clip_id=f"web/{split}",
        split=split,
        source="web_annotation",
        original_frame=10,
        original_fps=(10, 1),
        camera_views=(
            TargetView(camera_id="cam0", pts=10 * 1024, time_base=(1, 10240)),
        ),
        ground_truth=GroundTruth(
            event_id="contact",
            original_frame=10,
            kind="bounce",
            subtype="bounce",
            annotation_status="certain",
        ),
    )
    window = Window(
        candidate_id=candidate.candidate_id,
        clip_id=candidate.clip_id,
        split=split,
        original_fps=candidate.original_fps,
        clip_frames=21,
        source_start=0,
        source_stop=21,
        target_frame=10,
        camera_views=(
            WindowView(
                camera_id="cam0",
                source=asset,
                video=asset,
                size=(16, 16),
                source_clock=clock,
                window_clock=clock,
            ),
        ),
    )
    examples = root / split / "examples.jsonl"
    write_jsonl(examples, [make_example(candidate, window).model_dump(mode="json")])
    value: dict[str, Any] = {
        "schema_version": SCHEMA,
        "version": VERSION,
        "inputs": INPUT_PINS,
        "partitions": {
            split: {
                "use": SPLIT_USES[split],
                "examples": {
                    "path": examples.relative_to(root).as_posix(),
                    "sha256": sha256_file_stream(examples),
                },
            },
        },
    }
    if split == "train":
        value["source_manifest_sha256"] = a1_bundle.SOURCE_SHA256
    manifest = root / "manifest.json"
    write_json_atomic(manifest, value)
    return root, sha256_file_stream(manifest)


def _prepare_args(
    root: Path,
    manifest_sha: str,
    qa_path: Path,
    bundle: Path,
    cache: Path,
    output: Path,
) -> list[str]:
    return [
        "prepare-mixed-train",
        "--inputs",
        str(root),
        "--manifest-sha256",
        manifest_sha,
        "--db-qa-jsonl",
        str(qa_path),
        "--db-qa-bundle",
        str(bundle),
        "--db-qa-bundle-sha256",
        sha256_file_stream(bundle / "manifest.json"),
        "--cache",
        str(cache),
        "--output",
        str(output),
    ]


def _db_eval_args(qa_path: Path, bundle: Path, cache: Path, output: Path) -> list[str]:
    return [
        "eval-vllm",
        "--records",
        str(qa_path),
        "--bundle",
        str(bundle),
        "--bundle-sha256",
        sha256_file_stream(bundle / "manifest.json"),
        "--cache",
        str(cache),
        "--output",
        str(output),
    ]


def test_pack_bundle_seeks_from_the_nonzero_presentation_start(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    video = raw / "cam0.mp4"
    _write_color_mp4(video, [(30 + 6 * i, 40, 180) for i in range(30)], first_pts=10)
    with av.open(str(video)) as container:
        frames = list(container.decode(video=0))
    assert frames[0].time == pytest.approx(1.0)
    assert frames[10].time == pytest.approx(2.0)
    assert frames[20].time == pytest.approx(3.0)

    rec = _make_db_qa_record(cameras=1)
    origin = rec.window.camera_origins["cam0"].model_copy(
        update={"source_frame_start": 18, "source_frame_end": 27}
    )
    record = rec.model_copy(
        update={
            "window": rec.window.model_copy(
                update={
                    "camera_origins": {"cam0": origin},
                    "camera_physical_frame_spans": {"cam0": (18, 28)},
                }
            )
        }
    )
    qa_path = tmp_path / "train.jsonl"
    _write_qa_records(qa_path, [record])
    bundle = tmp_path / "bundle"
    assert (
        db_cli.main(
            [
                "pack-bundle",
                "--records",
                str(qa_path),
                "--raw-video-dir",
                str(raw),
                "--output",
                str(bundle),
            ]
        )
        == 0
    )
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    (payload,) = load_bundled_video_payloads(record, bundle, manifest)
    selected_red = float(payload.frames[0, :, :, 0].mean())
    assert payload.indices == (0, 3, 6)
    assert selected_red == pytest.approx(
        float(frames[20].to_ndarray(format="rgb24")[..., 0].mean()), abs=4
    )
    assert (
        abs(selected_red - float(frames[10].to_ndarray(format="rgb24")[..., 0].mean()))
        > 50
    )
    short_origin = origin.model_copy(update={"source_frame_end": 19})
    short_window = record.window.model_copy(update={"camera_origins": {"cam0": short_origin}})
    short_clip = record.model_copy(update={"window": short_window})
    with pytest.raises(ValueError, match="outside the requested clip window"):
        pack_db_qa_media_bundle([short_clip], raw, tmp_path / "outside")
    assert not (tmp_path / "outside").exists()


@pytest.mark.parametrize("split", ("train", "val"))
@pytest.mark.parametrize("mismatch", ("frame", "split"))
def test_public_readers_reject_a_different_pinned_bundle(
    tmp_path: Path, split: SplitName, mismatch: str
) -> None:
    requested = _make_db_qa_record(cameras=1, split=split)
    if mismatch == "split":
        packed = requested.model_copy(
            update={"split": "val" if split == "train" else "train"}
        )
    else:
        packed = requested.model_copy(
            update={
                "window": requested.window.model_copy(
                    update={
                        "sample_frames": (3, 5, 8),
                        "sample_relative_sec": (0.3, 0.5, 0.8),
                    }
                )
            }
        )
    raw = tmp_path / "raw"
    _write_color_mp4(raw / "cam0.mp4", [(50, 100, 150)] * 12)
    bundle = tmp_path / "bundle"
    pack_db_qa_media_bundle([packed], raw, bundle, allowed_splits=(packed.split,))
    qa_path = tmp_path / "requested.jsonl"
    _write_qa_records(qa_path, [requested])
    output = tmp_path / "output"
    match = "frame contract mismatch" if mismatch == "frame" else "split mismatch"
    with pytest.raises(ValueError, match=match):
        if split == "train":
            sft_cli.main(
                _prepare_args(tmp_path, _FAKE_SHA, qa_path, bundle, tmp_path, output)
            )
        else:
            db_cli.main(_db_eval_args(qa_path, bundle, tmp_path, output))
    assert not output.exists()


def test_bundle_rejects_old_contract_and_cross_version_qa_repeats(
    tmp_path: Path,
) -> None:
    rec = _make_db_qa_record(cameras=1)
    raw = tmp_path / "raw"
    _write_color_mp4(raw / "cam0.mp4", [(50, 100, 150)] * 12)
    bundle = tmp_path / "bundle"
    manifest = pack_db_qa_media_bundle([rec], raw, bundle)
    with pytest.raises(ValueError, match="Repack with pack-bundle"):
        load_bundled_video_payloads(
            rec, bundle, {"schema_version": "event_vlm.db_qa_media_bundle.v1"}
        )

    qa_path = tmp_path / "train.jsonl"
    output = tmp_path / "output"
    _write_qa_records(
        qa_path, [rec, rec.model_copy(update={"question": "Another question."})]
    )
    with pytest.raises(ValueError, match="Conflicting DB QA records"):
        sft_cli.main(
            _prepare_args(tmp_path, _FAKE_SHA, qa_path, bundle, tmp_path, output)
        )

    different_answer = rec.answer.model_copy(
        update={"value": {"status": "resolved", "kind": "bounce", "subtype": "bounce"}}
    )
    _write_qa_records(qa_path, [rec.model_copy(update={"answer": different_answer})])
    with pytest.raises(ValueError, match="record SHA-256 mismatch"):
        sft_cli.main(
            _prepare_args(tmp_path, _FAKE_SHA, qa_path, bundle, tmp_path, output)
        )
    assert manifest["unique_variants"] == 1 and not output.exists()


@pytest.fixture
def one_train_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[str, Path, Path]:
    _, a1_sha = _write_a1_release(tmp_path, "train")
    monkeypatch.setattr(a1_bundle, "TRAIN_COUNT", 1)
    raw = tmp_path / "raw"
    _write_color_mp4(raw / "cam0.mp4", [(50, 100, 150)] * 12)
    record = _make_db_qa_record(cameras=1)
    qa_path = tmp_path / "train.jsonl"
    _write_qa_records(qa_path, [record])
    bundle = tmp_path / "bundle"
    pack_db_qa_media_bundle([record], raw, bundle)
    return a1_sha, qa_path, bundle


@pytest.mark.parametrize(
    ("folder", "field", "value"),
    (
        ("tool_call", "schema_version", "m4_a1.text.v1"),
        ("tool_call", "model", "M4"),
        ("tool_call", "model_revision", MODEL_SPECS["M4"].revision),
        ("tool_call", "answer_format", "json"),
        ("tool_call", "enable_thinking", True),
        ("tool_call", "max_length", 4096),
        ("vision", "processor_versions", {"transformers": "different"}),
        ("vision", "train_manifest_sha256", "b" * 64),
        ("tool_call", "dataset_sha256", "b" * 64),
    ),
)
def test_web_reuse_validates_both_source_manifests_before_processing(
    tmp_path: Path,
    one_train_bundle: tuple[str, Path, Path],
    folder: str,
    field: str,
    value: Any,
) -> None:
    a1_sha, qa_path, bundle = one_train_bundle
    root = tmp_path / "web-cache"
    identity = {
        "model_revision": MODEL_SPECS["M2"].revision,
        "variant": "a1",
        "processor_versions": processor_versions(),
        "train_manifest_sha256": a1_sha,
    }
    vision = root / "vision" / "manifest.json"
    write_json_atomic(
        vision,
        {
            **identity,
            "schema_version": "m2_a1.vision.v1",
            "examples": [
                {
                    "candidate_id": "web/train/10",
                    "sha256": _FAKE_SHA,
                    "bytes": 7,
                    "video_grid_thw": [[1, 2, 2]],
                }
            ],
            **({field: value} if folder == "vision" else {}),
        },
    )
    text = root / "tool_call" / "manifest.json"
    write_json_atomic(
        text,
        {
            **identity,
            "schema_version": "m2_a1.text.v1",
            "answer_format": "tool_call",
            "max_length": 8192,
            "context_length": 262144,
            "pad_token_id": 0,
            "vision_manifest_sha256": sha256_file_stream(vision),
            "examples": [
                {
                    "candidate_id": "web/train/10",
                    "sha256": _FAKE_SHA,
                    "bytes": 7,
                    "tokens": {
                        "total": 4,
                        "image": 0,
                        "video": 1,
                        "text": 1,
                        "output": 2,
                    },
                }
            ],
            **({field: value} if folder == "tool_call" else {}),
        },
    )
    output = tmp_path / "output"
    with pytest.raises(ValueError, match=field):
        sft_cli.main(
            [
                *_prepare_args(tmp_path, a1_sha, qa_path, bundle, tmp_path, output),
                "--prepared-inputs",
                str(root),
                "--prepared-sha256",
                sha256_file_stream(text),
            ]
        )
    assert not output.exists()


@pytest.fixture(scope="module")
def m2_cache() -> Path:
    cache = Path(os.getenv("TENNIS_VLM_HUB_CACHE", HF_HUB_CACHE))
    spec = MODEL_SPECS["M2"]
    snapshot = (
        cache
        / ("models--" + spec.repo_id.replace("/", "--"))
        / "snapshots"
        / spec.revision
    )
    if not (snapshot / "config.json").is_file():
        pytest.skip("Set TENNIS_VLM_HUB_CACHE to the pinned M2 processor cache")
    return cache


@pytest.mark.local_data
def test_fixed_m2_mixed_preprocess_and_loss_mask_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, m2_cache: Path
) -> None:
    _, a1_sha = _write_a1_release(tmp_path, "train")
    monkeypatch.setattr(a1_bundle, "TRAIN_COUNT", 1)
    adapter = ModelAdapter.load("M2", m2_cache, contact_tool=True)
    monkeypatch.setattr(ModelAdapter, "load", lambda *args, **kwargs: adapter)

    web = tmp_path / "web-prepared"
    sft_cli.main(
        [
            "prepare-train",
            "--model",
            "M2",
            "--inputs",
            str(tmp_path),
            "--manifest-sha256",
            a1_sha,
            "--workers",
            "0",
            "--cache",
            str(m2_cache),
            "--output",
            str(web),
        ]
    )
    sft_cli.main(
        [
            "prepare-train-text",
            "--model",
            "M2",
            "--inputs",
            str(tmp_path),
            "--manifest-sha256",
            a1_sha,
            "--cache",
            str(m2_cache),
            "--output",
            str(web),
            "--vision-sha256",
            sha256_file_stream(web / "vision" / "manifest.json"),
        ]
    )

    records = [_make_db_qa_record(cameras=n, cell_size=(96, 64)) for n in (2, 3, 4)]
    records[1] = records[1].model_copy(
        update={
            "question": "How many players were near the net?",
            "question_type": "net_zone_player_count",
            "answer": AnswerSpec(answer_type="integer", value=2, answer_bucket="2"),
        }
    )
    raw = tmp_path / "raw"
    for i in range(4):
        _write_color_mp4(raw / f"cam{i}.mp4", [(60 + 25 * i, 40, 170)] * 40)
    bundle = tmp_path / "bundle"
    pack_db_qa_media_bundle(records, raw, bundle)
    qa_path = tmp_path / "train_balanced.jsonl"
    _write_qa_records(qa_path, [*records, records[2]])

    output = tmp_path / "mixed"
    sft_cli.main(
        [
            *_prepare_args(tmp_path, a1_sha, qa_path, bundle, m2_cache, output),
            "--prepared-inputs",
            str(web),
            "--prepared-sha256",
            sha256_file_stream(web / "tool_call/manifest.json"),
        ]
    )
    manifest_path = output / "tool_call/manifest.json"
    prepared = MixedPreparedInputs(
        output, sha256_file_stream(manifest_path), 8192, a1_train_manifest_sha256=a1_sha
    )
    assert len(prepared) == 5
    assert [entry["layout"] for entry in prepared.manifest["metadata"]] == [
        "separate",
        "separate",
        "horizontal_3",
        "grid_2x2",
        "grid_2x2",
    ]
    assert [entry["source_kind"] for entry in prepared.manifest["metadata"]] == [
        "web_a1",
        *(["db_qa"] * 4),
    ]
    for folder in ("vision", "tool_call"):
        assert (web / folder / "000000.safetensors").read_bytes() == (
            output / folder / "000000.safetensors"
        ).read_bytes()
    expected = (
        (ChatTokens(443, 0, 24, 367, 52), records[0].answer.value),
        (ChatTokens(77, 0, 36, 39, 2), "2"),
        (ChatTokens(449, 0, 48, 349, 52), records[2].answer.value),
    )
    for index, (counts, answer) in enumerate(expected, start=1):
        chat = prepared[index]
        ids, labels = chat.batch["input_ids"][0], chat.batch["labels"][0]
        supervised = labels != -100
        assert chat.tokens == counts
        assert chat.tokens.total == ids.numel() < 8192
        assert chat.tokens.output == int(supervised.sum())
        assert torch.equal(labels[supervised], ids[-chat.tokens.output - 1 : -1])
        assert torch.all(labels[: -chat.tokens.output - 1] == -100)
        assert labels[-2].item() == adapter.inputs.turn_end_token_id() == 248046
        assert labels[-1].item() == -100 and ids[-1].item() == 198
        text = adapter.inputs.tokenizer.decode(
            labels[supervised][:-1].tolist(), skip_special_tokens=False
        )
        assert (
            json.loads(parse_contact_tool(text)) if isinstance(answer, dict) else text
        ) == answer
    assert prepared[3].candidate_id != prepared[4].candidate_id
    torch.testing.assert_close(prepared[3].batch, prepared[4].batch, rtol=0, atol=0)


def _model_snapshot(cache: Path) -> Path:
    spec = MODEL_SPECS["M2"]
    repo_id: str = spec.repo_id
    revision: str = spec.revision
    snapshot = (
        cache
        / ("models--" + repo_id.replace("/", "--"))
        / "snapshots"
        / revision
    )
    write_json_atomic(snapshot / "config.json", {"model_type": "qwen3_5"})
    return snapshot


@pytest.mark.parametrize("entrypoint", ("db_qa", "pass-at-k"))
def test_vllm_entrypoints_reject_unpinned_and_cross_model_weights(
    tmp_path: Path, entrypoint: str
) -> None:
    cache = tmp_path / "hf"
    snapshot = _model_snapshot(cache)
    merged = tmp_path / "merged"
    merged.mkdir()
    (merged / "config.json").write_bytes((snapshot / "config.json").read_bytes())
    weights = merged / "model.safetensors"
    weights.write_bytes(b"the original checkpoint weights")

    output = tmp_path / "output"
    main: Callable[[list[str]], object]
    if entrypoint == "db_qa":
        raw = tmp_path / "raw"
        _write_color_mp4(raw / "cam0.mp4", [(50, 100, 150)] * 12)
        record = _make_db_qa_record(cameras=1, split="val")
        val_path = tmp_path / "val.jsonl"
        _write_qa_records(val_path, [record])
        bundle = tmp_path / "bundle"
        pack_db_qa_media_bundle([record], raw, bundle, allowed_splits=("val",))
        main = db_cli.main
        args = _db_eval_args(val_path, bundle, cache, output)
    else:
        dataset, dataset_sha = _write_a1_release(tmp_path, "val")
        main = eval_cli.main
        args = [
            "pass-at-k",
            "--dataset",
            str(dataset),
            "--inputs",
            str(tmp_path),
            "--sha256",
            dataset_sha,
            "--cache",
            str(cache),
            "--output",
            str(output),
        ]
    args += ["--checkpoint", str(merged)]
    with pytest.raises(ValueError, match="missing base model metadata"):
        main(args)

    expected = model_files.directory_files_sha256(merged)
    assert (
        model_files.model_source(
            snapshot, merged, model="M2", expected_model_files_sha256=expected
        )
        == merged
    )
    weights.write_bytes(b"different checkpoint weights")
    with pytest.raises(ValueError, match="model files SHA-256 mismatch"):
        main([*args, "--expected-model-files-sha256", expected])

    other = MODEL_SPECS["M4"]
    write_json_atomic(
        merged / model_files.MERGED_CHECKPOINT_METADATA,
        {
            "schema_version": 1,
            "base_model": other.repo_id,
            "base_revision": other.revision,
        },
    )
    with pytest.raises(ValueError, match="base model or revision differs"):
        main(
            [
                *args,
                "--expected-model-files-sha256",
                model_files.directory_files_sha256(merged),
            ]
        )
    assert not output.exists()


def _lora_adapter(path: Path, *, revision: str | None = None) -> None:
    spec = MODEL_SPECS["M2"]
    write_json_atomic(
        path / "adapter_config.json",
        {
            "base_model_name_or_path": spec.repo_id,
            "revision": spec.revision if revision is None else revision,
            "r": 1,
            "lora_alpha": 1,
        },
    )
    save_file(
        {
            "base_model.model.proj.lora_A.weight": torch.tensor([[1.0]]),
            "base_model.model.proj.lora_B.weight": torch.tensor([[2.0]]),
        },
        path / "adapter_model.safetensors",
    )


def _transformers_args(tmp_path: Path, adapter: Path) -> list[str]:
    dataset, dataset_sha = _write_a1_release(tmp_path, "val")
    cache = tmp_path / "hf"
    _model_snapshot(cache)
    return [
        "pass-at-k",
        "--engine",
        "transformers",
        "--adapter-spec",
        f"test={adapter}",
        "--dataset",
        str(dataset),
        "--inputs",
        str(tmp_path),
        "--sha256",
        dataset_sha,
        "--cache",
        str(cache),
        "--output",
        str(tmp_path / "output"),
        "--n-samples",
        "2",
    ]


@pytest.mark.parametrize("wrong_metadata", (False, True))
def test_transformers_refuses_a_lora_from_a_different_base_revision(
    tmp_path: Path, wrong_metadata: bool
) -> None:
    adapter = tmp_path / "adapter"
    args = _transformers_args(tmp_path, adapter)
    _lora_adapter(adapter, revision=None if wrong_metadata else "wrong-revision")
    if wrong_metadata:
        write_json_atomic(
            adapter / "adapter_metadata.json",
            {
                "base_model": MODEL_SPECS["M2"].repo_id,
                "base_revision": "wrong-revision",
            },
        )
    with pytest.raises(ValueError, match="base model or revision differs"):
        eval_cli.main(args)
    assert not (tmp_path / "output/test/run_request.json").exists()


def test_transformers_resume_pins_sampling_and_adapter_file_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter_dir = tmp_path / "adapter"
    args = _transformers_args(tmp_path, adapter_dir)
    _lora_adapter(adapter_dir)
    model = torch.nn.Module()
    proj = torch.nn.Linear(1, 1, bias=False)
    model.add_module("proj", proj)
    with torch.no_grad():
        proj.weight.zero_()
    processor = SimpleNamespace(
        inputs=SimpleNamespace(tokenizer=object()),
        encode=lambda *args, **kwargs: SimpleNamespace(batch={}),
    )
    monkeypatch.setattr(
        pass_at_k,
        "_load_transformers_model",
        lambda *args: (model, processor, {248046}),
    )
    calls = []

    def decode(model: Any, tokenizer: Any, batch: Any, **kwargs: Any) -> list[str]:
        assert proj.weight.item() == 2.0
        calls.append(kwargs["seed"])
        return ["malformed", "also malformed"]

    monkeypatch.setattr(pass_at_k, "_decode_n_from_prefill", decode)
    eval_cli.main(args)
    output = tmp_path / "output/test"
    request_path = output / "run_request.json"
    request_bytes = request_path.read_bytes()
    request = json.loads(request_bytes)
    samples = output / "samples.jsonl"
    sample_bytes = samples.read_bytes()
    assert len(calls) == 1
    assert proj.weight.item() == 0.0
    assert request["enable_thinking"] is False
    assert request["adapter_files_sha256"][
        "adapter_model.safetensors"
    ] == sha256_file_stream(adapter_dir / "adapter_model.safetensors")
    samples.write_bytes(sample_bytes + b'{"candidate_id":')
    eval_cli.main(args)
    assert len(calls) == 1 and samples.read_bytes() == sample_bytes

    for extra in (["--seed", "19"], ["--temperature", "0.5"]):
        with pytest.raises(ValueError, match="run_request.json differs"):
            eval_cli.main([*args, *extra])
    old_weights = (adapter_dir / "adapter_model.safetensors").read_bytes()
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"different LoRA weights")
    with pytest.raises(ValueError, match="run_request.json differs"):
        eval_cli.main(args)
    assert (
        samples.read_bytes() == sample_bytes
        and request_path.read_bytes() == request_bytes
    )

    (adapter_dir / "adapter_model.safetensors").write_bytes(old_weights)
    request_path.unlink()
    with pytest.raises(ValueError, match="require run_request.json"):
        eval_cli.main(args)
    assert len(calls) == 1 and samples.read_bytes() == sample_bytes
