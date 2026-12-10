from pathlib import Path
from types import SimpleNamespace

import pytest

from src.tasks.event_vlm.serving.engine.launch import server_command
from src.tasks.event_vlm.serving.engine.profile import LaunchSpec, VerifiedLaunch
from src.tasks.event_vlm.serving.fidelity import GoldenSet, token_difference
from src.tasks.event_vlm.serving.gateway.samples import (
    A1_DATASET,
    DB_QA_DATASET,
    A1Release,
    DbQaMedia,
    DbQaRelease,
    Samples,
)


def test_differing_and_missing_tokens_keep_their_absolute_positions() -> None:
    assert token_difference([2, 400, 42, 519], [2, 401, 42]) == {
        "evaluation_count": 4,
        "gateway_count": 3,
        "mismatches": [
            {"index": 1, "evaluation": 400, "gateway": 401},
            {"index": 3, "evaluation": 519, "gateway": None},
        ],
    }


def test_golden_set_pins_three_origins_and_both_db_qa_layouts() -> None:
    from src.tasks.event_vlm.serving.fidelity import GOLDEN_SET

    golden: GoldenSet = GoldenSet.model_validate_json(GOLDEN_SET.read_bytes())
    samples = golden.samples
    assert len({(row.dataset, row.sample_id) for row in samples}) == 10
    assert {row.split for row in samples} == {"val"}
    contact = [row for row in samples if row.dataset == "event-vlm-sft-v1"]
    assert len(contact) == 8
    assert {row.origin for row in contact} == {
        "oracle_gt",
        "upstream_pred",
        "web_annotation",
    }
    assert {row.views for row in contact} == {1, 2}
    assert {(row.layout, row.views) for row in samples if row not in contact} == {
        ("horizontal_3", 3),
        ("grid_2x2", 4),
    }


@pytest.mark.parametrize("mode", ("omitted", "raw-mp4", "other-bundle", "fixed-jpeg"))
def test_a1_golden_can_run_with_db_qa_off_but_full_suite_requires_fixed_bundle(
    mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.tasks.event_vlm.serving.fidelity import GOLDEN_SET

    golden = GoldenSet.model_validate_json(GOLDEN_SET.read_bytes())
    release = SimpleNamespace(
        manifest={
            "partitions": {
                "val": {"examples": {"sha256": golden.a1_val_examples_sha256}}
            }
        }
    )
    monkeypatch.setattr(A1Release, "release", release)
    a1 = A1Release(tmp_path, tmp_path, "a" * 64)
    media = (
        DbQaMedia("raw-mp4", lambda _: ())
        if mode == "raw-mp4"
        else DbQaMedia(
            "fixed-jpeg",
            lambda _: (),
            golden.db_qa_val_bundle_sha256 if mode == "fixed-jpeg" else "c" * 64,
        )
    )
    datasets: dict[str, A1Release | DbQaRelease] = {A1_DATASET: a1}
    if mode != "omitted":
        datasets[DB_QA_DATASET] = DbQaRelease(
            lambda _: {}, lambda _: media, lambda: golden.db_qa_val_sha256
        )
    samples = Samples(datasets)
    a1_samples = golden.verify(samples, a1_only=True)
    assert len(a1_samples) == 8
    assert {entry.dataset for entry in a1_samples} == {A1_DATASET}
    if mode == "fixed-jpeg":
        assert len(golden.verify(samples)) == 10
    else:
        with pytest.raises(ValueError, match="golden-a1"):
            golden.verify(samples)


def test_engine_binds_loopback_and_loads_rank_32_adapter() -> None:
    python, model, adapter = Path("/venv/bin/python"), Path("/model"), Path("/adapter")
    model_id, adapter_id = "m2-base", "m2-grpo-runA-e01"
    plan = VerifiedLaunch(
        "lora", model_id, model, model, {adapter_id: adapter}, {}, "a" * 64, {}, 0
    )
    command = server_command(plan, python, 8001)
    assert command[0] == str(python)
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert "--enable-scale-out" in command
    assert command[command.index("--max-lora-rank") + 1] == "32"
    assert command[command.index("--lora-modules") + 1] == f"{adapter_id}={adapter}"
    assert command[command.index("--chat-template") + 1] == "/model/chat_template.jinja"


def test_launch_defaults_to_four_models_on_a_shared_base() -> None:
    plan = LaunchSpec(
        schema_version=1, registry=Path("/registry"), checkpoint_root=Path("/ckpt")
    )
    assert plan.weight_format == "lora"
    assert plan.models == (
        "m2-base",
        "m2-a1-e03",
        "m2-mixed-e01",
        "m2-grpo-runA-e01",
    )
