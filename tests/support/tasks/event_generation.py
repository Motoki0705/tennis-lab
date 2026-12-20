from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.tasks.event_vlm.db_qa.schema import AnswerSpec
from src.tasks.event_vlm.rl import rollout_vllm
from src.tasks.event_vlm.rl_readiness import (
    generation,
)
from src.tasks.event_vlm.rl_readiness.manifest import Question, ValInputs
from src.tasks.event_vlm.sft import VERSION
from src.tasks.event_vlm.sft.chat import prepare_chat
from src.tasks.event_vlm.sft.release import Release
from src.tasks.event_vlm.vlm_inputs import VideoFrames
from tests.support.tasks.event_sft import (
    _make_db_qa_record,
    _model_snapshot,
    _write_a1_release,
)

_CFG = Path(rollout_vllm.__file__).with_name("m2-thinking-grpo.json")


@pytest.fixture
def inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ValInputs:
    root, digest = _write_a1_release(tmp_path, "val")
    release = Release.load(root, tmp_path, digest)
    (a1,) = release.evaluation("val")
    contact_qa = _make_db_qa_record(split="val", cameras=2)
    plain_qa = contact_qa.model_copy(
        update={
            "question_id": "t_net_zone_count",
            "question": "How many players are near the net?",
            "answer": AnswerSpec(answer_type="integer", value=2, answer_bucket="2"),
        }
    )
    val = ValInputs(
        questions=(
            Question(a1.candidate.candidate_id, "a1", a1),
            Question(contact_qa.question_id, "db_qa", contact_qa),
            Question(plain_qa.question_id, "db_qa", plain_qa),
        ),
        manifest_sha256="a" * 64,
        question_ids_sha256="b" * 64,
        release=release,
        bundle_dir=tmp_path / "bundle",
        bundle_entries={},
    )
    video = VideoFrames(np.zeros((1, 16, 16, 3), dtype=np.uint8), fps=10)
    chat = prepare_chat(a1, "a1", for_training=False)
    monkeypatch.setattr(generation, "load_val_inputs", lambda **_: val)
    monkeypatch.setattr(
        ValInputs,
        "prompt",
        lambda self, question: (
            chat if question.task == "a1" else question.row,
            (video,),
        ),
    )
    _model_snapshot(tmp_path / "hf")
    (tmp_path / "val.jsonl").touch()
    val.bundle_dir.mkdir()
    return val


def _args(
    tmp_path: Path,
    output: str = "run",
    subset: str = "smoke",
    *,
    batch_size: int = 1,
) -> list[str]:
    return [
        "generate",
        "--dataset",
        str(tmp_path / VERSION),
        "--inputs",
        str(tmp_path),
        "--db-qa-jsonl",
        str(tmp_path / "val.jsonl"),
        "--db-qa-bundle",
        str(tmp_path / "bundle"),
        "--cache",
        str(tmp_path / "hf"),
        "--output",
        str(tmp_path / output),
        "--subset",
        subset,
        "--question-batch-size",
        str(batch_size),
    ]
