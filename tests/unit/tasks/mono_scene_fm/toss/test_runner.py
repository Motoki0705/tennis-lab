"""Strict batch protocol. Never start Codex in tests."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from src.tasks.mono_scene_fm.configuration.generation import TossSettings
from src.tasks.mono_scene_fm.toss.runner import command, parse_csv, usage


def test_ordered_rows_and_reason_only_at_zero() -> None:
    rows = parse_csv(
        "T001,12,2\nT002,out,0,already separated\nT003,0,1\n",
        {"T001": [12], "T002": [1], "T003": [0]},
    )
    assert rows["T001"] == dict(frame=12, conf=2, reason=None)
    assert rows["T002"] == dict(frame="out", conf=0, reason="already separated")
    assert rows["T003"]["frame"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "T002,12,2",
        "T001,12,1\nT001,12,1",
        "T001,13,2",
        "T001,12,3",
        "T001,12,0",
        "T001,12,1,reason",
        "T001,12,0,one two three four five six seven eight nine ten eleven",
        "T001,12,0,why,extra",
        "T001,f12,1",
        "T001,12,1\n\n",
        "T001,012,1",
        "T001,out,0, ",
    ],
)
def test_reject_malformed_or_unseen_frame(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_csv(bad, {"T001": [12, 15]})


def test_read_completed_usage_once_without_double_counting_cache() -> None:
    counts = dict(input_tokens=1024, cached_input_tokens=750, output_tokens=15)
    line = json.dumps(
        dict(type="turn.completed", usage=dict(**counts, reasoning_output_tokens=2))
    )
    assert usage('{"type":"turn.started"}\n' + line) == counts
    for bad in (
        "",
        line + "\n" + line,
        line.replace("750", "1025"),
        line.replace("750", "true"),
        line.replace("cached_input", "different"),
    ):
        with pytest.raises(ValueError):
            usage(bad)


def test_only_allowed_pair_and_ordered_attachments(tmp_path: Path) -> None:
    (tmp_path / "agents.conf").write_text('CODEX_ALLOWED_PAIRS="gpt-6.2-sol:medium"\n')
    with patch("shutil.which", return_value=str(tmp_path / "lead")):
        args = command(TossSettings(), ["T003", "T009"], tmp_path / "result")
        assert args[-4:] == ["-i", "T003.jpg", "-i", "T009.jpg"]
        assert args[args.index("--sandbox") + 1] == "read-only"
        assert {
            "--ignore-user-config",
            "--json",
            "skip_host_skill_discovery",
            "project_doc_max_bytes=0",
        } <= set(args)
        with pytest.raises(ValueError, match="CODEX_ALLOWED_PAIRS"):
            command(TossSettings(effort="low"), ["T003"], tmp_path / "result")
