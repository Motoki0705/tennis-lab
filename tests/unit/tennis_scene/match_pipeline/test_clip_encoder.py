"""The build encodes its clips on the chosen GPU, or says why it cannot."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import av
import pytest

from src.tennis_scene.match_pipeline import clip_encoder
from src.tennis_scene.match_pipeline.clip_encoder import encode_on_gpu
from src.utils.video.gpu import GpuVideoMemoryTaken, GpuVideoUnavailable

PLAN: Any = SimpleNamespace(clip_name="clip_007")
FULL = GpuVideoMemoryTaken("GPU の空きメモリが 100 MiB しかありません")


def broken() -> av.FFmpegError:
    return av.ExternalError(1, "no memory left")


@pytest.fixture
def gpu(monkeypatch: pytest.MonkeyPatch):
    """Let the attempts to encode end in these ways, one after the other."""

    def answer(*outcomes: Exception | None) -> list[str]:
        events: list[str] = []

        def attempt(_function, inputs) -> None:
            assert inputs == [(PLAN, Path("staged"), 17, "1")]
            events.append("attempt")
            outcome = outcomes[events.count("attempt") - 1]
            if outcome is not None:
                raise outcome

        def announce(stage: str, *, timeout_factor: int | None = 1) -> None:
            assert stage == "media/clip_007"
            events.append("no deadline" if timeout_factor is None else "deadline")

        monkeypatch.setattr(clip_encoder, "call_in_processes", attempt)
        monkeypatch.setattr(clip_encoder, "announce_stage", announce)
        monkeypatch.setattr(clip_encoder, "sleep", lambda _seconds: events.append("pause"))
        return events

    return answer


def encode() -> None:
    encode_on_gpu(PLAN, Path("staged"), crf=17, cuda_devices="1")


PAUSE = ["no deadline", "pause", "deadline"]


def test_the_wait_for_a_full_gpu_is_announced_once_and_has_no_deadline(gpu, capsys) -> None:
    events = gpu(FULL, FULL, None)
    encode()
    assert events == ["attempt", *PAUSE, "attempt", *PAUSE, "attempt"]
    (line,) = capsys.readouterr().out.splitlines()
    assert "media/clip_007" in line and "100 MiB しか" in line


def test_the_gpu_gets_a_second_chance_after_a_failure_and_no_third(gpu, capsys) -> None:
    gpu(broken(), FULL, None)
    encode()
    assert "no memory left" in capsys.readouterr().out
    events = gpu(broken(), FULL, broken(), None)
    with pytest.raises(RuntimeError, match="failed twice: .*no memory left.*--export-encoder cpu"):
        encode()
    assert events.count("attempt") == 3


def test_a_missing_gpu_ends_the_stage_and_names_the_other_encoder(gpu) -> None:
    events = gpu(GpuVideoUnavailable("NVIDIA の GPU が見つかりません"))
    with pytest.raises(GpuVideoUnavailable, match="見つかりません.*--export-encoder cpu"):
        encode()
    assert events == ["attempt"]
