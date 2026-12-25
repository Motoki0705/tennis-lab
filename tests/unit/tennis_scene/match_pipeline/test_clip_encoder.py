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

    def answer(*outcomes: Exception | None) -> SimpleNamespace:
        seen = SimpleNamespace(attempts=[], pauses=[])

        def encode(plan, directory: Path, **choice) -> None:
            seen.attempts.append((plan.clip_name, directory, choice))
            outcome = outcomes[len(seen.attempts) - 1]
            if outcome is not None:
                raise outcome

        monkeypatch.setattr(clip_encoder, "encode_clip", encode)
        monkeypatch.setattr(clip_encoder, "sleep", seen.pauses.append)
        return seen

    return answer


def test_a_full_gpu_is_waited_for_and_named_once(gpu, capsys) -> None:
    seen = gpu(FULL, FULL, None)
    encode_on_gpu(PLAN, Path("staged"), crf=17)
    assert seen.attempts == [("clip_007", Path("staged"), {"crf": 17, "encoder": "gpu"})] * 3
    assert len(seen.pauses) == 2 and min(seen.pauses) > 0
    (line,) = capsys.readouterr().out.splitlines()
    assert "media/clip_007" in line and "100 MiB しか" in line


def test_the_gpu_gets_a_second_chance_after_a_failure_and_no_third(gpu, capsys) -> None:
    gpu(broken(), FULL, None)
    encode_on_gpu(PLAN, Path("staged"), crf=17)
    assert "no memory left" in capsys.readouterr().out
    seen = gpu(broken(), FULL, broken(), None)
    with pytest.raises(RuntimeError, match="failed twice: .*no memory left"):
        encode_on_gpu(PLAN, Path("staged"), crf=17)
    assert len(seen.attempts) == 3


def test_a_missing_gpu_ends_the_stage_and_names_the_other_encoder(gpu) -> None:
    seen = gpu(GpuVideoUnavailable("NVIDIA の GPU が見つかりません"))
    with pytest.raises(GpuVideoUnavailable, match="見つかりません.*--export-encoder cpu"):
        encode_on_gpu(PLAN, Path("staged"), crf=17)
    assert seen.pauses == []
