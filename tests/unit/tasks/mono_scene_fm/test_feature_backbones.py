"""Check time, grid orientation, native terminal images, and fused-query slicing."""

import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from src.tasks.mono_scene_fm.features import encoders, smoke
from src.tasks.mono_scene_fm.features.backbones import backbone
from src.tasks.mono_scene_fm.models.transformer import pack_cells


def test_sources_and_sizes() -> None:
    for key, layout in {
        "q4": [2, 14, 24, 2048],
        "q35": [2, 14, 24, 2560],
        "q38": [2, 14, 24, 5120],
        "dinov3": [3, 28, 48, 1024],
        "vjepa": [2, 28, 48, 1664],
        "vjepab": [2, 28, 48, 768],
        "da3": [3, 32, 54, 2048],
    }.items():
        config = backbone(key)
        assert config.spec.shape(3) == layout
        assert len(config.layout()["revision"]) == 40
    assert backbone("da3").size({"frames": 1056}) == 1056 * 32 * 54 * 2048 * 2


def test_vitb_reads_32_frames_every_24_and_says_so() -> None:
    config = backbone("vjepab")
    assert encoders.video_windows(config, 71) == [
        (0, 32, 0, 28),
        (24, 56, 28, 52),
        (38, 70, 52, 70),
        (70, 71, 70, 71),
    ]
    layout = config.layout()
    assert (layout["chunk"], layout["stride"]) == (32, 24)
    # The finished versions keep their identity and their windows.
    old = backbone("vjepa")
    assert old.layout()["chunk"] == 64 and "stride" not in old.layout()
    assert encoders.video_windows(old, 71) == list(encoders.windows(71, 64))


@pytest.mark.parametrize("n", [1, 17, 63, 64, 65, 66, 96, 97, 143, 151, 1056])
def test_window_centers_and_seams(n: int) -> None:
    config = backbone("vjepa")
    config = replace(
        config, spec=config.spec.model_copy(update={"dim": 2, "grid": (1, 1)})
    )

    def encode(start: int, end: int) -> torch.Tensor:
        assert end - start == 1 or (end - start) % 2 == 0
        # Encode absolute pair ID in two exactly representable components,
        # and inject a window-dependent difference in the second channel.
        index = torch.arange(start, end, 2) // 2
        return (
            torch.stack((index % 100, index // 100 + start // 32), dim=-1)
            .reshape(-1, 1, 1, 2)
            .bfloat16()
        )

    grid, report = encoders.encode_video(config, n, encode)
    assert grid.shape == ((n + 1) // 2, 1, 1, 2)
    for j, x in enumerate(grid):
        assert x[0, 0, 0] == j % 100
    assert report["singleton_frame"] == (n - 1 if n % 2 else None)
    if n == 143:
        assert report["windows"] == [
            [0, 64, 0, 48],
            [32, 96, 48, 80],
            [64, 128, 80, 112],
            [96, 142, 112, 142],
            [142, 143, 142, 143],
        ]
        assert grid[[23, 24, 39, 40, 55, 56], 0, 0, 1].tolist() == [0, 1, 1, 2, 2, 3]
        assert len(report["overlap"]) == 3
        assert all(
            row["shared_grids"] == 16 and row["max_abs"] == 1
            for row in report["overlap"]
        )


@pytest.mark.parametrize("name", ["dinov3", "da3", "vjepa", "vjepab"])
def test_official_output_orientation_and_packing(name: str) -> None:
    cfg = backbone(name)
    cfg = replace(cfg, spec=cfg.spec.model_copy(update={"dim": 1}))
    h, w = cfg.spec.grid
    # row-major grid with different horizontal, vertical and temporal deltas
    stamps = torch.zeros(2, h, w, 1)
    stamps[:, :2, :2, 0] = torch.tensor([[[1, 2], [4, 8]], [[10, 20], [40, 80]]])
    tokens = stamps.flatten(1, 2)

    class Model:
        def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            assert x.shape == (2, 3, 448, 768)
            return {"x_norm_patchtokens": tokens}

        def __call__(self, x: torch.Tensor) -> Any:
            if name.startswith("vjepa"):
                assert x.shape == (1, 3, 4, 448, 768)
                return tokens.reshape(1, -1, 1)
            assert x.shape == (2, 1, 3, 448, 756)
            return ((tokens[:, None], None),), []

    rgb = torch.zeros(2 * cfg.spec.frame_stride, 448, 768, 3, dtype=torch.uint8)
    grid = encoders.forward(cfg, Model(), rgb)
    assert torch.equal(grid, stamps)
    assert pack_cells(grid)[:, 0, 0].tolist() == [[1, 2, 4, 8], [10, 20, 40, 80]]
    if name.startswith("vjepa"):
        with pytest.raises(ValueError, match="Odd"):
            encoders.forward(cfg, Model(), rgb[:3])


def test_query_slicing_keeps_all_keys() -> None:
    q, k, v = torch.randn(3, 1, 2, 1057, 8)
    expected = F.scaled_dot_product_attention(q, k, v)
    with smoke.attention(1024) as calls:
        actual = F.scaled_dot_product_attention(q, k, v)
    torch.testing.assert_close(actual, expected)
    assert calls == {"cpu": 2}
    with pytest.raises(ValueError, match="noncausal"), smoke.attention(1024):
        F.scaled_dot_product_attention(q, k, v, is_causal=True)


def test_normalization() -> None:
    frame = torch.tensor([0, 255, 0], dtype=torch.uint8).expand(1, 448, 768, 3)
    x = encoders.normalize(frame, 756)
    torch.testing.assert_close(
        x[0, :, 120, 501], torch.tensor([-0.485 / 0.229, 0.544 / 0.224, -0.406 / 0.225])
    )


def test_layer_profiles_split_query_only() -> None:
    cfg = backbone("dinov3")
    cfg = replace(cfg, spec=cfg.spec.model_copy(update={"dim": 4}))

    class Block(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(x, x, x)

    class FakeViT:
        blocks = [Block(), Block()]

        def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            values = (
                x[:, 0, ::16, ::16].reshape(len(x), 1, 1344, 1).expand(-1, -1, -1, 4)
            )
            for block in self.blocks:
                values = block(values)
            return {"x_norm_patchtokens": values[:, 0]}

    result = smoke.encoder_controls(
        cfg, FakeViT(), torch.zeros(2, 448, 768, 3, dtype=torch.uint8)
    )
    assert result["all_tokens"]["mean_cosine"] > 0.99999
    assert len(result["by_window"][0]["layers"]) == 2
    assert result["by_window"][0]["layers"][0]["max_abs"] < 1e-4


def test_extraction_plan_no_submission(tmp_path: Path) -> None:
    import subprocess

    entry = Path("src/tasks/mono_scene_fm/scripts/meiji/submit.sh")
    for stage, name, minutes in [
        ("smoke", "q35", 45),
        ("subset", "da3", 60),
        ("extremes", "dinov3", 60),
        ("all", "vjepa", 240),
    ]:
        plan = subprocess.check_output(
            ["bash", str(entry), "plan", stage, name, "20261222T123456Z-a567"],
            text=True,
        )
        assert f"--wall-minutes {minutes}" in plan and "--gpu-wait 15m" in plan
        assert (
            f"feature_env.sh {stage} {name}" in plan
            and "--resume-of 20261222T123456Z-a567" in plan
        )
    web = subprocess.check_output(
        ["bash", str(entry), "plan", "e026", "vjepa"], text=True
    )
    assert "feature_env.sh all vjepa web" in web and "--wall-minutes 90" in web
    assert "e026-vjepa-web" in web and "--resume-of" not in web
    for stage, job, minutes in [
        ("vjepa-trial", "feature_env.sh subset vjepa meiji3", 30),
        ("vjepa", "feature_env.sh all vjepa meiji3", 180),
        ("ball-trial", "meiji3_ball.sh ball-trial ''", 30),
        ("people-trial", "meiji3_people.sh people-trial ''", 45),
        ("people", "meiji3_people.sh people ''", 360),
        ("bodies", "meiji3_people.sh bodies ''", 45),
        ("fills", "meiji3_people.sh fills ''", 45),
    ]:
        plan = subprocess.check_output(
            ["bash", str(entry), "plan", "e028", stage], text=True
        )
        assert job in plan and f"--wall-minutes {minutes} " in plan
        assert f"generate/e028-{stage} " in plan
    for stage, job, minutes in [
        ("timing", "e035_timing.sh timing", 90),
        ("windows", "e035_timing.sh windows", 20),
        ("film", "e035_timing.sh film", 20),
        ("vjepab", "feature_env.sh all vjepab allmatch", 180),
        ("vjepab-mirrored", "feature_env.sh all vjepab allmatch-mirrored", 180),
    ]:
        plan = subprocess.check_output(
            ["bash", str(entry), "plan", "e035", stage], text=True
        )
        assert plan.rstrip().endswith(job) and f"--wall-minutes {minutes} " in plan
    run = "20261229T010203Z-ab12"
    for arguments, job, purpose in [
        (["train"], "e035_run.sh train e035-selfcorrect", "train"),
        (
            ["train", run],
            f"e035_run.sh train e035-selfcorrect --resume {run}",
            "train",
        ),
        (
            ["evaluate", run],
            f"e035_run.sh evaluate e035-selfcorrect {run} all",
            "evaluate",
        ),
    ]:
        plan = subprocess.check_output(
            ["bash", str(entry), "plan", "e035", *arguments], text=True
        )
        assert plan.rstrip().endswith(job)
        assert f"--outputs outputs/mono_scene_fm/{purpose}/e035-{purpose} " in plan
        # The run and the process that holds its grids share the GPU, for two days.
        memory = "--mem 256G --mem-later 40G@90m --wall-minutes 2880 "
        shared = memory in plan and "-mode shared " in plan
        assert shared == (purpose == "train")
        assert ("--resume-of" in plan) == (arguments == ["train", run])
    plan = subprocess.check_output(
        ["bash", str(entry), "plan", "e035", "smoke"], text=True
    )
    assert plan.rstrip().endswith("e035_run.sh smoke") and "-mode shared " in plan
    assert "--outputs outputs/mono_scene_fm/generate/e035-smoke " in plan
    assert "--mem 64G --wall-minutes 90 " in plan
    # The record of the first run, if it is on this machine, names the commit it needs.
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    record = tmp_path / "runs" / run / "record/status.json"
    record.parent.mkdir(parents=True)
    for trained, code, said in (
        (None, 0, "The job itself looks for it"),
        (commit, 0, ""),
        ("a" * 40, 1, "Go on from a checkout of that commit"),
    ):
        if trained is not None:
            outputs = f"outputs/mono_scene_fm/train/e035-train/{run}"
            doc = dict(git=dict(commit=trained), outputs=dict(drive_path=outputs))
            record.write_text(json.dumps(doc))
        done = subprocess.run(
            ["bash", str(entry), "plan", "e035", "train", run],
            env=os.environ | dict(TENNIS_MEIJI_IA_ROOT=str(tmp_path)),
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == code and bool(done.stdout) == (code == 0)
        assert said in done.stderr if said else not done.stderr
    for wrong in (["evaluate"], ["train", "latest"], ["timing", run], ["smoke", run]):
        with pytest.raises(subprocess.CalledProcessError):
            subprocess.run(["bash", str(entry), "plan", "e035", *wrong], check=True)
    legacy = subprocess.check_output(
        ["bash", str(entry), "plan", "s1diag", "m001-qwen4-v1", "1024"], text=True
    )
    assert "job.sh s1diag m001-qwen4-v1 1024" in legacy
    with pytest.raises(subprocess.CalledProcessError):
        subprocess.run(["bash", str(entry), "plan", "s0", "q38"], check=True)
    with pytest.raises(subprocess.CalledProcessError):
        subprocess.run(["bash", str(entry), "plan", "e026", "da3"], check=True)
    with pytest.raises(subprocess.CalledProcessError):
        subprocess.run(["bash", str(entry), "plan", "e028", "bodies-trial"], check=True)


def test_the_stages_of_e038() -> None:
    entry = Path("src/tasks/mono_scene_fm/scripts/meiji/submit.sh").resolve()
    run, before = "20261229T010203Z-ab12", "20261230T010203Z-ab12"

    def plan(*arguments: str) -> str:
        command = ["bash", str(entry), "plan", "e038", *arguments]
        done = subprocess.run(command, text=True, capture_output=True)
        return done.stdout if done.returncode == 0 else ""

    found = plan("check", "--after", before)
    assert found.rstrip().endswith("e035_run.sh e038 check")
    assert "--mem 64G --wall-minutes 90 " in found and f"--after {before} " in found
    assert "--outputs outputs/mono_scene_fm/generate/e038-rollout-check " in found
    assert "--issue 5081 " in found
    found = plan("train", "--resume", run)
    assert found.rstrip().endswith(f"e035_run.sh e038 train --resume {run}")
    assert "--mem 256G --mem-later 40G@90m --wall-minutes 2880 " in found
    assert f"--resume-of {run} " in found
    # ``Study.outputs`` looks for its checkpoints there.
    assert "--outputs outputs/mono_scene_fm/train/e038-rollout-train " in found
    found = plan("pilot", "--after", before)
    assert found.rstrip().endswith("e035_run.sh e038 pilot")
    assert "--mem 256G --mem-later 40G@90m --wall-minutes 480 " in found
    assert "--outputs outputs/mono_scene_fm/train/e038-pilot-train " in found
    found = plan("gradients", run)
    assert found.rstrip().endswith(f"e035_run.sh e038 gradients {run}")
    assert "--outputs outputs/mono_scene_fm/generate/e038-pilot-gradients " in found
    for wrong in (["check", "--resume", run], ["train", run], ["evaluate"], []):
        assert not plan(*wrong)
    assert not plan("gradients") and not plan("gradients", run, "--resume", run)
