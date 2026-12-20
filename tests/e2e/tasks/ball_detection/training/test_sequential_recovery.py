import json
import shutil
from types import SimpleNamespace

import pytest

from src.utils.checksum import dual_sha256
from tests.support.tasks.ball_detection.sequential import load_script


@pytest.mark.parametrize("changed", [None, "source", "budget", "checkpoint", "download"])
def test_campaign_resumes_without_lost_benchmark_and_keeps_stage_budgets(
    tmp_path, monkeypatch, changed
):
    controller = load_script("run")
    code = dict(source_sha256={"train.py": "a" * 64}, torch_version="original")
    monkeypatch.setattr(controller, "source_identity", lambda: code)
    calls = []

    class Store:
        def __init__(self, *args, **kwargs):
            pass

        def publish_file(self, path):
            assert path.is_file()

    def run_one(args, architecture, frames, output, bud, **kwargs):
        calls.append((output.name, bud, kwargs))
        output.mkdir(exist_ok=True, parents=True)
        checkpoint = output / "checkpoint.pt"
        checkpoint.write_bytes(b"checkpoint")
        (output / "latest.json").write_text(
            json.dumps(
                dict(
                    update=bud.updates,
                    checkpoint=checkpoint.name,
                    sha256=dual_sha256(checkpoint),
                )
            )
        )
        (output / "run.json").write_text(json.dumps(dict(code=code)))
        (output / "COMPLETED.json").write_text(
            json.dumps(
                dict(
                    complete=True,
                    updates_completed=bud.updates,
                )
            )
        )

    monkeypatch.setattr(controller, "RcloneArtifactStore", Store)
    monkeypatch.setattr(controller, "run_one", run_one)
    benchmark = tmp_path / "benchmark.json"
    benchmark.write_text('{"selected":{"microbatch_windows":1}}')
    args = SimpleNamespace(
        workspace_root=tmp_path,
        run_id="test",
        benchmark=benchmark,
        resume=False,
        rclone_config=tmp_path / "config",
    )
    download = (
        tmp_path
        / "outputs/ball_detection/precompute/sequential_length/drive-download-20261025/progress.json"
    )
    download.parent.mkdir(parents=True)
    download.write_text(
        json.dumps(
            dict(
                complete=True,
                expected_files=1,
                verified_files=1,
                expected_bytes=1,
                verified_bytes=1,
            )
        )
    )
    controller.train(args)
    root = tmp_path / controller.Path(
        "outputs/ball_detection/train/sequential_length/test"
    )
    original_plan = (root / "plan.json").read_bytes()
    (root / "query-T32/COMPLETED.json").unlink()
    shutil.rmtree(root / "query-T64")
    (root / "COMPLETED.json").unlink()
    benchmark.unlink()
    (root / "benchmark-complete.json").unlink()
    args.benchmark, args.resume = None, True
    calls.clear()
    if changed == "source":
        code = dict(source_sha256={"train.py": "b" * 64}, torch_version="original")
    elif changed == "budget":
        plan = json.loads(original_plan)
        plan["pretraining_updates"] = 9999
        (root / "plan.json").write_text(json.dumps(plan))
    elif changed == "checkpoint":
        (root / "common-dpt-T32/checkpoint.pt").write_bytes(b"corrupt")
    elif changed == "download":
        state = json.loads(download.read_text())
        state["complete"] = False
        download.write_text(json.dumps(state))
    if changed:
        with pytest.raises(ValueError):
            controller.train(args)
        assert calls == []
        return
    controller.train(args)
    assert (root / "plan.json").read_bytes() == original_plan
    assert [name for name, _, _ in calls] == ["query-T32", "query-T64"]
    assert calls[0][2]["resume"] == root / "query-T32/checkpoint.pt"
    assert calls[1][2]["parent"] == root / "query-T32"
    first, second = calls[0][1], calls[1][1]
    assert first.updates == second.updates == 6000
    assert first.freeze_updates == second.freeze_updates == 600
    assert first.schedule_offset == 0 and second.schedule_offset == 6000
    assert first.lr(5999) == second.lr(-1)
    assert second.lr(5999) == pytest.approx(1e-6)
    assert calls[1][2]["resume"] is None
