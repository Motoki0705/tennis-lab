import json
import os
from pathlib import Path
from types import SimpleNamespace

from tests.support.tennis_scene.temporal_comparison import tools as tools


def test_paired_codino_uses_two_isolated_pt16_cases_with_pinned_source(
    tools, tmp_path, monkeypatch
):
    runner, codino = tools.paired_speed, tools.codino_speed
    root = tmp_path / "codino-assets"
    root.mkdir()
    manifest = tmp_path / "speed-manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "blocks": [
                    {
                        "clip_id": f"clip-{block}",
                        "camera_id": "cam0",
                        "start": 0,
                        "stop_exclusive": 130,
                        "warmup_frames": 30,
                    }
                    for block in range(3)
                ],
                "measured_before_warmup_filter": 390,
            }
        )
    )
    checks = []
    monkeypatch.setattr(runner, "pinned_source", lambda: checks.append("source"))
    monkeypatch.setattr(runner, "verify_ops", checks.append)
    args = SimpleNamespace(
        manifest=manifest,
        codino_assets=root,
        codino_inventory=None,
        quiet_repeat=None,
        trt16=[],
        cohort=tmp_path / "cohort",
        source=tmp_path / "source",
        artifacts=tmp_path / "control-artifacts",
        assets=tmp_path / "temporal-assets",
        temporal_python=tmp_path / "python",
    )
    plan = runner._plan(args)
    assert checks == ["source", root]
    assert len(plan["conditions"]) == 12
    assert not set(runner.OPTIONAL_TRT).intersection(plan["conditions"])
    assert plan["codino"]["commit"] == "829cda0d08fde4b5347a26e28a565d8f7c31266a"

    for condition in codino.CONDITIONS:
        destination = tmp_path / condition
        command, receipt = runner._command(condition, plan, destination)
        assert command[0] == plan["control_python"]
        assert Path(command[3]).name == "codino_speed.py"
        assert command[command.index("--model") + 1] == condition.removesuffix("/pt16")
        assert command[command.index("--codino-assets") + 1] == str(root)
        assert command[command.index("--manifest") + 1] == str(manifest)
        assert receipt == destination / "paired-speed.json"
        environment = runner._case_environment(condition, plan)
        assert environment["PYTHONPATH"].split(os.pathsep)[1:4] == [
            str(root / name) for name in ("Co-DETR", "mmcv-v1.5.0", "python-deps")
        ]
        assert [
            environment[key]
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        ] == ["4", "4", "1"]
    assert (
        "Co-DETR"
        not in runner._case_environment("taq-pt16-stride1", plan)["PYTHONPATH"]
    )
