"""Verify that an LSF pilot requires matching production CPU evidence."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("fog_width", [720, 352])
def test_pilot_checks_both_effects_before_running(
    tmp_path: Path, fog_width: int
) -> None:
    stage = tmp_path / "stage"
    inputs = stage / "inputs"
    inputs.mkdir(parents=True)
    work = tmp_path / "work"
    work.mkdir()
    views_sha = "1" * 64
    track_shas = {"rain": "2" * 64, "fog": "3" * 64}
    manifest = f"{views_sha}  sds-inputs/views.json\n" + "".join(
        f"{digest}  mpm-{effect}/manifest.json\n"
        for effect, digest in track_shas.items()
    )
    (inputs / "transfer.sha256").write_text(manifest)
    (inputs / "meiji_sds_smoke.sh").write_text('printf "%s %s %s\\n" "$4" "$5" "$6"\n')
    for effect, digest in track_shas.items():
        (stage / f"preflight-{effect}.json").write_text(
            json.dumps(
                {
                    "event": "sds_input_preflight",
                    "view_count": 429,
                    "plan": {
                        "effect": effect,
                        "frames": 9,
                        "width": fog_width if effect == "fog" else 720,
                        "height": 480,
                        "updates": 1000,
                        "clip_start": 491,
                        "cfg_execution": "batch",
                        "tracks_sha256": digest,
                        "views_sha256": views_sha,
                    },
                }
            )
        )
    script = Path(__file__).with_name("meiji_sds_after_stage.sh")
    result = subprocess.run(
        [
            "bash",
            str(script),
            str(work),
            str(stage),
            hashlib.sha256(manifest.encode()).hexdigest(),
            "rain",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if fog_width == 720:
        assert (result.returncode, result.stdout.strip()) == (0, "rain 3 491")
    else:
        assert result.returncode != 0
        assert not result.stdout
        assert "preflight changed for fog" in result.stderr
