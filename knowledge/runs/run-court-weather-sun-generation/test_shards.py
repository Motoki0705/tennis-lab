from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from frozen_views import IMAGE_SIZE, VIEW_SCHEMA, FrozenViews, sha256
from PIL import Image
from shards import ShardFailed, main, run_shards

from src.synthetic_data_generation.scene_contract import RigidTransform, SceneCamera
from src.tasks.court_detection.data.contracts import CourtSampleRecord

FAKE_VENDOR = """
import argparse
import json
import shutil
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--fixture', type=Path, required=True)
parser.add_argument('--case', required=True)
parser.add_argument('--request', type=Path, required=True)
args = parser.parse_args()
r = json.loads(args.request.read_bytes())
assert r['schema'] == 'court_weather_sun_shard_request_v1'
with (args.fixture / 'invocations.jsonl').open('a') as f:
    print(json.dumps(r), file=f)
marker = args.fixture / 'failed-once'
if args.case == 'later-failure' and r['shard_index'] == 1 and not marker.exists():
    marker.touch()
    sys.exit(73)
images = Path(r['output_directory'])
for row in r['samples']:
    target = images / (row['base_sample_id'] + '.jpg')
    if args.case != 'missing':
        source = {'size': 'wrong', 'original': 'a0', 'corrupt': 'corrupt'}.get(args.case, 'edited')
        shutil.copyfile(args.fixture / (source + '.jpg'), target)
if args.case == 'extra':
    shutil.copyfile(args.fixture / 'edited.jpg', images / 'extra.jpg')
Path(r['result_path']).write_text(json.dumps({
    'schema': 'court_weather_sun_shard_result_v1',
    'peak_vram_mib': 12.5,
}))
"""


def _fixture(tmp_path, *, edits, case):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    generator = tmp_path / "fake.py"
    generator.write_text(FAKE_VENDOR)
    Image.new("RGB", IMAGE_SIZE, (79, 42, 9)).save(tmp_path / "a0.jpg")
    Image.new("RGB", IMAGE_SIZE, (63, 129, 196)).save(tmp_path / "edited.jpg")
    Image.new("RGB", (37, 48)).save(tmp_path / "wrong.jpg")
    (tmp_path / "corrupt.jpg").write_bytes(b"\xff\xd8bad JPEG\xff\xd9")
    a0_sha = sha256((tmp_path / "a0.jpg").read_bytes())
    (inputs / "pool").mkdir()
    selection_files = {}
    for role in ("train", "fit_val"):
        file = inputs / "pool" / f"{role}.json"
        file.write_text("{}")
        selection_files[role] = {
            "path": file.relative_to(inputs).as_posix(),
            "sha256": sha256(file.read_bytes()),
        }

    pose = RigidTransform.identity()
    camera = SceneCamera(
        "fixture",
        0,
        *IMAGE_SIZE,
        (489.0, 0, 470.0, 0, 503.0, 273.0, 0, 0, 1),
        pose,
        "a0.jpg",
    )
    rows = []
    for i in range(edits + 1):
        key = f"{i + 1:064x}"
        rows.append(
            {
                "base_sample_id": key,
                "sample_id": f"B00:{key}",
                "camera": {**camera.to_dict(), "camera_id": key},
                "camera_to_nht_scene": pose.to_list(),
                "a0_jpeg": {"sha256": a0_sha},
                "sparse_row_sha256": sha256(key.encode()),
                "edit": {
                    "weather": {
                        "kind": "rain",
                        "strength": "weak",
                        "time_tick": 7,
                        "particle_seed": 123,
                    },
                    "sun": {"azimuth_deg": 90, "elevation_deg": 45},
                }
                if i < edits
                else None,
            }
        )
    path = inputs / "view-manifest.json"
    path.write_text(
        json.dumps(
            {
                "schema": VIEW_SCHEMA,
                "samples": {"train": rows},
                "selection_files": selection_files,
            }
        )
    )
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_text("pinned test checkpoint")
    settings = tmp_path / "settings.json"
    settings.write_text('{"steps": 32}')
    info = tmp_path / "info.json"
    info.write_text(
        json.dumps({"generator_commit": "f" * 40, "dependencies": {}, "weights": {}})
    )
    argv = [sys.executable, str(generator), "--fixture", str(tmp_path), "--case", case]
    return FrozenViews.read(inputs, sha256(path.read_bytes())), {
        "condition": "W1",
        "method": "fixture",
        "shard_size": 64,
        "checkpoint": checkpoint,
        "settings": settings,
        "generator_info": info,
        "command": argv,
    }


def _invocations(root):
    return [
        json.loads(line)
        for line in (root / "invocations.jsonl").read_text().splitlines()
    ]


def test_failure_exit_code_resume_and_same_edit_ids(tmp_path, monkeypatch):
    views, config = _fixture(tmp_path, edits=65, case="later-failure")
    output = tmp_path / "generation"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "shards.py",
            "--inputs",
            str(views.root),
            "--view-manifest-sha256",
            views.sha,
            "--condition",
            config["condition"],
            "--method",
            config["method"],
            "--checkpoint",
            str(config["checkpoint"]),
            "--settings",
            str(config["settings"]),
            "--generator-info",
            str(config["generator_info"]),
            "--output",
            str(output),
            "--",
            *config["command"],
        ],
    )
    assert main() == 73
    assert not (output / "publication").exists()
    assert not (output / "shards/0001").exists()
    first_receipt = (output / "shards/0000/receipt.json").read_bytes()
    failure = json.loads((output / "attempts/0001/001.json").read_bytes())
    assert failure["status"] == "failed" and failure["exit_code"] == 73
    assert failure["failures"][0]["base_sample_id"] == f"{65:064x}"
    assert main() == 0
    requests = _invocations(tmp_path)
    assert [r["shard_index"] for r in requests] == [0, 1, 1]
    assert [r["attempt"] for r in requests] == [1, 1, 2]
    assert requests[1]["input_sha256"] == requests[2]["input_sha256"]
    assert requests[1]["samples"] == requests[2]["samples"]
    assert len(requests[0]["samples"]) == 64
    assert requests[0]["samples"][0]["K"][2] == 470.0
    assert requests[0]["samples"][0]["weather"]["time_tick"] == 7
    assert "sun" not in requests[0]["samples"][0]
    assert (output / "shards/0000/receipt.json").read_bytes() == first_receipt
    assert json.loads(first_receipt)["peak_vram_mib"] == 12.5
    edited = list((output / "publication/edited-jpegs").iterdir())
    assert len(edited) == 65
    assert f"{66:064x}.jpg" not in {image.name for image in edited}
    assert main() == 0 and len(_invocations(tmp_path)) == 3


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("size", "JPEG size"),
        ("corrupt", "cannot identify image"),
        ("missing", "Missing required JPEG"),
        ("extra", "Unexpected image"),
        ("original", "equals the original"),
    ],
)
def test_invalid_images_fail_without_publishing(tmp_path, case, error):
    views, config = _fixture(tmp_path, edits=1, case=case)
    output = tmp_path / "generation"
    with pytest.raises(ShardFailed, match=error) as failure:
        run_shards(views, output, **config)
    assert failure.value.exit_code == 1
    assert not (output / "publication").exists()
    assert not (output / "shards/0000").exists()
    attempt = json.loads((output / "attempts/0000/001.json").read_bytes())
    assert error in attempt["failures"][0]["error"]
    assert attempt["failures"][0]["base_sample_id"] == f"{1:064x}"


def test_committed_shard_integrity_and_configuration_are_enforced(tmp_path):
    views, config = _fixture(tmp_path, edits=1, case="ok")
    output = tmp_path / "generation"
    run_shards(views, output, **config)
    (output / "shards/0000/images" / f"{1:064x}.jpg").write_bytes(b"changed bytes")
    with pytest.raises(ValueError, match="Committed JPEG"):
        run_shards(views, output, **config)
    config["checkpoint"].write_text("drift")
    with pytest.raises(ValueError, match="Generation inputs changed"):
        run_shards(views, output, **config)
    assert len(_invocations(tmp_path)) == 1


def test_shard_bundle_is_accepted_by_foundation_publisher(tmp_path, monkeypatch):
    views, config = _fixture(tmp_path, edits=1, case="ok")
    config["condition"] = "S2"
    bundle = run_shards(views, tmp_path / "generation", **config)
    request = _invocations(tmp_path)[0]["samples"][0]
    assert request["sun"]["azimuth_deg"] == 90 and "weather" not in request
    publisher_path = (
        Path(__file__).resolve().parents[1]
        / "run-court-weather-sun-foundation/publish.py"
    )
    spec = importlib.util.spec_from_file_location(
        "foundation_publisher", publisher_path
    )
    assert spec is not None and spec.loader is not None
    publish = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publish)
    row = views.rows("train")[0]
    record = CourtSampleRecord(
        row["sample_id"],
        "train",
        Path("fixture.jpg"),
        Path("fixture.json"),
        {"width": IMAGE_SIZE[0], "height": IMAGE_SIZE[1]},
    )
    # The foundation owns the full frozen 1,024-ID baseline and subset validation.
    # Supply a one-record baseline to exercise its real provenance and variant checks.
    monkeypatch.setattr(
        publish,
        "SyntheticCourtDatasetSubsetInput",
        lambda config: SimpleNamespace(records=lambda role: [record]),
    )
    monkeypatch.setattr(
        publish,
        "baseline_jpegs",
        lambda a0, rows: {record.sample_id: (tmp_path / "a0.jpg").read_bytes()},
    )
    result = publish.publish(
        views.root, views.sha, "S2", bundle / "edited-jpegs", bundle / "provenance.json"
    )
    variant = json.loads((result / "variant.json").read_bytes())
    [replacement] = variant["replacements"]
    assert replacement["sample_id"] == record.sample_id
    jpeg = (result / replacement["path"]).read_bytes()
    assert replacement["sha256"] == sha256(jpeg)
    assert jpeg == (tmp_path / "edited.jpg").read_bytes()
