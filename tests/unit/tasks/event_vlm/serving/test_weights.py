import hashlib
import json
from pathlib import Path
from shutil import copytree
from typing import Any

import pytest

from src.tasks.event_vlm.serving import __main__ as cli
from src.tasks.event_vlm.serving.registry import Registry


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _directory_hash(value: object) -> str:
    return _sha(json.dumps(value, sort_keys=True).encode())


@pytest.mark.parametrize(
    "historical_export", [False, True], ids=["current-export", "historical-export"]
)
def test_add_checkpoint_and_verify_prepared_weights_through_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], historical_export: bool
) -> None:
    model_root = tmp_path / "ckpt"
    hub = model_root / "base-v1" / "bf16"
    hub.mkdir(parents=True)
    (hub / "config.json").write_bytes(b"{}")
    (hub / "model.safetensors").write_bytes(b"base-tensors")
    snapshot = {"config.json": _sha(b"{}"), "model.safetensors": _sha(b"base-tensors")}
    raw = tmp_path / "download"
    adapter = raw / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_bytes(b"{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"new-adapter")
    files = {
        "adapter_config.json": _sha(b"{}"),
        "adapter_model.safetensors": _sha(b"new-adapter"),
    }
    revision = "a" * 40
    metadata = {
        "schema_version": 1,
        "identity": {
            "model": "fixture/base",
            "revision": revision,
            "base_checkpoint_sha256": None,
        },
        "files": {f"adapter/{name}": digest for name, digest in files.items()},
        "progress": {"step": 27},
    }
    (raw / "checkpoint.json").write_text(json.dumps(metadata), encoding="utf-8")
    cli.main(["fingerprint-adapter", str(raw)])
    pins = json.loads(capsys.readouterr().out)
    assert pins["adapter"]["sha256"] == _directory_hash(files)
    merged = tmp_path / "merge"
    merged.mkdir()
    (merged / "config.json").write_bytes(b"{}")
    (merged / "model.safetensors").write_bytes(b"merged-tensors")
    merged_metadata = {
        "schema_version": 1,
        "base_model": "fixture/base",
        "base_revision": revision,
        "checkpoint_sha256": pins["checkpoint_sha256"],
    }
    merged_files = {
        "config.json": _sha(b"{}"),
        "model.safetensors": _sha(b"merged-tensors"),
    }
    if not historical_export:
        metadata_bytes = json.dumps(merged_metadata).encode()
        (merged / "merged_checkpoint.json").write_bytes(metadata_bytes)
        merged_files["merged_checkpoint.json"] = _sha(metadata_bytes)
    expected = _directory_hash({"snapshot": snapshot, "checkpoint": merged_files})
    registry_doc: dict[str, Any] = {
        "schema_version": 1,
        "datasets": [],
        "models": [
            {
                "model_id": "base",
                "merged": {
                    "path": "base-v1/bf16",
                    "sha256": _directory_hash({"snapshot": snapshot}),
                },
                "source": {
                    "kind": "hub",
                    "repo_id": "fixture/base",
                    "revision": revision,
                },
            },
            {
                "model_id": "run-b",
                "merged": {
                    "path": "run-b-v1/bf16",
                    "sha256": expected if historical_export else None,
                },
                "source": {
                    "kind": "adapter",
                    "base_model_id": "base",
                    "drive_path": "outputs/example/run-b/epoch-01",
                    "drive_id": "fixture",
                    "checkpoint": {
                        "path": "run-b-v1/checkpoint.json",
                        "sha256": pins["checkpoint_sha256"],
                    },
                    "adapter": {
                        "path": "run-b-v1/adapter",
                        "sha256": pins["adapter"]["sha256"],
                    },
                },
            },
        ],
    }
    path = tmp_path / "registry.json"
    Registry.model_validate(registry_doc).save(path)
    options = [
        "--registry",
        str(path),
        "--model-id",
        "run-b",
    ]
    stage_options = [*options, "--checkpoint-root", str(model_root)]
    prepare = [
        "prepare",
        *stage_options,
        "--checkpoint",
        str(raw),
        "--merged-source",
        str(merged),
    ]
    if historical_export:
        with pytest.raises(SystemExit, match="1"):
            cli.main(prepare)
        assert "merged_checkpoint.json" in capsys.readouterr().err
        assert not (model_root / "run-b-v1").exists()
        registry_doc["models"][1]["source"]["include_merge_metadata"] = False
        Registry.model_validate(registry_doc).save(path)
        cli.main(prepare)
    else:
        cli.main([*prepare, "--candidate"])
    assert json.loads(capsys.readouterr().out)["sha256"] == expected
    if not historical_export:
        with pytest.raises(SystemExit, match="1"):
            cli.main(["verify", *stage_options])
        assert "No registered BF16 SHA-256" in capsys.readouterr().err
        registry_doc["models"][1]["merged"]["sha256"] = expected
        Registry.model_validate(registry_doc).save(path)
    cli.main(["verify", *stage_options])
    assert json.loads(capsys.readouterr().out)["sha256"] == expected

    serving_root = tmp_path / "mirror" / "ckpt"
    serving_options = [*options, "--checkpoint-root", str(serving_root)]
    with pytest.raises(SystemExit, match="2"):
        cli.main(["verify", *options])
    assert "--checkpoint-root" in capsys.readouterr().err
    copytree(hub, serving_root / "base-v1" / "bf16")
    with pytest.raises(SystemExit, match="1"):
        cli.main(["verify", *serving_options])
    assert str(serving_root / "run-b-v1") in capsys.readouterr().err
    (model_root / "run-b-v1").rename(serving_root / "run-b-v1")
    cli.main(["verify", *serving_options])
    checked = json.loads(capsys.readouterr().out)
    published = serving_root / "run-b-v1" / "bf16"
    assert checked["model_path"] == str(published)
    assert checked["sha256"] == expected
    assert checked["artifacts"][-1]["files"] == merged_files
    cli.main(["verify", *serving_options, "--format", "lora"])
    lora = json.loads(capsys.readouterr().out)
    assert lora["model_path"] == str(serving_root / "base-v1" / "bf16")
    assert lora["adapter_path"] == str(serving_root / "run-b-v1" / "adapter")
    if historical_export:
        (published / "merged_checkpoint.json").write_text(json.dumps(merged_metadata))
    else:
        (published / "model.safetensors").write_bytes(b"wrong")
    with pytest.raises(SystemExit, match="1"):
        cli.main(["verify", *serving_options])
    assert "SHA-256 mismatch" in capsys.readouterr().err


def test_fetch_checks_config_kind_before_producing_any_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_fetch(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Drive fetch began before input validation")

    monkeypatch.setattr(cli, "fetch_adapter", unexpected_fetch)
    output = tmp_path / "download" / "adapter"
    with pytest.raises(SystemExit, match="1"):
        cli.main(
            [
                "fetch-adapter",
                "--model-id",
                "m2-a1-e03",
                "--rclone-config",
                str(tmp_path),
                "--output",
                str(output),
            ]
        )
    assert "rclone_config must be an existing file" in capsys.readouterr().err
    assert not output.parent.exists()
