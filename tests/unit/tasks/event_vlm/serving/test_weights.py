from pathlib import Path

import pytest

from src.tasks.event_vlm.serving import __main__ as cli
from src.tasks.event_vlm.serving.registry.weights import (
    adapter_identity_sha256,
    require_digest,
)


def test_adapter_pin_binds_contents_independently_of_key_order(tmp_path: Path) -> None:
    files = {"z": "a" * 64, "a": "b" * 64}
    pin = adapter_identity_sha256(files)
    assert adapter_identity_sha256(dict(reversed(files.items()))) == pin
    files["z"] = "c" * 64
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        require_digest(tmp_path, adapter_identity_sha256(files), pin)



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
