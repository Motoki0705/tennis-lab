"""The production transfer rejects mismatched tracks before packaging."""

import hashlib
import json
from pathlib import Path

import package_sds_production as production
import pytest


@pytest.mark.parametrize("change", ["proxy", "track"])
def test_track_inventory_checks_geometry_and_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    monkeypatch.setattr(production, "TICK_COUNT", 3)
    plan = {
        "config_sha256": {"rain": "rain-config"},
        "proxy_mesh_sha256": "shared-proxy",
        "domain_sha256": "court-floor",
    }
    entries: list[dict[str, str | int]] = []
    manifest = {
        "complete": True,
        "schema": "fixed_weather_tracks_v1",
        "effect": "rain",
        "scheduled_ticks": 3,
        "seed": 42,
        "config_sha256": "rain-config",
        "mesh_sha256": "shared-proxy",
        "ground_sha256": "court-floor",
        "points_sha256": "final-cloud",
        "ticks": entries,
    }
    for tick, payload in enumerate((b"one", b"two", b"three")):
        (tmp_path / f"{tick:06d}.npy").write_bytes(payload)
        entries.append(
            {"sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}
        )
    metadata = tmp_path / "manifest.json"
    metadata.write_text(json.dumps(manifest))
    inventory = production.track_inventory(tmp_path, "rain", plan, "final-cloud")
    assert inventory["000002.npy"] == hashlib.sha256(b"three").hexdigest()

    if change == "proxy":
        manifest["mesh_sha256"] = "superseded-proxy"
        metadata.write_text(json.dumps(manifest))
        message = "tracks do not match the frozen production plan"
    else:
        (tmp_path / "000001.npy").write_bytes(b"bad")
        message = "Changed input .*000001"
    with pytest.raises(ValueError, match=message):
        production.track_inventory(tmp_path, "rain", plan, "final-cloud")
