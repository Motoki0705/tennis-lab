import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

BUNDLE = Path("knowledge/runs/run-ball-arch-desktop-20261113")


@pytest.fixture
def copying(monkeypatch, tmp_path):
    def load(name):
        spec = importlib.util.spec_from_file_location("hot_dataset_" + name, BUNDLE / (name + ".py"))
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    monkeypatch.setitem(sys.modules, "rebuild_dataset", load("rebuild_dataset"))
    monkeypatch.setitem(sys.modules, "guard", load("guard"))
    module = load("copy_hot_dataset")
    canonical = tmp_path / "canonical"
    source = canonical / "dataset"
    source.mkdir(parents=True)
    entries = []
    for name, content in [("index.npz", b"asymmetric index"), ("videos/example.mp4", b"video payload")]:
        path = source / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(content)
        entries.append(dict(path=name, size_bytes=len(content), sha256=hashlib.sha256(content).hexdigest()))
    declaration = source / "distribution.json"
    declaration.write_text(json.dumps(dict(files=entries)))
    monkeypatch.setattr(module, "DISTRIBUTION", hashlib.sha256(declaration.read_bytes()).hexdigest())
    monkeypatch.setattr(module, "PAYLOAD_FILES", 2)
    monkeypatch.setattr(module, "PAYLOAD_BYTES", 29)
    monkeypatch.setattr(module, "E_DRIVE", canonical)
    monkeypatch.setattr(module, "d_drive_available", lambda: 20 * 1024**3)
    monkeypatch.setattr(module, "e_drive_available", lambda: 20 * 1024**3)
    return module, source, tmp_path / "hot", tmp_path / "receipt.json"
