import importlib.util
import json
import os
import sys
from types import SimpleNamespace

import pytest

from tests.support.tasks.ball_detection.desktop_hot_dataset import BUNDLE
from tests.support.tasks.ball_detection.desktop_hot_dataset import copying as copying


def test_bootstrap_keeps_input_links_on_e_and_selects_a_verified_hot_copy(copying, monkeypatch):
    module, source, hot, _ = copying
    monkeypatch.setitem(sys.modules, "copy_hot_dataset", module)
    monkeypatch.setitem(sys.modules, "state", SimpleNamespace(prepare=lambda root: None))
    spec = importlib.util.spec_from_file_location("hot_bootstrap", BUNDLE / "bootstrap_recovery.py")
    assert spec and spec.loader
    bootstrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
    monkeypatch.setattr(bootstrap, "rebuild", lambda *_: pytest.fail("Must not hardlink a D dataset into E"))
    monkeypatch.setattr(bootstrap.subprocess, "check_output", lambda *_args, **_kwargs: "inactive\n")
    old, root = source.parent / "previous", source.parent / "next"
    old.mkdir()
    (old / "production-registration-a4.json").write_text(json.dumps(dict(unit="stopped-a4.service")))
    for name in ("original", "original-preparation", "inputs", "env-original", "msda-build", "cache"):
        (old / name).mkdir()
        (old / name / "preserve.bin").write_bytes(b"immutable input")
    for name in ("storage-baseline.json", "inputs-verified.json", "environment-verified.json",
                 "environment-freeze.txt", "environment-exact-runtime.txt", "environment-missing-dependencies.txt",
                 "original-vm-pip-freeze.txt", "archive-acceptance.json", "msda-build-manifest.json",
                 "msda-numerical-check.json", "full-shape-equivalence.json"):
        (old / name).write_text("{}")
    bootstrap.main(old, root, hot_dataset=hot, dataset_source=source)
    status = json.loads((root / "recovery-bootstrap.json").read_text())
    assert status["next_queue_attempt"] == 5 and status["dataset_mode"] == "nvme_copy"
    assert (root / "dataset").resolve() == hot.resolve()
    assert os.path.samefile(old / "inputs/preserve.bin", root / "inputs/preserve.bin")
    assert not os.path.samefile(source / "index.npz", root / "dataset/index.npz")
