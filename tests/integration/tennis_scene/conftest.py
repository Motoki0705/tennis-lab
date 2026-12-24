import pytest


@pytest.fixture(autouse=True)
def without_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exports behave the same on every computer, and wait for nobody's use of the GPU."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
