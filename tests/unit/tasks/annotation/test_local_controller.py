"""A blocked camera cannot end a run while another still needs services."""

from src.tasks.annotation.__main__ import run_finished


def test_blocked_run_must_wait_for_live_work() -> None:
    assert not run_finished({"state": "blocked", "live": True})
    assert run_finished({"state": "blocked", "live": False})
    assert not run_finished({"state": "running", "live": False})
