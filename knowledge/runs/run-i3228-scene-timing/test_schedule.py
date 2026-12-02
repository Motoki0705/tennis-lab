"""Schedule contracts for model/CPU dependencies and exclusive resources."""

import pytest
from schedule import Task, cpu_exposure, schedule


def test_model_cpu_model_edges_allow_other_clip_to_run():
    rows = {
        f"{clip}/{kind}": Task(duration, resource, parents, kind)
        for clip in ("a", "b")
        for kind, duration, resource, parents in (
            ("detection", 3.0, "gpu", ()),
            ("analysis", 2.0, "cpu", (f"{clip}/detection",)),
            ("body", 1.0, "gpu", (f"{clip}/analysis",)),
        )
    }
    timing, critical_path = schedule(rows, 1)
    serial, _ = schedule(rows, 1, serial=True)
    assert critical_path == 6.0
    assert timing["a/analysis"] == (3.0, 5.0)
    assert timing["b/detection"] == (3.0, 6.0)
    assert timing["a/body"] == (6.0, 7.0)
    assert max(end for _, end in timing.values()) == 9.0
    assert max(end for _, end in serial.values()) == 12.0
    assert cpu_exposure(rows, timing)["analysis"] == {
        "wall_s": 4.0,
        "overlap_s": 3.0,
        "exposed_s": 1.0,
        "wall_over_overlap": pytest.approx(4 / 3),
    }


def test_cpu_workers_do_not_parallelize_shared_progress_writes():
    rows = {
        "a": Task(5, "writer", (), "progress"),
        "b": Task(3, "writer", (), "progress"),
        "other": Task(2, "cpu", (), "work"),
    }
    timing, _ = schedule(rows, 8)
    assert timing == {"other": (0, 2), "a": (0, 5), "b": (5, 8)}
