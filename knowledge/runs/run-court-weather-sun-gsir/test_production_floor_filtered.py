"""Check the frozen receiver order and the A4 direct-light prerequisite."""

from pathlib import Path

import numpy as np
import pytest
from check_floor_filtered_shadows import PLAN as GATE_PLAN
from check_floor_filtered_shadows import RECEIPT, RESULT
from make_request import reference, write_json
from production_floor_filtered import all_receiver_points, require_direct


def test_saved_a3_rows_reconstruct_a2_points_in_the_original_order() -> None:
    previous = {
        "points_nht": np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float32)
    }
    a3 = {
        "a2_row": np.array([-1, 2, 0, -1]),
        "points_nht": np.array([[11, 12, 13], [21, 22, 23]], dtype=np.float32),
    }
    np.testing.assert_array_equal(
        all_receiver_points(a3, previous),
        [[11, 12, 13], [7, 8, 9], [1, 2, 3], [21, 22, 23]],
    )


@pytest.mark.parametrize(
    "issue",
    [
        None,
        "incomplete",
        "wrong_light",
        "false_shadow",
        "new_dark",
        "unexplained_area",
        "post_failed",
    ],
)
def test_a4_direct_check_uses_saved_counts_and_post_results(
    tmp_path: Path, issue: str | None
) -> None:
    pin = {"fork_commit": "a" * 40, "wheel_sha256": "b" * 64}
    lights: dict[str, dict] = {
        f"a{azimuth:03}-e{elevation}-i100": {
            "a4_false": 0,
            "a4_real": 22,
            "v2_real": 20,
            "v2_false": 5,
            "v2_real_became_lit": 1,
            "v2_false_stayed_shadowed": 3,
            "v2_lit_became_shadowed": 0,
        }
        for azimuth in (0, 90, 180, 270)
        for elevation in (45, 75)
    }
    gate = tmp_path / "gate.json"
    write_json(gate, {"schema": GATE_PLAN, "lights": dict.fromkeys(lights)})
    for key, row in lights.items():
        if key.startswith(("a090-", "a270-")):
            row["net_post"] = {
                "pass": not (issue == "post_failed" and key == "a270-e45-i100")
            }
    first = "a000-e45-i100"
    if issue == "incomplete":
        del lights[first]
    if issue == "wrong_light":
        lights["a000-e15-i100"] = lights.pop(first)
    if issue == "false_shadow":
        lights[first]["a4_false"] = 1
    if issue == "new_dark":
        lights[first]["v2_lit_became_shadowed"] = 1
    if issue == "unexplained_area":
        lights[first]["a4_real"] = 24
    result = tmp_path / "result.json"
    write_json(result, {"schema": RESULT, "passed": False, "lights": lights})
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text('{"status":"completed"}\n')
    receipt = tmp_path / "receipt.json"
    write_json(
        receipt,
        {
            "schema": RECEIPT,
            "plan_sha256": reference(gate)["sha256"],
            "passed": False,
            "result": reference(result),
            "metrics": reference(metrics),
            **pin,
        },
    )
    plan = {"direct_receipt": reference(receipt), "gate_plan": reference(gate)}
    if issue is None:
        assert require_direct(plan, pin) == reference(receipt)
    else:
        with pytest.raises(ValueError, match="eight frozen lights|must all come from"):
            require_direct(plan, pin)
