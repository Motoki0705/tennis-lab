"""Check the frozen receiver order and the A4 direct-light prerequisite."""

from pathlib import Path

import numpy as np
import pytest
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
    "issue", [None, "incomplete", "false_shadow", "different_real_area", "post_failed"]
)
def test_a4_direct_check_uses_saved_counts_and_post_results(
    tmp_path: Path, issue: str | None
) -> None:
    pin = {"fork_commit": "a" * 40, "wheel_sha256": "b" * 64}
    lights: dict[str, dict] = {
        f"a{i}": {"a4_false": 0, "a4_real": 20 + i, "v2_real": 20 + i} for i in range(8)
    }
    for i in (2, 3, 6, 7):
        lights[f"a{i}"]["net_post"] = {"pass": not (issue == "post_failed" and i == 6)}
    if issue == "incomplete":
        del lights["a0"]
    if issue == "false_shadow":
        lights["a1"]["a4_false"] = 1
    if issue == "different_real_area":
        lights["a5"]["a4_real"] = 24
    result = tmp_path / "result.json"
    write_json(result, {"schema": RESULT, "passed": True, "lights": lights})
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text('{"status":"completed"}\n')
    receipt = tmp_path / "receipt.json"
    plan = {"direct_receipt": str(receipt), "gate_plan": {"sha256": "c" * 64}}
    write_json(
        receipt,
        {
            "schema": RECEIPT,
            "plan_sha256": plan["gate_plan"]["sha256"],
            "passed": True,
            "result": reference(result),
            "metrics": reference(metrics),
            **pin,
        },
    )
    if issue is None:
        assert require_direct(plan, pin) == reference(receipt)
    else:
        with pytest.raises(ValueError, match="zero false shadow, equal v2 real area"):
            require_direct(plan, pin)
