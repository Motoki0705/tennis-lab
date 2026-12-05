"""Check the analytic fixtures and one fixed-data hold for the study."""

import argparse
from pathlib import Path

import numpy as np
from measure import AT_CONTACT, Signal, evaluate, json_file, outcome, signals_for, wrap


def check_geometry():
    # Straight left leg, right leg bent at 90 degrees, trunk tilted 45 degrees.
    joints = np.zeros((5, 17, 3))
    joints[:, [11, 12]] = ((-0.2, 0, 1.0), (0.2, 0, 1.0))
    joints[:, [13, 14]] = ((-0.2, 0, 0.6), (0.2, 0, 0.6))
    joints[:, [15, 16]] = ((-0.2, 0, 0.2), (0.2, 0.4, 0.6))
    joints[:, [5, 6]] = ((-0.2, 0.4, 1.4), (0.2, 0.4, 1.4))
    ball = np.tile([0.3, 0.4, 2.0], (5, 1))
    signals = signals_for(joints, ball)
    for name, value in {
        "knee_flexion_deg": 45,
        "trunk_lean_deg": 45,
        "shoulder_hip_twist_deg": 0,
        "ball_pelvis_xy_m": 0.5,
        "ball_above_pelvis_m": 1,
    }.items():
        np.testing.assert_allclose(signals[name].data, value, atol=1e-10)
    assert wrap(-179 - 179) == 2


def check_missing():
    signal = Signal(np.arange(5.0), (11, 12), AT_CONTACT, needs_ball=True)
    mask = np.array([True, True, True, False, True])
    result = evaluate(signal, 2, 60, mask, mask, 1)
    assert result["value"] == 2 and result["anchor_max_delta"] is None
    assert not result["all_anchors"]
    result = evaluate(signal, 3, 60, mask, mask, 1)
    assert result["value"] is None and result["hold"] == "contact_input_missing"


def check_outcomes():
    row = {
        "shot_type": "groundstroke_forehand",
        "eligibility_reason": None,
        "status": "certain",
        "immediate": "out_long",
        "routes": ["outcome_gt_terminal_cause"],
        "sources": ["human_reviewed"],
    }
    assert outcome(row) == ("miss", "out_long")
    assert outcome({**row, "status": "probable"})[0] == "unknown"
    assert (
        outcome({**row, "immediate": "legal", "routes": ["continued_play"]})[0]
        == "success"
    )
    assert (
        outcome(
            {
                **row,
                "shot_type": "serve_overhead",
                "immediate": "fault",
                "routes": ["point_rule_serve_outcome"],
                "sources": ["match_sequence"],
            }
        )[0]
        == "unknown"
    )


def check_release(output):
    summary = json_file(output / "summary.json")
    rows = json_file(output / "shots.json")["rows"]
    assert len({row["clip"] for row in rows}) == 69
    assert summary["all"]["outcomes"] == {"success": 170, "miss": 17, "unknown": 143}
    assert summary["all"]["features"]["trunk_lean_deg"]["v1_total"] == 300
    assert summary["all"]["features"]["knee_flexion_deg"]["v1_total"] == 265
    [missing] = [
        row
        for row in rows
        if row["clip"] == "video_000/clip_063" and row["source_event_id"] == "e003"
    ]
    assert missing["frame"] == 240 and missing["group"] == "miss"
    assert missing["features"]["knee_flexion_deg"]["value"] is None
    assert missing["features"]["trunk_lean_deg"]["value"] is not None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check_geometry()
    check_missing()
    check_outcomes()
    check_release(args.output)
    print(
        "4 checks passed: analytic geometry, missing data, outcome policy, fixed V6 release"
    )
