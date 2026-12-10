"""Pair line calls from the same independently integrated, noisy flight."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("baseline", type=Path)
p.add_argument("candidate", type=Path)
p.add_argument("output", type=Path)
args = p.parse_args()
keys = (
    "speed_mps", "incidence_deg", "fps", "frame_phase", "before", "after", "after_airborne",
    "rebound", "noise", "axis", "offset_m", "reference",
)
transition = Counter()
promoted = Counter()
errors = []
with (args.baseline/"synthetic-line-calls.csv").open() as f, (args.candidate/"synthetic-line-calls.csv").open() as g:
    for old, new in zip(csv.DictReader(f), csv.DictReader(g), strict=True):
        assert all(old[k] == new[k] for k in keys)
        transition[f"{old['outcome']} -> {new['outcome']}"] += 1
        if old["outcome"] == "held" and new["outcome"] != "held":
            promoted[new["outcome"]] += 1
        if new["outcome"] == "wrong":
            errors.append(new | {"baseline_call": old["call"], "baseline_outcome": old["outcome"]})
baseline = json.loads((args.baseline/"synthetic.json").read_text())
candidate = json.loads((args.candidate/"synthetic.json").read_text())
assert sum(transition.values()) == 116640
assert baseline["seed"] == candidate["seed"]
report = {
    "seed": baseline["seed"], "transitions": transition, "new_confirmations": promoted,
    "baseline": baseline["counts"]["all"], "candidate": candidate["counts"]["all"],
    "baseline_errors": baseline["wrong"], "candidate_errors": candidate["wrong"],
    "candidate_errors_paired": errors,
}
args.output.write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")
print(f"seed {report['seed']}: baseline {report['baseline']}, candidate {report['candidate']}, promoted {dict(promoted)}")
