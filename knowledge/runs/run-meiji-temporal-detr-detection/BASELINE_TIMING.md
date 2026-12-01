# Timing investigation for the single-frame controls

The continuous-input receipt and the prior fixed-96-image receipt each have 300 steady samples per condition. The two runs use different input schedules and process conditions. Use the prior receipt to locate the timing changes. The paired continuous-input run defines the speed comparison with temporal detectors. The checkpoint and engine SHA-256 values, GPU UUID, reported Torch and CUDA versions, driver and configured thread counts agree for the matched receipts. [Saved reports and SHA-256 values](baseline-speed-results.json)

For each sample, subtract the sum of recorded CUDA event intervals and the preprocessing wall time from the synchronized total wall time. The remainder includes postprocessing, transfers, dispatch and synchronization overhead. The mean component differences below add to the mean wall difference up to rounding. Event intervals measure time on the execution stream and can include idle gaps while the host submits work.

| Condition | Mean wall change (ms) | CUDA event change (ms) | Preprocessing wall change (ms) | Remaining wall change (ms) |
| --- | ---: | ---: | ---: | ---: |
| DINO Swin-L PT16 | +27.39 | +19.48 | +7.25 | +0.66 |
| DINO Swin-L TRT16 | +22.32 | +0.38 | +16.55 | +5.39 |
| RF-DETR-L PT16 | +99.07 | +19.39 | +76.11 | +3.56 |
| RF-DETR-L TRT16 | +42.13 | +3.24 | +35.81 | +3.09 |
| ECDet-L O365 PT16 | +59.13 | +16.32 | +41.88 | +0.93 |
| ECDet-X O365 PT16 | +23.96 | +12.83 | +10.14 | +0.99 |
| RT-DETRv4-L PT16 | +50.67 | +18.74 | +31.27 | +0.67 |
| RT-DETRv4-X PT16 | +92.02 | +30.77 | +60.43 | +0.82 |

- RF-DETR-L TRT16 preprocessing P50/P95 went from 12.12/15.39 to 37.03/132.72 ms. The forward event P50 went from 4.36 to 6.88 ms. The 15 largest wall samples of the continuous run average 192.03 ms, including 155.35 ms of preprocessing and 14.17 ms between the forward events. The continuous run's total P95 was 167.75 ms.
- DINO TRT16 preprocessing P50/P95 went from 16.60/19.93 to 30.81/59.76 ms. Forward events were 75.12/75.59 and 75.50/76.22 ms. The total P95 went from 101.53 to 143.50 ms. DINO PT16 also showed a larger event interval. Its mean change of 19.48 ms between the forward events accounts for roughly 71% of the 27.39 ms wall increase.
- RF-DETR-L TRT16 postprocessing, H2D, D2H and forward wall beyond the event interval added about 2.0 ms in total to the mean. Both TRT16 frame paths show a larger host-side preprocessing increase than GPU event increase. The PT16 event changes show that the GPU-side interval also matters for some conditions.

The continuous queue job ran from 03:06:35 to 03:39:54 JST on Dec 2. Local service acquisition and completion records show overlapping work, including pytest and ONNX export.

| Local job | Acquired to finished (JST) | Recorded overlap |
| --- | --- | --- |
| #3136 pre-push | 03:05:32–03:09:46 | Its 248.50 s pytest run overlapped the DINO PT16 short run, whose receipt was written at 03:08:50. |
| MeMOTR ONNX shape probe | 03:13:49–03:14:27 | Within the DINO TRT16 interval bounded by the preceding long receipt and the 03:14:56 short receipt. |
| Co-DINO pre-push | 03:15:54–03:17:31 | Its 93.55 s pytest run overlapped DINO TRT16's long phase. |
| #3136 pilot recovery | 02:46:59–03:43:53 | Its reservation overlapped the entire queue job, including RF-DETR-L TRT16, whose short receipt was written at 03:22:15. The records show activity but do not quantify its CPU usage. |

The archived sample rows have step durations and order. Absolute timing is limited to queue capture/completion and file write times. There are no per-frame timestamps, interval CPU counters, or time-varying clocks and power samples in these receipts. The overlapping local jobs make CPU competition plausible. The input schedule, host state and device clock behavior remain possible contributors. The receipts cannot attribute individual tail samples to specific processes.

## Paired measurement proposal

Use one exclusive GPU queue job for freshly measured controls and temporal conditions in the same time window. Run paired conditions consecutively, and reverse their order in a repeat if a repeat is needed. Use the fixed stride-1 manifest, batch one, PyTorch four threads and OpenCV one thread. Match predecoding and the warm-up convention for steady timing. Record model load, first output and long streaming decode as distinct measurements.

Before and after every condition record UTC, load averages, available CPUs and top processes. Keep per-window UTC starts and sample offsets. Collect interval process CPU deltas and GPU clock/power at low frequency outside the timed step. Agree before running that overlap with another recorded pytest, export or CPU batch job invalidates the paired speed group. Rerun that group after the workload ends. Attach a load annotation for ordinary background activity. If activity is unobservable, mark the group provisional and leave it out of speed rankings. [Stateful timing fields](temporal_speed.py)

## Reproducing the timing decomposition

Run from the worktree root with `ARTIFACTS` set to the absolute shared `.worktree-outputs` path. The checked manifest defines which rows to drop for state warm-up.

```bash
ARTIFACTS="$artifacts" .venv/bin/python -B - <<'PY'
import json
import os
from pathlib import Path
from statistics import mean

from src.utils.checksum import dual_sha256

run = Path("knowledge/runs/run-meiji-temporal-detr-detection")
report = json.loads((run / "baseline-speed-results.json").read_bytes())
artifacts = Path(os.environ["ARTIFACTS"])


def read(pin):
    path = artifacts / pin["path"]
    if dual_sha256(path) != pin["sha256"]:
        raise ValueError(f"Receipt SHA-256 mismatch for {path}")
    return json.loads(path.read_bytes())


def split(row):
    wall = row["wall_ms"]
    event = sum(stage["gpu_ms"] or 0 for stage in row["stages"])
    pre = sum(s["wall_ms"] for s in row["stages"] if s["stage"] == "preprocess")
    return wall, event, pre, wall - event - pre


def means(rows):
    return [mean(column) for column in zip(*(split(row) for row in rows), strict=True)]


manifest = read(report["speed_manifest"])
for name, pins in report["conditions"].items():
    previous = read(pins["prior_speed"])["samples"]
    current = read(pins["short"])["samples"]
    steady = []
    offset = 0
    for block in manifest["blocks"]:
        count = block["stop_exclusive"] - block["start"]
        steady.extend(current[offset + block["warmup_frames"]:offset + count])
        offset += count
    assert offset == len(current) and len(previous) == len(steady) == 300
    changes = [new - old for new, old in zip(means(steady), means(previous), strict=True)]
    print(name, *(f"{value:+.2f}" for value in changes))
```
