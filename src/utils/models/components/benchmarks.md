# Model component benchmark decisions

This document keeps benchmark decisions for shared model components that have
no package-specific record. The measurements were taken inside a multi-view
fixed-query model at `B=1,V=3,T=1024,Q=4,D=256` with 8 stages. That model, its
benchmark programs, their tests, raw JSON results and provenance snapshots were
removed; the tables below are the canonical repository record.

## mHC CUDA prototype

Environment: NVIDIA GeForce RTX 5060 Ti, Python 3.11.15, PyTorch 2.11.0+cu130,
CUDA 13.0. The float32 forward-backward case used the configured training lower
bound, 3 warmups, and 6 synchronized measured iterations.

| candidate | median / p95 (ms) | peak allocated / reserved (bytes) | parity max forward / backward |
|---|---:|---:|---:|
| eager PyTorch | 22.792 / 29.080 | 544,483,328 / 767,557,632 | 0 / 0 |
| compiled PyTorch | 7.223 / 7.472 | 63,086,592 / 673,185,792 | 0 / 1.5259e-5 |
| CUDA prototype | 22.769 / 29.262 | 544,483,328 / 742,391,808 | 0 / 7.6294e-6 |

Parity passed, but the CUDA prototype was only 0.317x as fast as the compiled
reference and increased peak allocation. The decision was **NO-GO**; mHC
remains PyTorch.

## FFN decisions

Bfloat16 forward-backward, dropout 0, eval mode.

| experiment | result | decision |
|---|---|---|
| FFN recomputation | Reduced allocation but did not provide a stable latency benefit for the target path | removed |
| SwiGLU W1/W3 packing | Forward-backward medians: separate 272.302 ms, runtime concatenation 269.262 ms (1.011x), persistent gate-up 274.091 ms (0.993x) | reverted; improvement was not material |

## Limitations

- Results are device-, software-, and shape-specific.
