# Meiji 4-camera detector comparison and temporal diagnostics

The comparison uses 6,844 images from six Meiji clips and 26,276 eligible player boxes. The published comparison supplies the original latency, memory, conversion and parity results. Both Co-DINO TRT16 plans built at 4 GiB, failed the four-image PT16 parity check, and completed the full-cohort diagnostic measurements. DINOv3 7B PT16 and TRT16 are recorded as missing for local VRAM capacity under option B, the 2026-12-02 human decision. [Existing table](../run-meiji-player-model-comparison/conditions.csv) · [Co-DINO PT16 evidence](stage1-evidence.json) · [4 GiB plans and parity evidence](trt-4gib-qualification-evidence.json) · [DINOv3 decision and capacity evidence](DINOV3.md)

## Accuracy and latency

The first recall column uses each adapter's saved score policy. DINO uses a 0.30 floor and RF-DETR-L uses 0.25. The remaining rows use their official postprocessing. The common cutoff is inclusive at 0.50. Both timing percentiles use image batch 1, with 30 warm-ups and 300 repeated measurements over the ordered 96-image input. The full table includes conversion, parity and missing-data status. [All conditions](comparison/conditions.csv)

| Condition | Recall@0.50 / 0.75 (%) | Small Recall@0.50 (%) | At score ≥0.50, Recall@0.50 / 0.75 (%) | Stage wall P50 / P95 (ms/image) | NVML peak delta (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| DINO Swin-L PT16 | 96.69 / 46.99 | 95.17 | 95.62 / 46.62 | 165.69 / 170.71 | 2,406 |
| RF-DETR-L PT16 | 96.82 / 42.03 | 95.29 | 95.94 / 41.83 | 39.77 / 48.48 | 368 |
| ECDet-L O365 PT16 | 98.19 / 44.88 | 97.38 | 95.79 / 39.50 | 52.91 / 63.14 | 324 |
| ECDet-X O365 PT16 | 97.97 / 46.62 | 97.06 | 96.04 / 40.02 | 50.75 / 55.68 | 432 |
| RT-DETRv4-L PT16 | 98.12 / 45.57 | 97.31 | 95.31 / 39.05 | 53.67 / 60.03 | 338 |
| Co-DINO Swin-L PT16 | 99.04 / 49.00 | 98.78 | 97.51 / 47.80 | 618.92 / 653.38 | 4,670 |
| Co-DINO Swin-L TRT16, diagnostic | 99.07 / 48.77 | 98.85 | 97.47 / 47.52 | 910.62 / 993.84 | 3,270 |
| Co-DINO ViT-L PT16 | 99.14 / 49.93 | 98.96 | 97.71 / 48.72 | 1,200.13 / 1,254.66 | 10,288 |
| Co-DINO ViT-L TRT16, diagnostic | 99.17 / 49.68 | 98.99 | 97.74 / 48.42 | 1,013.35 / 1,120.41 | 3,510 |

![Detection recall vs synchronized stage wall P50 at both IoU thresholds](comparison/pareto-detection.png)

Both Co-DINO PT16 weights extend the high-recall end at IoU 0.50 and 0.75. Swin-L takes 11.70× the stage wall P50 of ECDet-L O365. ViT-L gains another 0.11 and 0.92 percentage points over Swin-L on the saved score policies, with 1.94× the P50. The frontier requires matched accuracy and timing, and passing shared parity for every TRT16 point. The open triangles show the two Co-DINO TRT16 diagnostic measurements that failed parity and sit outside the frontier. RF-DETR-L TRT16 also has historical measurements and shared parity failure at IoU P05 0.9620. Its measured row remains in the table. [Figure and frontier membership](comparison/comparison-evidence.json) · [Published RF-DETR parity evidence](../run-meiji-player-model-comparison/README.md#accuracy-and-speed-comparison)

Swin-L TRT16 stage wall P50 was 47.1% higher than PT16. Its model GPU P50 also rose from 553.18 to 804.49 ms/image. ViT-L TRT16 reduced stage wall P50 by 15.6%, with model GPU P50 falling from 1,134.40 to 922.45 ms/image. Both builds used 4 GiB of tactic workspace and each fused the graph into a single Myelin node. The build logs and end-to-end timing leave the contribution of individual operations unmeasured. [Build logs](trt-4gib-qualification-evidence.json) · [Timing receipts](comparison/trt16-full-cohort-evidence.json)

On all person rows, Swin-L and ViT-L TRT16 matched PT16 with IoU P05 of 0.77117 and 0.70471. At score ≥0.50 the missing and extra fractions fell from 9.33–10.25% to 0.07–0.20%, with score differences within the shared limit. IoU P05 still failed at 0.94160 and 0.94665 against the 0.98 threshold. Both models also lost 0.28–0.30 percentage points in common-score Recall@0.75. The substantial reduction in unmatched rows shows a score-dependent contribution. The remaining high-score localization discrepancy establishes a conversion parity failure for these plans. Its precise operator is unidentified. [Pair counts and thresholds](comparison/trt16-full-cohort-evidence.json) · [Parity interpretation](CODINO.md#full-cohort-measurement-after-failed-parity)

## Scene and temporal diagnostics

The diagnostics reuse the pinned #2707 evaluator, the common whole-image assignment and the same score policies. “Small” is a reference height below 80 pixels. The overlap stratum requires eligible pseudo boxes with pairwise IoU >0.10. Image edge is within 10 pixels of an image border. Likely occlusion counts eligible boxes with the bundle's inter-player occlusion flag on at least one joint. Reference exclusions remain outside the recall denominator. [Fixed reference and quality masks](../run-meiji-multiview-player-evaluation/README.md) · [Pinned evaluator](https://github.com/Motoki0705/tennis-lab/blob/e32943fe9033e9a4b11445e5dc8c4374fa0f9f73/src/tennis_scene/evaluation/player_pose/temporal_detection.py)

At score ≥0.50, ECDet-L and the two Co-DINO weights reached 1,573, 1,749 and 1,788 of 2,138 overlapping references at IoU 0.50. Likely occlusion counts were 44, 95 and 120 of 370. All three reached 275/275 at IoU 0.50 near the image edge. At IoU 0.75 the corresponding edge counts were 193, 199 and 198, compared with 208 for DINO and 215 for RF-DETR-L PT16. Co-DINO's largest overall recall gain over ECDet-L appeared on clip_013, where recall was 88.44%, 94.00% and 94.85%. Swin-L lost 0.32 percentage points on clip_057 at IoU 0.50 while improving Recall@0.75. Across cameras, Swin-L and ViT-L improved on ECDet-L, with cam3 lowest for all three at 94.73%, 96.03% and 96.20%. Clip and camera counts, matched IoU summaries and miss rates for both score policies are retained with the overall IoU histograms. [Diagnostic table](comparison/diagnostics.csv) · [Exact metrics](comparison/comparison-evidence.json)

A miss run follows the same eligible player, clip and camera across adjacent listed evaluation frames at most two source frames apart. Missing eligibility breaks the run and censors the duration. P95 and maximum below count observed evaluation samples, including censored runs. The source is nominally 59.94 fps and most scoring intervals span two source frames. The report retains completed runs and recovery duration separately.

| Condition at score ≥0.50 | Miss runs | Observed length P95 / max (scoring samples) | Distinct box matches on 1,069 overlapping pairs | Merged-box suspicions | Duplicate candidates |
| --- | ---: | ---: | ---: | ---: | ---: |
| DINO Swin-L PT16 | 241 | 20.0 / 66 | 494 | 457 | 4 |
| RF-DETR-L PT16 | 216 | 15.5 / 85 | 503 | 403 | 1 |
| ECDet-L O365 PT16 | 200 | 17.15 / 93 | 523 | 399 | 12 |
| ECDet-X O365 PT16 | 192 | 15.0 / 93 | 565 | 358 | 3 |
| RT-DETRv4-L PT16 | 243 | 17.8 / 55 | 517 | 412 | 13 |
| Co-DINO Swin-L PT16 | 152 | 14.45 / 49 | 688 | 266 | 0 |
| Co-DINO Swin-L TRT16, diagnostic | 158 | 14.15 / 50 | 689 | 264 | 0 |
| Co-DINO ViT-L PT16 | 146 | 12.5 / 45 | 726 | 232 | 0 |
| Co-DINO ViT-L TRT16, diagnostic | 149 | 12.2 / 45 | 735 | 227 | 0 |

Merged-box suspicions are overlapping pairs without distinct assignments where one candidate covers at least 70% of each reference and has IoU ≥0.50 with their enclosing box. Distinct matches on the 521 crossing-pair observations were 215 for ECDet-L, 312 for Swin-L and 333 for ViT-L with PT16. The shared duplicate rule counts additional unassigned boxes with IoU ≥0.50 to exactly one matched player. A separate split probe flags a missed reference when two disjoint candidates each lie at least 80% within it, each covers 15% to below 50% of it, their summed coverage is at least 50%, and neither candidate has IoU ≥0.50 to any eligible reference. That split rule yielded zero flags across the twelve conditions at the common score. All counts use only the available reference and thresholds. [Per-condition temporal and geometry evidence](comparison/comparison-evidence.json)

## Paired overlays

The four overlays show the same crop across models. Magenta is the targeted pseudo box, yellow is a detection at score ≥0.50, and green is the box assigned to that target. Examples were selected by discordance with ECDet-L O365 PT16. Agreement of both Co-DINO weights on the same direction ranked first, followed by overlap, occlusion or image edge and then the fixed frame order. Two distinct views are shown for each direction.

| Direction | Clip / camera / source frame | Pseudo player | ECDet-L / Swin-L / ViT-L matched IoU |
| --- | --- | ---: | --- |
| [Gain 1](comparison/overlay-gain-1.png) | 003 / cam0 / 194 | 2 | missing / 0.579 / 0.604 |
| [Gain 2](comparison/overlay-gain-2.png) | 003 / cam3 / 292 | 1 | missing / 0.583 / 0.555 |
| [Loss 1](comparison/overlay-loss-1.png) | 004 / cam0 / 464 | 22 | 0.862 / missing / missing |
| [Loss 2](comparison/overlay-loss-2.png) | 004 / cam1 / 204 | 1 | 0.603 / missing / missing |

These examples illustrate opposing outcomes selected from the same cohort. The reference is derived from GVHMR placements and COCO17 reprojections, and inclusion uses observed joints and view support from the existing pipeline. The clip selection emphasizes overlap, motion and reconstruction availability. This dependence and clip selection limit generalization, especially for severely occluded players excluded by the mask. Other people are unannotated, so precision and AP are unavailable. [Reference construction](../run-meiji-multiview-player-evaluation/README.md)

## Relation to stopped clips and downstream selection

In #2636, cam3 of clip_004 at source frame 282 had a shared DINO box during a nearby ID switch. On the fixed comparison and at score ≥0.50, the two Co-DINO models each match all four eligible pseudo players on that frame. The saved DINO PT16 and ECDet-L PT16 each match two. At clip_028 cam3 frame 641, the same four conditions match three of four, with the same missing pseudo player. The archived stop audit used the original DINO TRT16 tracking input and manually reviewed identities. Its replay preserved the observed stop causes after individual detection corrections, and selection or cross-camera association governed other failures. [Anchor comparisons](comparison/comparison-evidence.json) · [Stopped clip audit and replay](../run-meiji-stopped-clip-observations/README.md)

Co-DINO Swin-L is the first offline high-recall candidate to test in the frozen downstream pipeline on the two stopped intervals and the loss examples. ViT-L gives a second comparison where a small recall gain warrants roughly twice the detector cost. ECDet-L/X are faster accuracy controls and RF-DETR-L PT16 is the latency control. A paired follow-up should hold the pose, appearance, tracking, selection, association and reconstruction recipe fixed, then compare independent tracks, identity switches, stop reasons, and 3D coverage and accuracy. A deployment choice requires those downstream results and the recorded checkpoint permissions. [Co-DINO asset permissions](CODINO.md#official-releases)

## CPU reproduction

Use the generator at `26ce556ada5a006bc868172f0e5609a1446298a3` to reproduce the published `conditions.csv` and `pareto-detection.png` from the fixed inputs. The script reads the exact #2707 evaluator from Git at commit `e32943fe9033e9a4b11445e5dc8c4374fa0f9f73` and verifies its SHA-256. The object is on the published #2707 branch. The script verifies the old table and evidence, raw prediction and score receipts, and the source media used in each overlay. Recomputed overall recalls match the archived receipts for both score policies on twelve conditions. Choose a fresh output directory for `OUT`.

```bash
run=knowledge/runs/run-meiji-codetr-dinov3-detection
generator=26ce556ada5a006bc868172f0e5609a1446298a3
main=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
media=data/tennis_multiview/processed/meiji_4cam/benchmarks
codino=outputs/tennis_scene/evaluate/co-detr-dinov3/full-v1
export PYTHONPATH=. CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 MPLBACKEND=Agg
git diff --exit-code "$generator" -- "$run/compare.py" "$run/comparison_overlays.py" &&
  .venv/bin/python -B "$run/compare.py" --cohort "$media/multiview-player-evaluation-v1" \
    --media "$media/multiview-v1" --baseline-artifacts "$main/.worktree-outputs" \
    --codino-artifacts "$codino" --queue-artifacts "$main/.training_queue" --output "$OUT" &&
  jq -r '.outputs[] | select(.path == "conditions.csv" or .path == "pareto-detection.png") | "\(.sha256)  \(.path)"' \
    "$run/comparison/comparison-evidence.json" | (cd "$OUT" && sha256sum -c -)
```

The original CPU aggregation job `20261202T044254Z_b8ecf3520f4b_codino-trt16-full-cohort-compare` ran at `b14791bb530ee8c7bb65f3cb89d82da8845f104c` and completed all twelve conditions with exit 0 in 93.394 seconds. The completion SHA-256 is `bc9df5699ce57b28597ab3c29776e2b174a6707d0fab64cb30c9f1ba8adcf23d`. The log SHA-256 is `9c748cf6dd6c97fe6951cfc732f3460143c646bd95621bdfd4ceb36c35519e01`.

The published table and plot use the generator at `26ce556ada5a006bc868172f0e5609a1446298a3`, which updates the chart annotations and table status labels. A CPU re-render from the saved aggregates reproduced both published SHA-256 values. The diagnostic CSV and TRT16 evidence JSON match the original CPU job output byte for byte. The comparison evidence pins the final generator files, outputs and overlays. The `gpu_execution_head` in the TRT16 evidence identifies the GPU job that produced the underlying measurements. [Comparison evidence](comparison/comparison-evidence.json) · [TRT16 measurement evidence](comparison/trt16-full-cohort-evidence.json)

The diff from the `main` merge base `4001a1ec8bf45e0c5a5e5d440931a64668f204ef` covers this run, its CPU tests and the knowledge node and summary. The comparison revalidated the original table and evidence SHA-256 values and used the existing evaluation and speed contracts. [Published source hashes](comparison/comparison-evidence.json)
