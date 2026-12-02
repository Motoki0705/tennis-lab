# Meiji 4-camera Co-DETR and DINOv3 detector comparison

[#2702](https://github.com/Motoki0705/tennis-lab/issues/2702) extends the [Meiji player model comparison](../run-meiji-player-model-comparison/README.md) with two Co-DINO weights and the DINOv3 detection head. It uses the [6,844-image SMPL-derived reference](../run-meiji-multiview-player-evaluation/README.md) and the [96-image timing bundle](../run-person-model-speed-baseline/README.md).

[Accuracy, latency, Pareto frontier and temporal diagnostics](COMPARISON.md) includes the extended comparison, raw prediction hashes and paired overlays.

## Co-DINO

Swin-L and ViT-L PT16 scored 99.04% / 49.00% and 99.14% / 49.93% Recall@0.50 / @0.75 on the full cohort. B=1 stage wall P50 was 618.92 and 1,200.13 ms/image. Their TRT16 plans built at 4 GiB and measured 910.62 and 1,013.35 ms/image. Full-cohort parity still failed at score ≥0.50, with IoU P05 of 0.94160 and 0.94665 against the 0.98 threshold. The two TRT16 points are recorded as diagnostics outside the frontier. [Results and reproduction commands](CODINO.md) · [PT16 evidence](stage1-evidence.json) · [4 GiB builds](trt-4gib-qualification-evidence.json) · [Full-cohort TRT16 evidence](comparison/trt16-full-cohort-evidence.json)

## DINOv3

公式設定の ViT-7B/16 は PT16・TRT16 とも欠測（RTX 5060 Ti の VRAM 容量超過。人間の判断 2026-12-02、選択肢 B）。PT16 B=1 のテンソル下限は17.30 GiB。公式重みは未取得で、別機材による結果もない。 [公式資産、VRAM 見積もり、判定根拠](DINOV3.md)
