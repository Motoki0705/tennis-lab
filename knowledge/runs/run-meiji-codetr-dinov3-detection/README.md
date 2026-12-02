# Meiji 4-camera Co-DETR and DINOv3 detector comparison

[#2702](https://github.com/Motoki0705/tennis-lab/issues/2702) extends the [Meiji player model comparison](../run-meiji-player-model-comparison/README.md) with two Co-DINO weights and the DINOv3 detection head. It uses the [6,844-image SMPL-derived reference](../run-meiji-multiview-player-evaluation/README.md) and the [96-image timing bundle](../run-person-model-speed-baseline/README.md).

[Accuracy, latency, Pareto frontier and temporal diagnostics](COMPARISON.md) includes the extended comparison, raw prediction hashes and paired overlays.

## Co-DINO

Swin-L and ViT-L PT16 scored 99.04% / 49.00% and 99.14% / 49.93% Recall@0.50 / @0.75 on the full cohort. B=1 stage wall P50 was 618.92 and 1,200.13 ms/image. The TRT16 builds passed at 4 GiB of workspace, after Myelin planner budget failures at 1 and 2 GiB. Both plans failed four-image PT16 parity and passed the reverse-order TRT16 check. Full-cohort TRT16 accuracy and timing are diagnostic measurements pending execution. [Results and reproduction commands](CODINO.md) · [PT16 evidence](stage1-evidence.json) · [4 GiB builds and parity evidence](trt-4gib-qualification-evidence.json)

## DINOv3

公式設定の ViT-7B/16 は RTX 5060 Ti の VRAM 容量を超えるため未計測。別機材での実行は人間の判断待ち。 [公式資産、VRAM見積もり、再現手順](DINOV3.md)
