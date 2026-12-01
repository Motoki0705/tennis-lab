# Meiji 4-camera Co-DETR and DINOv3 detector comparison

[#2702](https://github.com/Motoki0705/tennis-lab/issues/2702) extends the [Meiji player model comparison](../run-meiji-player-model-comparison/README.md) with two Co-DINO weights and the DINOv3 detection head. It uses the [6,844-image SMPL-derived reference](../run-meiji-multiview-player-evaluation/README.md) and the [96-image timing bundle](../run-person-model-speed-baseline/README.md).

## Co-DINO

[Release sources, inference contract, smoke results, and reproduction commands](CODINO.md)

## DINOv3

公式設定の ViT-7B/16 は RTX 5060 Ti の VRAM 容量を超えるため未計測。別機材での実行は人間の判断待ち。 [公式資産、VRAM見積もり、再現手順](DINOV3.md)
