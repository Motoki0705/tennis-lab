MeMOTR TRT16の全件採点を再現し、予測・track・receipt・sidecarのSHA-256を照合しました。6,844画像・26,276参照で、公式・共通閾値とも、decoderとnative trackのRecall@0.50／0.75は **21.11%[local path] でした。PT16比ではR50が **+0.027 ppで同等**、R75が **−0.053 ppで劣後**です。最良の単フレーム対照には、全体・難例の全11層で劣後しました。 [全件結果とbootstrapの95%区間](https://github.com/Motoki0705/tennis-lab/blob/7620db7dc99cdadfe03d2a0e1bd8029d1dd400d9/knowledge/runs/run-meiji-temporal-detr-detection/RESULTS.md)

速度は13条件・26試行を完走しました。新基準では **21試行・12条件が適格**。旧基準では適格0試行、外部負荷あり24試行、判定不能2試行でした。正順から逆順へのP50変化が最大だったのはECDet-X O365 PT16で、wallが+14.47%、CUDA eventが+21.28%でした。 [全条件の負荷・新旧判定・P50/P95・VRAM](https://github.com/Motoki0705/tennis-lab/blob/7620db7dc99cdadfe03d2a0e1bd8029d1dd400d9/knowledge/runs/run-meiji-temporal-detr-detection/followup/timing-passes.csv)

| 条件 | Stage wall P50 / P95（ms/frame） | CUDA event P50 / P95（ms/frame） | NVML増分（GiB） |
| --- | ---: | ---: | ---: |
| TAQ-MOTR Mix PT16 | 87.38 / 114.86 | 60.95 / 82.17 | 0.783 |
| MeMOTR PT16 | 95.09 / 112.74 | 82.87 / 100.25 | 0.873 |
| MeMOTR TRT16 | 68.69 / 75.51 | 48.10 / 50.25 | 0.535 |
| Co-DINO Swin-L PT16 | 621.46 / 694.63 | 553.57 / 565.90 | 4.561 |
| Co-DINO ViT-L PT16 | 1,217.96 / 1,314.69（共有負荷下の参考値） | 1,152.68 / 1,230.51 | 10.047 |

**主のPareto**はRF-DETR-L PT16・TRT16、ECDet-X O365 PT16、DINO Swin-L PT16・TRT16、Co-DINO Swin-L PT16の6条件です。**CUDA eventの補助Pareto**にはCo-DINO ViT-L PT16が加わります。時系列の標準設定はいずれのfrontierにも入りませんでした。全測定条件のlookaheadは0です。 [Paretoの全軸と図](https://github.com/Motoki0705/tennis-lab/blob/7620db7dc99cdadfe03d2a0e1bd8029d1dd400d9/knowledge/runs/run-meiji-temporal-detr-detection/followup/paired-repeat-frontiers.png)

#2636の2区間はMeMOTR TRT16を含む8面に更新し、各25フレームと中心フレームを確認しました。既存比較と既定recipeに差分はありません。PR前の残る判断は、TAQ TRT16のparity不合格（IoU P05 0.975）、Co-DINO ViT-Lの適格wall未取得、下流3D置換の未実施を明記した上で、この比較を受け入れるかです。 [実行証拠・動画のSHA-256](https://github.com/Motoki0705/tennis-lab/blob/7620db7dc99cdadfe03d2a0e1bd8029d1dd400d9/knowledge/runs/run-meiji-temporal-detr-detection/followup/evidence.json) · [Tennis Sceneへの接続判断](https://github.com/Motoki0705/tennis-lab/blob/7620db7dc99cdadfe03d2a0e1bd8029d1dd400d9/knowledge/runs/run-meiji-temporal-detr-detection/TENNIS_SCENE.md)

HEADは `7620db7dc99cdadfe03d2a0e1bd8029d1dd400d9`。対象テストは51件通過・3件スキップ、pre-commitは通過しました。pushと同じHEADのCPU CI起動は、開始済みの規約検証の結果待ちです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T154748Z_420fbb8ffae4_temporal-trt16-final-prepush"]}}