Co-DINO第1段の10ジョブを照合しました。PT16は両モデルとも6,844画像・26,276疑似BBoxで、予測SHA-256とCPU再採点の全指標がreceiptに一致しました。速度も固定96画像の順序と300反復を確認しました。 [PR #3197](https://github.com/Motoki0705/tennis-lab/pull/3197)

| PT16、B=1 | Recall@0.50 / 0.75 | 小人物Recall@0.50 | score ≥0.50 Recall@0.50 | Stage wall P50 / P95 | NVMLピーク増分 |
|---|---:|---:|---:|---:|---:|
| Swin-L | 99.04% / 49.00% | 98.78% | 97.51% | 618.92 / 653.38 ms | 4.561 GiB |
| ViT-L | 99.14% / 49.93% | 98.96% | 97.71% | 1,200.13 / 1,254.66 ms | 10.047 GiB |

TRT16は1 GiB設定で両buildがtactic選択に失敗し、parityと全件計測は欠測です。ログ上のtactic要求は1.43 / 1.65 GiBでした。同一ONNXの複製を照合し、既存の資源ガード付きでworkspace 2 GiBの再試行を各1回準備しました。 [TensorRTのworkspace仕様](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/python-api-docs.html)

CUDA FP32対照では、Swin-Lはscore ≥0.50の612行すべてが対応し、IoU P05は0.97114で共通基準0.98を下回りました。ViT-Lは最初の画像でOOMでした。

実測・全job ID・receiptハッシュを `7f9ad8c30cc8740a8a1e90cfe79631ccede7a467` に記録しました。knowledge検査はPRの分岐点を基準に成功しました。push前の規約テストを実行中です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T225409Z_698f254adf5e_codino-stage1-results-prepush"]}}