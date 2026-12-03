PT16 は両モデルとも完了し、`003/cam0` の全369フレームから保存した185画像を CPU で再採点して、元の結果と一致しました。非有限出力はありませんでした。

| モデル | PT16 P50 / P95 | ピーク VRAM 増分 | GPU FP32 比較の IoU P05（raw / track） | TRT16 |
| --- | ---: | ---: | ---: | --- |
| TAQ-MOTR Mix | 109.67 / 155.99 ms | 810.64 MiB | 0.998857 / 0.998959 | 654.72秒で構築。非有限 logit で停止 |
| MeMOTR | 112.04 / 143.27 ms | 904.64 MiB | 0.994368 / 0.994368 | 357.05秒で構築。BBox・score の一致基準に未達 |

GPU FP32 との12フレーム比較では、両モデルとも native ID が一致し、欠落・追加ボックスは0件でした。MeMOTR の TRT16 は61フレームで ID とリセット再現性が一致しましたが、IoU P05 は0.949135、score 絶対誤差 P95 は0.021995でした。TAQ の停止フレームと非有限値の種別は特定できませんでした。両 TRT16 ジョブは終了コード1で、全件計測のゲートが両方を拒否することも確認しました。比較候補からの除外は親判断です。

PT16 全7条件の精度計測は **約2.7–3.4時間、予測と sidecar は約2.87 GiB** と見積もりました。4件の receipt・ログ・エンジンの場所と SHA-256 を実行記録に保存しました。 [実行証拠](https://github.com/Motoki0705/tennis-lab/blob/b4948eb4af89c41141f5f4560078ecf555f656f1/knowledge/runs/run-meiji-temporal-detr-detection/gpu-qualification-results.json)

記録の HEAD は `b4948eb4af89c41141f5f4560078ecf555f656f1` です。push 前検証を起動しました。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T050534Z_0c6a6ac51c8e_temporal-gpu-qualification-prepush"]}}