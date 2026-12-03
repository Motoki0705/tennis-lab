4 GiB で Swin-L と ViT-L の plan を生成できました。4画像・全人物行の PT16 対 TRT16 parity は両方不合格で、IoU P05 はそれぞれ 0.77856、0.70909 でした。TRT16 の逆順チェックは両方通過しました。共有比較器の `PT32` 表記に対し、実際の参照が PT16 だったことも記録しました。 [ビルドと parity の証拠](https://github.com/Motoki0705/tennis-lab/blob/6dcc5406bbd611567545b7079d2951f98f3a938e/knowledge/runs/run-meiji-codetr-dinov3-detection/trt-4gib-qualification-evidence.json)

不合格 receipt の明示指定と plan の照合を必須とする診断経路を `6dcc5406bbd611567545b7079d2951f98f3a938e` にコミットしました。関連テスト131件と pre-commit が通過しました。 [PR #3197](https://github.com/Motoki0705/tennis-lab/pull/3197)

共有 queue が空であることを確認し、両モデルの6,844画像の精度と B=1 の速度を、計4つの独立プロセスで計測する排他ジョブを登録しました。結果は NVML ピークとともに記録し、全行と共通 score ≥0.50 の両方で PT16 と照合します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203828407297690898_2026-12-02T00-33-12-702309101Z_730933_i2702-codino-trt16-full-diagnostic-b1.job"]}}