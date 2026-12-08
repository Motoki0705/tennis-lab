**A4の32視点は照度計算まで完了しました。幾何QAの合否、欠損数、プレー面の編集割合はCPU採点待ちです。**

凍結した32視点の照度出力と受光点を確認しました。実行HEADは `7154421b590a5bffa325d2a37870d01eaca4c042`、GPU処理は終了値0でした。今回のGPUキュー占有は45.33秒、S1累計は2.255時間です。共通の `a0_court_stripes_v2` による採点と、A3の欠損16点の比較図作成を起動しました。

本番1,024枚は生成定義のみで、GPUキューへの投入は0件です。採点結果を受けてREADMEと既存PRを更新します。 [PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T022803Z_d22b455f5887_i2710-gsir-floor-filtered-score-32"]}}