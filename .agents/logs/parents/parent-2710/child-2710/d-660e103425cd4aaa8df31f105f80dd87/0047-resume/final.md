A3の32視点分の照度計算が正常終了し、受光点と照度ファイルのハッシュを照合しました。A2から236万点を再利用し、522万点を追加計算しました。GPUキュー占有は67.75秒、GPU総使用のピークは2,061 MiBでした。

A3の合否、プレー面の編集割合、影境界と白線の交差を集計するCPUジョブを登録しました。A2では先行集計で、欠損27点中15点に編集マスク境界の交差がありました。本番1,024枚の生成は未投入です。 [下書きPR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T013413Z_9bbcdc4a6688_i2710-gsir-floor-apron-score-32"]}}