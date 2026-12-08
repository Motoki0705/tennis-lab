**A4は改定後の直射条件を満たし、32視点QAの照度計算を登録しました。幾何QAの合否、欠損数、プレー面の編集割合は未確定です。**

A4で新たに実在側となった延べ875床点は、すべてv2で偽側でした。実在側から明側へ移った605床点は、遮蔽源の絞り込み後に直射可視率が0.5以上になりました。8条件すべてで偽側0%、支柱影は4条件すべて合格です。 [計測記録](https://github.com/Motoki0705/tennis-lab/blob/7154421b590a5bffa325d2a37870d01eaca4c042/knowledge/runs/run-court-weather-sun-gsir/floor-filtered-direct-evidence.json)

実行HEADは `7154421b590a5bffa325d2a37870d01eaca4c042`。関連CPUテスト16件が6.00秒で合格しました。1,024枚分の生成定義は既存の割当と照合済みで、投入は0件です。照度計算の結果を受けて採点と作図を行い、既存のPRを更新します。 [PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203562472195882126_2026-12-05T02-25-27-804117873Z_1076072_i2710-gsir-floor-filtered-qa-32.job"]}}