**A4は32視点の幾何QAに不合格でした。欠損は6/88点（上限4点）、プレー面の編集割合は89.66%です。** エプロンは95.14%、対応点の変位p95は0.070 pxでした。

A3で欠損した16点のうち11点が復帰し、1点が新たに欠損しました。A4の欠損6点すべてで影境界が白線を横切り、暗側81画素はすべてv2の実在側に分類されました。 [計測記録](https://github.com/Motoki0705/tennis-lab/blob/07b64af405b3a95278bbcccd96744495c110822d/knowledge/runs/run-court-weather-sun-gsir/floor-filtered-qa-evidence.json) · [16点の比較図](https://github.com/Motoki0705/tennis-lab/blob/07b64af405b3a95278bbcccd96744495c110822d/knowledge/runs/run-court-weather-sun-gsir/figures/a3-a4-missing-stripes-publication.png)

S1累計のGPUキュー占有は2.255時間です。本番1,024枚は定義のみで、投入は0件です。実測からの参考外挿は0.20〜0.75 GPU時間です。

CPUテスト16件が合格し、READMEと図を `07b64af405b3a95278bbcccd96744495c110822d` にコミットしました。pre-push規約テストの成功後にpushし、既存PRを更新します。 [PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T023402Z_cf1fb9e17e43_i2710-gsir-floor-filtered-qa-prepush"]}}