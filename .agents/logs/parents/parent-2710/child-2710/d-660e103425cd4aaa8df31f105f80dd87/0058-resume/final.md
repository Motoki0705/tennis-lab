**A4は32視点の幾何QAに不合格でした。欠損は6/88点（上限4点）、プレー面の編集割合は89.66%です。** エプロンは95.14%、対応点の変位p95は0.070 pxでした。 [採点記録](https://github.com/Motoki0705/tennis-lab/blob/07b64af405b3a95278bbcccd96744495c110822d/knowledge/runs/run-court-weather-sun-gsir/floor-filtered-qa-evidence.json)

A3で欠損した16点のうち11点が復帰し、1点が新たに欠損しました。A4の欠損6点すべてで影境界が白線を横切り、暗側81画素はすべてv2の実在側に分類されました。 [16点の比較図](https://github.com/Motoki0705/tennis-lab/blob/07b64af405b3a95278bbcccd96744495c110822d/knowledge/runs/run-court-weather-sun-gsir/figures/a3-a4-missing-stripes-publication.png)

S1累計のGPUキュー占有は2.255時間です。1,024枚の生成定義は照合済みで、投入は0件です。A4の本番費用の参考外挿は0.20〜0.75 GPU時間です。S1の採用構成は親判断です。 [GS-IR fork `027a0cf698b391924c4d8ade59d5c4647db1c941`](https://github.com/Motoki0705/GS-IR/commit/027a0cf698b391924c4d8ade59d5c4647db1c941)

HEAD `07b64af405b3a95278bbcccd96744495c110822d` をpushし、ドラフトPRの実行証拠を更新しました。関連CPUテスト16件とpre-push規約テスト113件は合格、Knowledge libraryは成功、CIは実行中です。 [PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}