**B00のgeometryは30,000更新を完了しました。直射v2は8条件すべて不合格です。** 偽の遮蔽は床ROIの95.38〜97.65%で、許容値は5%でした。内訳は床近傍が12.49〜26.38%、それより上に中心を持つ成分が70.11〜83.77%です。支柱影を判定する4条件では左右ともプロファイル全域が遮られました。人物の残像に対応する成分は未特定です。[8条件の結果と遮蔽内訳](https://github.com/Motoki0705/tennis-lab/blob/763e88aae74b25e2c4c0b34e7b012f14481c10f7/knowledge/runs/run-court-weather-sun-r3dg/README.md#direct-sun-v2-result)

最終geometryは513,473 Gaussianで、64方向bakeと各段のSHA-256を照合済みです。今回のローカルGPU占有は0.5469時間、S2累計は0.8190時間、観測ピークは4.83 GiBでした。A100材質学習、32視点QA、1,024枚生成は保留です。残りの材質とキャッシュ再利用時の描画はローカル換算で4.33〜4.92 GPU時間の参考値です。[段階別の実測と成果物](https://github.com/Motoki0705/tennis-lab/blob/763e88aae74b25e2c4c0b34e7b012f14481c10f7/knowledge/runs/run-court-weather-sun-r3dg/production-v2-evidence.json)

`codex/parent-2710-issue-2710-r3dg` のHEAD `763e88aae74b25e2c4c0b34e7b012f14481c10f7` をpushしました。CPUテスト15件（追加1件）、規約テスト113件、CI、Knowledge libraryが成功しました。ラベル付けワークフローは起動失敗でした。[draft PR #3231](https://github.com/Motoki0705/tennis-lab/pull/3231)

親には、現条件のS2を未成立として扱うか、同じcheckpointで累積遮蔽の追加調査を許可するかの判断をお願いします。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}