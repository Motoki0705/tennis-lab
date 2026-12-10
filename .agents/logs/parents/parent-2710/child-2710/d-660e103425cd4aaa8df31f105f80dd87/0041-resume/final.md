**A2は32視点の共通幾何QAで不合格でした。** 投影床面の編集割合はA2が31.48%、A1が24.29%でした。輝度比のp5 / p50 / p95はA2が `0.306 / 0.923 / 1.828`、A1が `0.238 / 0.588 / 1.482` でした。

A2は88交点中27点が欠損し、上限4点を超えました。対応した61点の変位p95は0.401 pxでした。欠損の内訳は白線の相関不足22点、2線の移動推定の不一致4点、探索範囲外1点です。256枚ずつ4件の生成定義は準備済みで、合格receiptがない状態で生成を拒むことを確認しました。GPUキューへの生成投入は0件です。 [視点別の比較と実行証拠](https://github.com/Motoki0705/tennis-lab/blob/5b48a61351ad18a81197180237c039e1df57429f/knowledge/runs/run-court-weather-sun-gsir/README.md)

追加のGPUキュー占有は120.57秒、S1累計は2.203時間です。結果をHEAD `5b48a61351ad18a81197180237c039e1df57429f` に記録し、CPUテスト27件とknowledge検証が通過しました。保存規約に合わせ、過去の拡大図2点は同一内容の固定コミットへの参照に切り替えました。規約テストの結果を受領後、[draft PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193) を更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T005716Z_be5df5d9f993_i2710-gsir-floor-irradiance-prepush"]}}