B00の修正版R3DGは3,000更新を完了し、1,048,354 Gaussianに達しました。1,500更新時点の点数は旧設定から76.6%減りました。GPU総使用量の観測ピークは4.23 GiB、ホストRSSは2.56 GiB、今回のqueue占有は324.64秒、S2累計は0.2721 GPU時間です。6個のcheckpointをCPUで読み込み、形状・optimizer状態・カメラ順序を照合しました。[計測とSHA-256](https://github.com/Motoki0705/tennis-lab/blob/a02cc4c1637c834392a5dd8b44a7457ef1b5a839/knowledge/runs/run-court-weather-sun-r3dg/tnt-geometry-evidence.json)

**13 GiB以内での本番完走は未確認です。** 直近1,000更新の増加率を延長すると、geometryは8.88 GiB、64方向bakeは2.94 GiB、材質学習は14.99 GiB、キャッシュ再利用時の描画は12.40 GiBの試算です。これら4段の残りは条件付きで20.2〜43.5 GPU時間です。最初のopacity reset後の密度は未計測で、本番は3,000更新のcheckpointで保留しています。直射判定、32視点QA、1,024枚生成は未実施です。[試算の前提](https://github.com/Motoki0705/tennis-lab/blob/a02cc4c1637c834392a5dd8b44a7457ef1b5a839/knowledge/runs/run-court-weather-sun-r3dg/README.md#production-resource-projection)

`codex/parent-2710-issue-2710-r3dg` の HEAD `a02cc4c1637c834392a5dd8b44a7457ef1b5a839` をpushし、draft PR本文を更新しました。対象CPUテスト13件と規約テスト113件が成功し、knowledge検証はエラー・警告0件でした。新HEADのCIは成功し、確認時点でKnowledge libraryは実行中、ラベル付けワークフローは起動失敗でした。[PR #3231](https://github.com/Motoki0705/tennis-lab/pull/3231) · [固定fork `482692609ab88843c725cdf2f5465ae249884be7`](https://github.com/Motoki0705/Relightable3DGaussian/commit/482692609ab88843c725cdf2f5465ae249884be7)

親には、同じ設定で6,000更新までの短い追加計測を許可するか、大容量GPUの利用へ進むかの判断をお願いします。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}