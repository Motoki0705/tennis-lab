S2・S1・W2でseed PLYの217,407点、429枚の学習画像、カメラ姿勢が一致し、scene radiusの差は丸め誤差の範囲でした。1,500更新後はS2が2,607,482点、S1が202,283点でした。W2の増密化は2,100更新からです。設定と点数の推移をREADMEに記録しました。[比較表](https://github.com/Motoki0705/tennis-lab/blob/e8fc070d3d066cf41db53b083ceee853faada477/knowledge/runs/run-court-weather-sun-r3dg/README.md#why-b00-density-grew)

S2で抜けていた公式実写レシピの2項目を反映し、法線勾配しきい値を `2e-9` から `1e-8`、深度分散lossの重みを `0` から `0.02` に変更しました。修正版で0〜3,000更新を計測するジョブ1件を、14分・13 GiBの枠で登録しました。密度への影響と30,000更新までの適合性は計測待ちです。[公式実写レシピ](https://github.com/NJU-3DV/Relightable3DGaussian/blob/a102f14c7e34b7bd5e421990e6f1593d39ebab83/script/run_tnt.sh#L7-L16)

前回のCUDA fixtureは950受光点・569 casterで成功し、累計キュー占有は0.182 GPU時間です。修正版の本番費用は未確定です。CPUテストは追加1件を含む13件、push前の規約テストは113件が通過しました。新HEADのCIは成功、Knowledge libraryは実行中、labelerは起動失敗です。

`codex/parent-2710-issue-2710-r3dg` の完全HEADは `e8fc070d3d066cf41db53b083ceee853faada477`、forkの固定commitは `482692609ab88843c725cdf2f5465ae249884be7` です。[Draft PR #3231](https://github.com/Motoki0705/tennis-lab/pull/3231) · [固定fork](https://github.com/Motoki0705/Relightable3DGaussian/commit/482692609ab88843c725cdf2f5465ae249884be7)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203607467627788349_2026-12-04T13-55-32-372211650Z_3246003_i2710-r3dg-b00-tnt-geometry-3000-v1.job"]}}