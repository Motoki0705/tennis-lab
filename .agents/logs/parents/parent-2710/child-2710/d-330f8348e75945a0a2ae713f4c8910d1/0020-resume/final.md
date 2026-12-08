床層だけを使う直射v2再計測と、S1・S2・W2の同一条件でのgeometry比較を共有GPU queueに投入しました。8光条件の支柱・ネットの全サンプルが、拡張した真上視点の画角に入ることをCPUで確認しました。直射の合否、透過率、共通視点のRGB、holdout 62枚のPSNRは計測待ちです。

同じ上空領域のCPU集計では、S2が158,214個、S1が10,804個、W2が4,404個でした。S2は500更新で7,524個、6,000更新で345,632個に達しました。15 checkpointのSHA-256を照合済みです。密度設定ごとの寄与は未検証です。 [集計と実行条件](https://github.com/Motoki0705/tennis-lab/blob/07d7a8ad3c711be6796c5bbcc1deb0d30da4edce/knowledge/runs/run-court-weather-sun-r3dg/README.md#airborne-geometry-during-the-s2-fit)

CPUテスト34件と規約テスト113件が通過しました。HEAD `07d7a8ad3c711be6796c5bbcc1deb0d30da4edce` をpushし、CI起動を確認しました。確定済みの累計は手元0.8502 GPU時間、A100は0時間です。 [draft PR #3231](https://github.com/Motoki0705/tennis-lab/pull/3231) · [固定診断fork `d6d5c46f103a6e20f760afc10d484fb4109ded76`](https://github.com/Motoki0705/Relightable3DGaussian/commit/d6d5c46f103a6e20f760afc10d484fb4109ded76)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203596605773115855_2026-12-04T16-56-34-226884144Z_2287614_i2710-r3dg-b00-floor-layer.job","0-8203596212356999867_2026-12-04T17-03-07-643000132Z_2426648_i2710-r3dg-b00-geometry-comparison.job"]}}