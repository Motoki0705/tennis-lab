初回のW1 GPU smokeは、既知平面と雨を各1視点描画した後、霧の回転配列のハッシュ化で停止しました。途中出力で確認した既知平面の投影誤差は **0.00105 px**、遮蔽された粒子の寄与は0、観測したGPU総使用量は171 MiBでした。

配列の格納順に依存しないよう修正し、固定commit `977ab8ec85ce98aa7a773f164a8c3ab6f328e914` をpushしました。CUDAソースが一致することを確認し、検証済みのwheelを再利用しています。[WeatherEdit fork](https://github.com/Motoki0705/WeatherEdit/commit/977ab8ec85ce98aa7a773f164a8c3ab6f328e914)

CPUテスト30件と規約テスト113件が通り、`677547fcb9544824d46e97d5845837e422dbde19` をpushしました。[ドラフトPR #3194](https://github.com/Motoki0705/tennis-lab/pull/3194)

初回のqueue占有は61.48秒で、暫定予算の残りは **28分58.52秒** です。修正版を共有queueに再投入しました。70万粒の霧とB00の候補16視点は結果待ちです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203811815745165633_2026-12-02T05-09-44-254834366Z_2997655_i2710-w1-weatheredit-smoke-r2.job"]}}