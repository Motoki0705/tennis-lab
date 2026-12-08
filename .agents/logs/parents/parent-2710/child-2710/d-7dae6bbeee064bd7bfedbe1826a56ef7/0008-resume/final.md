W1のGPU smokeが完了しました。既知平面4視点の最大投影誤差は **0.00184 px**。B00では16視点・32 JPEGを検証し、70万粒の霧まで描画できました。GPU総使用量の観測最大は **4,929 MiB** でした。

- **雨**は1万粒で交点22/22点を再検出し、変位p95は0.16 pxでした。3万粒では20/22点、p95は3.70 pxでした。
- **霧**は両候補ともコート線をほぼ隠し、交点の再検出は0/20点でした。正式な32視点QAには、検証済みの共有遮蔽proxy、薄い霧の候補の承認、W2との強度合わせが必要です。
- 初回失敗を含むGPU queue占有は **110.21秒**、暫定予算の残りは **28分09.79秒** です。今回の候補で1,024枚を描画・JPEG化する暫定見積もりは起動等込みで3.6–7.2分、JPEGは84–94 MiBです。正式proxyの準備費用と薄い霧での容量は未計測です。

実測を[ドラフトPR #3194](https://github.com/Motoki0705/tennis-lab/pull/3194) と[計測記録](https://github.com/Motoki0705/tennis-lab/blob/bc8300979ec11d5ac897beca9f300d745789e97c/knowledge/runs/run-court-weather-sun-weatheredit/smoke-summary.json) に記録しました。GPU実行HEADは `677547fcb9544824d46e97d5845837e422dbde19`、WeatherEditの固定commitは `977ab8ec85ce98aa7a773f164a8c3ab6f328e914` です。CPUテスト30件とknowledge検証が通り、記録commit `bc8300979ec11d5ac897beca9f300d745789e97c` はpush前の規約テストの割当待ちです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T054650Z_6a2f30d9bd12_i2710-w1-smoke-record-prepush"]}}