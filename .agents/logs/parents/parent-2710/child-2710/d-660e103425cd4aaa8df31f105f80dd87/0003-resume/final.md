S1の実装を [GS-IR fork](https://github.com/Motoki0705/GS-IR/tree/e5b6ed7373d7e3b9ba048cd19c22beefff6f8c6d) にpushしました。固定commitは `e5b6ed7373d7e3b9ba048cd19c22beefff6f8c6d` です。完全Kと固定split、geometryを凍結した材質分解、分割bake、正射影シャドウマップ、共通の天空・直射からのlinear RGB出力を追加しました。

tennis-lab側のHEADは `44db2d697b71be050384ed4df2df233bfb016b7d` です。CPUテスト22件が通過し、実B00では撮影491枚と217,407疎点の入力ハッシュを照合しました。ruffとmypyも通過しました。共有CPU枠待ちのpre-push検証を独立jobに移したため、[draft PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193) の更新はその結果待ちです。 [実装と再現手順](https://github.com/Motoki0705/tennis-lab/blob/44db2d697b71be050384ed4df2df233bfb016b7d/knowledge/runs/run-court-weather-sun-gsir/README.md)

GPU消費は0時間です。独立環境を作成中で、CUDAビルド、GPU smoke、32視点QAは未実施です。本番費用は設計時の約67分〜295分超の概算で、S1の90分枠への適合は実測後に判断します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T004506Z_9989636d1723_i2710-gsir-uv","20261202T011229Z_e9562f691753_i2710-gsir-prepush"]}}