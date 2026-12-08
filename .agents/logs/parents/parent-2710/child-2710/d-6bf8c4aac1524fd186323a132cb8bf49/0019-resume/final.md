静的3DGSと雨・霧MPMの7件が完了しました。[draft PR #3233](https://github.com/Motoki0705/tennis-lab/pull/3233) に結果を記録しました。HEAD は `fa9faa29276f0ac9e563bedfb514d15f9383980c` です。

| 段階 | 確認した成果 | キュー占有 | GPU総量ピーク |
|---|---|---:|---:|
| 静的3DGS再開 | 30,000反復、410,638 Gaussian | 998.011秒 | 3.608 GiB |
| 雨MPM | 500 tick、最大45,909粒子 | 197.131秒 | 4.475 GiB |
| 霧MPM | 500 tick、最大1,162,477粒子 | 267.991秒 | 4.506 GiB |

最終チェックポイント・点群と全1,000 tickのSHAを照合し、A100用の4.40 GBのアーカイブを作成しました。Drive転送とmeiji-iaでのCPU検証を実行中です。429視点の転送済みキャッシュを再利用し、本番の雨・霧それぞれの最終9フレームを検証します。[実測とSHA](https://github.com/Motoki0705/tennis-lab/blob/fa9faa29276f0ac9e563bedfb514d15f9383980c/knowledge/runs/run-court-weather-sun-letitsnow/cost-evidence.json)

累計は手元 **1.12495 GPU時間**、meiji-ia **0 GPU時間**です。残りの費用はA100でのSDS、rollout、描画の実測待ちです。固定forkは[静的学習・MPM](https://github.com/Motoki0705/let-it-snow/commit/ecc27a60cd724fd6f38284cbfd9483dcd72ab5c0)と[SDS](https://github.com/Motoki0705/let-it-snow/commit/121dd332e68f4f4a9e4506edcc2a42bcf09df194)です。

CPUテスト16件（追加2件）、規約テスト113件、pre-commitが通過しました。CIとKnowledge libraryは実行中で、PR labelerは `startup_failure` でした。現時点で人間の追加判断は不要です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T141122Z_6e37fbedea60_i2710-w2-production-sds-transfer"]}}