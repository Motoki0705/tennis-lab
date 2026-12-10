A100の雨・霧パイロットは各3更新を完了し、チェックポイントとDriveのSHAを照合しました。

| 効果 | ウォーム秒／更新 | Torch予約ピーク | GPU総量の最大サンプル |
|---|---:|---:|---:|
| 雨 | 4.719〜4.771秒 | 68.574 GiB | ピーク未捕捉 |
| 霧 | 7.270〜7.329秒 | 73.986 GiB | 76,301 MiB |

本番SDSは各1,000更新を依存付きで投入済みです。LSFは雨 `3556 → 3559`、霧 `3557 → 3560 → 3561` です。32視点QA用のMPMも手元キューに4件投入し、雨・弱の500 tickを照合しました。 [ジョブIDとチェックポイントのSHA](https://github.com/Motoki0705/tennis-lab/blob/e0d52217a584a9bffb737b21e5a6422ddd1efc78/knowledge/runs/run-court-weather-sun-letitsnow/cost-evidence.json)

終了済みの累計は手元 **1.15314 GPU時間**、meiji-ia **0.11306 GPU時間**です。本番SDSは計測値と起動・終了時間から **3.58〜3.61 GPU時間**の参考見積もりです。区間中のDrive保存、QA、rollout、描画は実測待ちです。GPUの空き待ちがあるため、完了時刻は未定です。

HEAD `e0d52217a584a9bffb737b21e5a6422ddd1efc78` をpushしました。CPUテスト21件、規約テスト113件、pre-commitが通過しました。現時点で人間の追加判断は不要です。 [draft PR #3233](https://github.com/Motoki0705/tennis-lab/pull/3233) · [SDS固定fork](https://github.com/Motoki0705/let-it-snow/commit/121dd332e68f4f4a9e4506edcc2a42bcf09df194)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T172955Z_985423261292_i2710-w2-lsf-production-sds"]}}