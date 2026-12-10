[draft PR #3233](https://github.com/Motoki0705/tennis-lab/pull/3233) を更新しました。branch は `codex/parent-2710-issue-2710-w2`、HEAD は `9456d3780f68673a07d11821cb3329e2b1acc5ae` です。

静的学習5件と雨・霧の500 tick MPMを依存順に投入しました。記録時点で静的学習は15,000反復まで完了しています。

| 完了反復 | Gaussian数 | キュー占有 | GPU総量ピーク | RSSピーク |
|---|---:|---:|---:|---:|
| 10,000 | 353,620 | 206.584秒 | 3.080 GiB | 5.101 GiB |
| 15,000 | 410,638 | 213.743秒 | 3.608 GiB | 5.104 GiB |

meiji-iaのLSF CPUジョブ `3550` は、雨の9フレーム・720×480の入力と273ファイルのSHA照合を56秒で完了しました。診断には予備の259 tickの雨軌跡と、本番の共有キャッシュ4視点を使いました。A100 80 GBは別ジョブが使用中で、Torchの割当上限を外した1更新の計測は未投入です。[SDSの固定fork `121dd332e68f4f4a9e4506edcc2a42bcf09df194`](https://github.com/Motoki0705/let-it-snow/commit/121dd332e68f4f4a9e4506edcc2a42bcf09df194) · [静的学習・MPMの固定fork `ecc27a60cd724fd6f38284cbfd9483dcd72ab5c0`](https://github.com/Motoki0705/let-it-snow/commit/ecc27a60cd724fd6f38284cbfd9483dcd72ab5c0)

終了済みの累計は手元 **0.83529 GPU時間**、meiji-ia **0 GPU時間**です。残る静的学習とMPMの部分見積もりはp10／p50／p90で **0.474／0.648／1.182 GPU時間**です。W2全体の見積もりには本番形状SDS、rollout、描画の実測が必要です。[ジョブID・SHA・費用の根拠](https://github.com/Motoki0705/tennis-lab/blob/9456d3780f68673a07d11821cb3329e2b1acc5ae/knowledge/runs/run-court-weather-sun-letitsnow/cost-evidence.json)

CPU契約14件、規約テスト113件、pre-commitが通過しました。CIとKnowledge libraryは起動済みで、PR labelerは `startup_failure` でした。現在、人間の追加判断は不要です。最終MPMジョブの結果を受けて、本番入力を照合します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203608286682468672_2026-12-04T13-41-53-317531327Z_3011721_i2710-w2-b00-mpm-500-fog-resume.job"]}}