公開版のLet it Snow!は動的な `GradScaler` を使います。`optimize.py` 382行で初期化し、475〜478行でbackward、optimizer、scale、schedulerを進めます。雨の3試行目を止めたRGB勾配検査は派生forkで追加されていました。 [公開版の初期化](https://github.com/galfiebelman/let-it-snow/blob/dd02634adf2f6d6a847c1861729f6f221876ec34/optimize.py#L380-L382) · [更新順序](https://github.com/galfiebelman/let-it-snow/blob/dd02634adf2f6d6a847c1861729f6f221876ec34/optimize.py#L475-L478)

**霧は弱・中各256枚の生成、SHA照合、W1と同じ距離帯での集計まで完了しました。** 0〜5 mの減衰中央値は、校正時の弱0.186・中0.373に対し、学習視点では弱0.9163・中0.9167でした。10 m以上では両群ともほぼ完全に減衰しました。この分布で比較に進むか、学習時刻に対応する校正をやり直すかは親の判断が必要です。 [強度分布と生成費用](https://github.com/Motoki0705/tennis-lab/blob/d268dede815076da6277f087bec758d250d4630d/knowledge/runs/run-court-weather-sun-letitsnow/cost-evidence.json)

雨はstep 2とscale 128を照合し、公開版と同じスキップとscale低下を行うforkで、LSF `3570 → 3571 → 3572 → 3573` を登録しました。先行jobの終了待ちで、雨の実測スキップ数は未確定です。残り998試行の計算は **1.31〜1.32 A100 GPU時間**の見込みです。完了分の占有は手元 **1.63602 GPU時間**、雨再開前のA100 **2.04167 GPU時間**です。手元queueは霧の描画を終え、雨のQAと描画は最終checkpointを待っています。 [固定fork `27c9c974443c3484e38216ca3005349580f34f95`](https://github.com/Motoki0705/let-it-snow/commit/27c9c974443c3484e38216ca3005349580f34f95)

ドラフトPR #3233を `d268dede815076da6277f087bec758d250d4630d` に更新しました。対象CPUテスト51件、規約テスト113件、Ruffが通過しました。CIとKnowledge libraryは実行中で、PR labelerは起動に失敗しました。 [PR #3233](https://github.com/Motoki0705/tennis-lab/pull/3233)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T015425Z_3351d126ead9_i2710-w2-await-rain-amp"]}}