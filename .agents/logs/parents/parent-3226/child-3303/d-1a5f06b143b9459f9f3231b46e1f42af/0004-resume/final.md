人物の三角測量をフレーム区間ごとにプロセス分割し、ready PR を作成しました。ブランチは `codex/parent-3226-issue-3303-primary`、HEAD は `cc0211a415c2e4fc9036d73168e6d0b10214f89a` です。 [PR #3438](https://github.com/Motoki0705/tennis-lab/pull/3438)

固定7本・5,376フレームで、1・2・4・8分割の三角測量の全5配列がバイト一致しました。1分割と既定の2分割では、solverの計時フィールド2種を正規化した後、下流を含む28成果物の配列・artifact ID・execution keyが一致しました。固定ベースで作った `clip_027` のstoreも `overwrite=false` で `cached` になりました。

| 最長 `clip_035` の分割数 | wall秒 | CPU秒 | ピークRSS |
|---|---:|---:|---:|
| 1 | 262.61 | 295.13 | 1.00 GiB |
| 2（既定） | 57.52 | 117.66 | 2.09 GiB |
| 4 | 34.30 | 134.44 | 3.24 GiB |
| 8 | 23.99 | 185.33 | 5.35 GiB |

4 CPUワーカーの模擬では、2分割で7本の経過時間が563.17秒から149.17秒に短縮し、全プロセスのピークRSSは4.60 GiBから8.74 GiBに増えました。計測値はプロセス分割と子のスレッド上限の両方を反映しています。

ruff・mypyと規約テスト286件が通過しました。PR CIは実行中です。GPUと重ねたE2E比較は #3304 の確認項目です。 [CI実行](https://github.com/Motoki0705/tennis-lab/actions/runs/47125584751)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}