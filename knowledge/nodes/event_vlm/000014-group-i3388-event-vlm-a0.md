---
id: group-i3388-event-vlm-a0
type: group
task: event_vlm
sequence: 14
recorded_at: '2026-12-04'
title: A0自由生成のval基準とM4の連続バッチ評価
issue: 3388
provider: codex
date: '2026-12-04'
status: done
summary_impact: updated
members:
- run-i3388-m1-nonthinking
- run-i3388-m2-nonthinking
- run-i3388-m3-nonthinking
- run-i3388-m4-nonthinking
- run-i3388-m4-thinking-fixed-batch
- run-i3388-m4-thinking-stream
parents:
- run-i3144-event-vlm-sft-v1
papers: []
---

M1〜M4の非思考をval各848件で測定し、M4思考は同じ64件で速度と長さを調べました。自由生成に厳格JSON採点を適用したベースラインです。人間が指定したtool call経路の全件評価は後続の判断と実装に委ねます。 [評価ランナー #3473](https://github.com/Motoki0705/tennis-lab/pull/3473) · [tool call実装 #3477](https://github.com/Motoki0705/tennis-lab/pull/3477)

## 固定入力と採点

`event-vlm-sft-v1` のvalは oracle_gt 111件、upstream_pred 129件、web_annotation 608件です。入力は8 fps・前後1秒・640×360、tennisはcam0、soft_tennisはcam0とcam3、質問は `prepare_chat(row, "a1", for_training=False)`。公開release manifestのSHA-256は `6676ad3a2b895449a1b8f2e04b1531caec91eafe3d0b101063b5c0c13629c285`、val専用manifestは `e391727d1d10eab3e1bc6831b690a83ea9298c1bbeb589bf728b7ea30adf53db`、Drive の `data/event_vlm/event-vlm-sft-v1-val-v1/val.tar` は `ecebcd6c316813cb5193a56f6c85789ed07c14c47e70ab6caf2913826e08522b` です。meiji-iaの本人専用領域で1,432 mediaを照合しました。

出力全体を厳格なJSONとして採点し、書式違反とラベル違反を分けました。各runに由来別の指標とSHA-256、Driveの `metrics.json` にクラス別P/R/F1と混同行列を保存しました。非思考のM2とM4は全件がパースエラーで、大分類・詳細のaccuracy/macro-F1は0でした。M1の全体の大分類accuracyは1.10%、M3は0.61%でした。testでの評価は未実施です。

LSF 3473〜3475の最初の本番は無効です。M1・M2の停止トークンの欠陥とM3の旧Transformers経路の反復を確認しました。生出力はDriveの `outputs/event_vlm/evaluate/a0/20261203T090843Z-cde6`、`20261203T095435Z-55d6`、`20261203T102748Z-564e` に残しています。 [やり直した本番の照合](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7379320626)

## M4の連続バッチ比較

LSF 3484 と同じval 64件で、入力・質問・視覚トークン数が一致しました。採点一致は各設定で全件 `parse_error` の一致です。3484の同じ候補への準備・推論の配賦値は224.72秒でした。 [非思考の測定](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7399324882)

| LSF | 同時件数 | バッチトークン上限 | MTP | 採点一致 | 生成文の完全一致 | 準備待ち＋推論 | 読み込み込み |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 3491 | 4 | 8,192 | 無効 | 64/64 | 45/64 | 109.20秒 | 1,109.36秒 |
| 3492 | 8 | 8,192 | 無効 | 64/64 | 44/64 | 88.02秒 | 894.73秒 |
| 3493 | 8 | 16,384 | 無効 | 64/64 | 43/64 | 82.10秒 | 627.10秒 |
| 3494 | 8 | 16,384 | 1トークン | 64/64 | 46/64 | 79.18秒 | 649.18秒 |

3493の壁時計が最短で、準備待ちと推論の処理量は3484の配賦時間に対して2.74倍でした。入力準備の待ちは61.27秒から3.04秒に減り、抽出8並列とGPUの処理を重ねました。MTPは固定snapshotで動作し、準備待ち・推論は2.92秒減りましたが、読み込み込みは22.08秒増えました。思考の64件は同時8件・バッチ上限16,384・MTP無効を採用しました。CUDA graph、prefix caching、chunked prefillを有効にしました。

## M4の思考長と全件時間

| LSF | 保存件数 | 上限 | 思考 token 中央値 / p95 / 最大 | 上限到達 | 準備待ち＋推論の秒/件 | 壁時計 |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| 3485 | 4/64 | 16,384 | 7,233 / 8,153 / 8,153 | 0 | 80.48 | LSF 1,269秒で失敗 |
| 3501 | 64/64 | 65,536 | 6,388.5 / 11,560 / 13,314 | 0 | 37.97 | 読み込み込み3,051.60秒、LSF 3,163秒 |

3501は生成上限65,536で打ち切りなし、厳格採点はresolved 17、no_event 4、parse_error 42、invalid_label 1でした。読み込みを一度、残りの壁時計を標本規模で比例させると、val 848件が約9時間7分です。生成全体の最大は13,338 tokenでした。同じ64件からは16,384上限の打ち切りは観測されませんが、この上限の連続バッチの実測と残り784件の長さは未確認です。旧経路の4件を単純比例すると準備・推論のみ約18時間57分です。上限、seed、処理方式、標本数の違いがあり、上限だけの効果は推定できません。 [思考の測定](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7401272302)

共通の `submit.sh` は準備時のworktree展開に240秒の制限があり、最初の投入では時間切れになりました。準備と投入を分け、現在の試行では実行前に同じツリーの固定HEADとサブモジュールを照合しました。ローカルキャッシュの一時URLを用いる場合は、その前に入れ子を含め `git submodule init` で登録します。 [投入の修正記録](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7400187230)
