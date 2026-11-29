実験ノード114とREADMEに、共通のscore閾値0.5でK=1→8の候補上限差が約14ポイントから0.19ポイントへ縮み、候補再選択の回復余地がほぼ消えたことを追記しました。検出器の改善やscoreを考慮した候補比較を、閾値の扱いを検討する別実験として記録しました。 [PR #2897](https://github.com/Motoki0705/tennis-lab/pull/2897)

新HEAD `b58aecc8b1474819fa32596410ab46ba75f180ab` でPR本文と同じ検証コマンドを再実行しました。集計21ファイルは保存版とバイト一致し、knowledge検査はエラー・警告0件でした。実行証拠を更新してpush済みです。 [Knowledge library CIは実行中](https://github.com/Motoki0705/tennis-lab/actions/runs/46244841638)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}