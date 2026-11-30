正式レビューのmajor 3件を修正し、既存のready PRへpushしました。ブランチは `codex/parent-2742-issue-2871-primary`、HEADは `a7e01e540b686cfd3a6ad7d7459f053bd7077c16` です。 [PR #2874](https://github.com/Motoki0705/tennis-lab/pull/2874)

1. `c1526ccb4` で、#2829の監査台帳にあるSHA-256をNPZ展開前に照合します。実clip_012の `R_final` を90°回した入力は、clip IDとファイル名を出して終了値1で拒否しました。照合を外すと回帰テストが失敗しました。
2. `a5c751d93` で、上流の `original-sha256.txt` と `s0-69/` を直接読めるようにしました。既存の実測出力をその配置で参照し、validation 11本を再実行しました。
3. `d15ac8470` で、正面角と身体区間が異なる2人の `StageRecorder` 出力を、frame・timestamp・raw ID・segment IDで結合するテストを追加しました。参照列の人物順を逆にした場合と、segment IDを落とした場合の両方で失敗を確認し、変異を戻しました。

36,380行の集計、11本の出力NPZ、4視点MP4は前回と一致しました。最終HEADでpytest 38件、pre-commit、`repro.sh verify` の24ファイル、knowledge検証、再現パス661件が通過しました。PR CIは起動済みです。 [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46372612017) · [Knowledge library](https://github.com/Motoki0705/tennis-lab/actions/runs/46372612005)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}