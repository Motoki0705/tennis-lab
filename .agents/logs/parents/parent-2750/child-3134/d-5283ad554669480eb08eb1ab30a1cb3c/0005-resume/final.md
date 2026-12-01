制御token混入のmajor修正を、既存のready PRにpushしました。

- 実装 `codex/parent-2750-issue-3134-primary`、HEAD `8d554bcd540707512132354ada65457c828d06d8`。[PR #3153](https://github.com/Motoki0705/tennis-lab/pull/3153)
- 記録 `codex/parent-2750-issue-3134-knowledge`、HEAD `5c03ba167d85eaa99db59c5a335ad71d678e3bd0`。[PR #3155](https://github.com/Motoki0705/tennis-lab/pull/3155)

4モデルの実tokenizerで、指摘された4つのIDをCPT文書とSFT回答の両方で拒否し、コードが付けるEOSは末尾に1個残ることを確認しました。拒否集合には実行時のadded token全件（M1〜M4で41・33・138・33件）が含まれます。

回帰テスト10件を追加し、関連テスト16件が19.80秒で成功しました。pre-commitとpush前の規約テスト210件も成功しました。記録HEADで再実行した動画48条件と2画像入力4件のtoken数・入力hashは保存JSONと一致しました。実装CIは進行中で、記録のKnowledge CIは成功しています。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}