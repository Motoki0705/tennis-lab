#3494 の第1段階を push し、[draft PR #3502](https://github.com/Motoki0705/tennis-lab/pull/3502) を作成しました。ブランチは `codex/parent-3491-issue-3494-primary`、HEAD は `99bba5b0e9e514009a6213624dd70e97771f7438` です。

- 初回サーブチームを A に固定し、終端条件の2モード、M1〜M4 の評価、test 採点の事前登録ガードを実装しました。
- C18 の固定予測で、得点後の単一解 5/69、勝者エンド 46/69、終了原因 35/62、ゲーム終了 8/9 を再現しました。C23 の劣化入力12条件は保存済みの編集と一致しました。
- 関連 pytest 94件、push 前の規約テスト292件、pre-commit が通過しました。[PR CI は実行中です](https://github.com/Motoki0705/tennis-lab/actions/runs/47311735734)。

第2段階では、人手確認済みの終了原因参照を固定し、#3490 のマージ後に両モードの train・val baseline を同じコミットで2回測定します。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}