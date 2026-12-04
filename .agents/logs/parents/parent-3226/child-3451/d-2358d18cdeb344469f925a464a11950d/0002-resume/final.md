#3451 の修正を push し、ready PR を作成しました。 [PR #3453](https://github.com/Motoki0705/tennis-lab/pull/3453)

旧テストは `clip_000/cam0` の公開を前提にしていました。1 ワーカーでクリップを逆順にすると、`clip_001/cam0` が先に公開され、旧テストの `KeyError` を再現しました。修正後は進捗記録と `scene.json` から破損対象を選び、実際のクリップ ID で失敗を照合します。完成済み export の破損は `overwrite` の両設定で拒否され、公開済みの `scene.json` と `annotation.json` は各試行後にバイト一致しました。

実行順とワーカー数を変えた 4 条件で各 2 件、対象ファイル全 36 件、push 前の規約テスト 4 件が通過しました。Ruff、mypy、pre-commit も通過しています。

ブランチは `codex/parent-3226-issue-3451-primary`、HEAD は `845dbde750e65610c1af92a48c6e19f88aa4530e` です。PR CI は実行中です。 [CI run](https://github.com/Motoki0705/tennis-lab/actions/runs/47165695172)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}