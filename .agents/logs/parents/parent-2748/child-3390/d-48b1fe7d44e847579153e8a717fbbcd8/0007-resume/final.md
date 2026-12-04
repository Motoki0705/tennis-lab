参照隔離テストの修正を `codex/parent-2748-issue-3390-primary` に push し、PR 本文に検証結果を追記しました。HEAD は `b655c01d90a5a03d8902f715114fcfc80d61644c` です。 [PR #3428](https://github.com/Motoki0705/tennis-lab/pull/3428)

合成 V6 入力で9条件の実経路を通し、評価用参照を開く前に推論が完了することと、test の参照だけを差し替えても train・val の出力が一致することを確認しました。候補生成の冒頭に `projects.json` の読み込みを一時的に入れると、`roots-auto` が先読みを検出して失敗しました。

一時変更の復元後、関連テスト96件と push 前の規約テスト287件が通過しました。修正差分はテスト2ファイルです。PR の CI と Knowledge library は実行中です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}