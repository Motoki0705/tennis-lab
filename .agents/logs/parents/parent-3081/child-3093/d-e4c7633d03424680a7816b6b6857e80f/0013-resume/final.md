委任 branch `codex/parent-3081-issue-3093-primary` の #3258 に、GPU 投入の1スロット既定、Python 3.6 の標準出力回収、小規模学習の検証記録をまとめました。本文は `Closes #3093`、HEAD は `4932488c462abf3cbba708801302f5d06f9a36c6` です。[統合 PR #3258](https://github.com/Motoki0705/tennis-lab/pull/3258)

- 対象テスト31件成功（37.57秒）。#3190 の入力照合記録、worktree 配置、`--no-traverse` と、#3093 の両修正を確認しました。
- pre-commit の Ruff・mypy が成功し、push 前の規約テスト128件が成功しました（77.26秒）。ナレッジ849ノードはエラー・警告ともに0件で、同梱スクリプトの構文検査も成功しました。
- #3232 は本文に統合先を記載して閉じました。[旧 PR #3232](https://github.com/Motoki0705/tennis-lab/pull/3232)

push 後の CI 起動を確認しました。正式レビューの事前検査で残った指摘は、この worker の終了・回収に関する2件です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}