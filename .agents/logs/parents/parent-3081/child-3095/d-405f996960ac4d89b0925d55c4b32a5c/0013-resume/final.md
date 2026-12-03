#3262 の DINO 修正と #3288 の Drive pin を、[#3190](https://github.com/Motoki0705/tennis-lab/pull/3190) の branch `codex/parent-3081-issue-3095-primary` に統合しました。ローカル HEAD は `8b52056056409a428b8f233ec6a5cd8afc20292a`。pre-commit の Ruff・mypy が通り、統合 HEAD の対象テストと push 前規約テストを起動しました。

動画・標準資産・共有校正の計31点の取得記録を、統合 HEAD の manifest pin と照合しました。共有校正10点は WSL の実行用ディレクトリでも全件照合済みです。meiji-ia の既存環境の構築記録も統合 HEAD と一致したため、この版で再利用できます。

テスト成功後に push し、#3190 に `Closes #3095` を追加して #3262・#3288 を閉じます。その統合 HEAD で両環境の通し試験を開始します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T153345Z_cd40c8fbea3d_e2e-3095-closing-pr-verification"]}}