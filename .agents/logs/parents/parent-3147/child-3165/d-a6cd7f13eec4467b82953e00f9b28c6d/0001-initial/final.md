`research-session`、研究issueのテンプレート、記録ひな形、`knowledge/research/` の軽量CI判定をコミットしました。研究記録の相対リンクは実験ファイルの階層まで検査します。

- ブランチ `codex/parent-3147-issue-3165-primary`
- HEAD `41d2cd6b54e2f05929847a76f6170ca68181d2fb`
- 関連pytest 249件、親CLIの既存E2E 3件、pre-commitのRuffとmypyが成功。凍結履歴を除く旧参照は0件。
- Claude Opusは読み取り専用で起動し、公開論文から比較実験を提案しました。終了値は0、実効モデルは `claude-opus-5-5`、指定effortは `xhigh` です。

push前の規約テストを実行中です。結果を受け取ったターンでpushとready PR作成に進みます。

**親の判断が必要な点**は、研究issueを開いたまま成果を取り込む経路です。現行の `review-request` と `merge-knowledge` は、研究issueへの参照だけを持つPRを拒否します。正式な子issueを加えると実験ワーカーの実行対象も変わります。研究PRに限定したCLI対応を追加するか、取り込み単位を再合意するかを決める必要があります。試験運用は未実施です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T162930Z_562fe1a34bab_research-session-prepush"]}}