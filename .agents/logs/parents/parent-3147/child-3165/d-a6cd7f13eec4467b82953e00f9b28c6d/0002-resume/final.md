`research-session`、研究記録のひな形、記録専用CIを実装し、ready PRを作成しました。[PR #3180](https://github.com/Motoki0705/tennis-lab/pull/3180)

- ブランチ `codex/parent-3147-issue-3165-primary`、HEAD `41d2cd6b54e2f05929847a76f6170ca68181d2fb`
- 関連pytest 249件、push前の規約テスト255件（103.79秒）、pre-commitのRuffとmypyが成功。Claude Opusの読み取り専用起動も終了値0を確認しました。
- GitHubのCIとKnowledge libraryは実行中です。試験運用は未実施です。

**親の判断が必要です。** 現行の `review-request` と `merge-knowledge` は、研究issueへの参照だけを持つPRを拒否します。正式な子issueを作ると研究issue自身への実験委任も続けられません。研究issueを開いたまま成果を取り込めるようCLIを限定的に拡張するか、取り込み単位を再合意するかを決める必要があります。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}