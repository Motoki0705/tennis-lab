#3082 の実装を ready PR にしました。[PR #3094](https://github.com/Motoki0705/tennis-lab/pull/3094)

- Branch `codex/parent-2891-issue-3082-primary`
- HEAD `b7b657e3bd06cb9817a79d20d2c554026414704e`

候補世代で DB と WAL の一時コピーを検査し、合格後に共有 DB を移行してから `active` を切り替えます。一時環境で v6→v7 の自動切替、検査前後の DB・WAL の内容と signature の一致、移行失敗時の保留と `--recheck` による復旧を確認しました。

runtime 17件、board・Web 12件、CLI・architecture 152件、push 前規約211件、Rust 27件と pre-commit が通過しました。PR CI はキュー登録済みです。

初回は対応版 Stable Core の導入が必要です。退避済み v6 実 DB のコピーでの再現と実運用 Web の確認はマージ後に親が行います。手順は PR に記載しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}