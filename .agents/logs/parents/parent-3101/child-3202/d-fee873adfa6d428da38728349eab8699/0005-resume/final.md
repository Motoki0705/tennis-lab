[PR #3219](https://github.com/Motoki0705/tennis-lab/pull/3219) に `f3268b3e08acf536bfd5451bf0401db714ddc193` をpushし、互換性と検証結果を本文に追記しました。ブランチは `codex/parent-3101-issue-3202-primary` です。 [CIは実行中です](https://github.com/Motoki0705/tennis-lab/actions/runs/46789340041)。

- Codex TUIは5,789件成功、失敗0件、スキップ8件（434.60秒）。clear・resumeのpayload、clearとcallbackの失敗、new・compactでの表示保持を確認しました。CLI `0.163.0` のビルドも成功しました（25.48秒）。
- Python回帰15件、pre-commitのruff・mypy、push前の規約テスト120件（76.40秒）が成功しました。
- clearだけを通知する旧TUIでは、再開後も配送は保留されます。`board inbox --unread` と `board read` で投稿を回収でき、新パッチのresumeで自動配送が再開します。公式版 `0.172.0` の隔離検証では、callbackなしで2件の担当が表示され、3件の通知が同じthreadに別々に受理されました。

パッチ版TUIの実機再開は、人間と導入時期を決めた際の確認事項としてPRに残しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}