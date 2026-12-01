正式レビューのmajor 1件を修正し、同じready PRにpushしました。 [PR #3086](https://github.com/Motoki0705/tennis-lab/pull/3086)

- ブランチ `codex/parent-2891-issue-3083-primary`
- 完全HEAD `660f3260ff42fb55f230ae62557b976ad9113d4e`

registryの初期化に失敗した新規通知は `parent_registry_unavailable`、保存済み宛先での送信前の失敗は `route_unavailable`・再試行可として記録します。親番号が欠損・不正な場合は `parent: null` と表示します。正常な宛先への配送と `last_poll` の更新が続くことを確認しました。

監視E2E 30件（追加8件、12.16秒）、既存の収集・通知回帰42件、push前規約テスト115件、pre-commitが通過しました。

新HEADのPR CIは起動済みです。実セッションでの受信確認はマージ後の親担当です。 [CI run](https://github.com/Motoki0705/tennis-lab/actions/runs/46598573843)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}