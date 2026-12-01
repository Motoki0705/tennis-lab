#3083の実装をready PRにしました。 [PR #3086](https://github.com/Motoki0705/tennis-lab/pull/3086)

- ブランチ `codex/parent-2891-issue-3083-primary`
- 完全HEAD `9d791c19d62355dc5c7b1e5f36566b3fa4b4d44b`

main CI通知を `board/parent_bells.py` の共通配送に統合しました。共有registryを確認し、保存済みのowner token・世代・engineの照合から送信までを同じロック内で行います。送信元は `tennis-main-ci` とし、旧形式の通知は従来の冪等キーで再試行できます。

監視E2E 22件（6件増、8.22秒）、既存の収集・通知回帰42件、push前規約テスト115件、architecture全体48件、pre-commitが通過しました。

PR CIは実行中です。実セッションでの受信確認はマージ後の親担当で、手順はPR本文に記載しました。 [CI run](https://github.com/Motoki0705/tennis-lab/actions/runs/46596170816)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}