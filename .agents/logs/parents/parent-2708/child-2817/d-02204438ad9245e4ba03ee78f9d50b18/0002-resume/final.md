共有memoryの3ファイルを `main` の版に戻し、PR差分から外しました。入口READMEの旧アンカーと `deployments.yaml` の表記で既存の引用が解決します。マージ後に親が専用CLIで引用先を更新する手順をPR本文に記載しました。[PR #2822](https://github.com/Motoki0705/tennis-lab/pull/2822)

`shared_memory validate`、関連pytest 1件、PR差分全体のpre-commit（ruff・mypy）が通過しました。比較元付きの `kg_validate.py --check-summary` は795ノードでエラー・警告0件でした。

`codex/parent-2708-issue-2817-primary` に `052c31bd75f62bd5058116d0ca5848096cf5f533` をpushし、`Knowledge library` CIの起動を確認しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}