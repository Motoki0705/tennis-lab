#3562 の後方互換5項目を削除し、[ready PR #3573](https://github.com/Motoki0705/tennis-lab/pull/3573) を作成しました。削除対象の参照は `src`・`scripts`・`tests`・`docs` で各項目とも0件です。

- ブランチ `codex/parent-3524-issue-3562-primary`
- HEAD `e413c31bb2b6d4587299697aa1d9a8efcbbc2d88`
- 関連テスト213件、analytics 単体658件、PostgreSQL 17.12 結合69件、prepush 440件が成功しました。Ruff・mypy も通過しました。共有 `.venv` の不足依存は `uv.lock` の版を一時ディレクトリに配置して補いました。

[PR の CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47499371118) は実行中です。親課題の固定クリップでの出力比較は未確認です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}