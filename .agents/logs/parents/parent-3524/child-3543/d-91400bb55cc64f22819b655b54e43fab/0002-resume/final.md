ボール比較描画・多視点再選択・tracklet DP を削除し、`Closes #3543` を含む ready PR を作成しました。[PR #3549](https://github.com/Motoki0705/tennis-lab/pull/3549)

- ブランチ `codex/parent-3524-issue-3543-primary`
- HEAD `8704586bba8befba4cf0d57f0889e97e5d84fb3c`
- PostgreSQL 17 を含む受入テスト1,141件と `prepush` 440件が成功し、pre-commit の Ruff・mypy も通過しました。
- 削除前の `current` の v5 成果物を読み直し、再保存したペイロードと配列の SHA-256 が一致しました。参照検索の一致は規約登録6行、`knowledge/` の過去記録43行、追記専用ログ15行です。

GitHub CI は実行中です。[CI run](https://github.com/Motoki0705/tennis-lab/actions/runs/47492173347)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}