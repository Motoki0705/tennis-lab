ボール比較描画・多視点再選択・tracklet DP を削除しました。ブランチは `codex/parent-3524-issue-3543-primary`、HEAD は `8704586bba8befba4cf0d57f0889e97e5d84fb3c` です。

- 設定・固定評価バンドルの77件と、ボール選択・レシピの16件が成功しました。pre-commit の Ruff・mypy も通過しました。
- 削除前に生成した `current` の `ball_points` v5 を読み込み、再保存したペイロードと配列の SHA-256 が一致しました。
- 参照検索の一致は規約登録6行、`knowledge/` の過去記録43行、追記専用の `.agents/logs/` の過去記録15行です。

PostgreSQL 17 を含む受入テストと `prepush` を独立ジョブで実行中です。両方の成功確認後に push し、`Closes #3543` を含む ready PR を作成します。[#3543 の検証記録](https://github.com/Motoki0705/tennis-lab/issues/3543#issuecomment-7433751178)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T065603Z_062351191fa0_i3543-acceptance","20261205T065603Z_77b3c6eaf7f5_prepush"]}}