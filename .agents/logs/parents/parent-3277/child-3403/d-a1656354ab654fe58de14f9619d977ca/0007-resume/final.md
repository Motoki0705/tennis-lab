{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 3404,
  "outcome": "repaired",
  "head_sha": "dfb0a7ae6be1b8a0809eb58e8b123fae67c00529",
  "summary": "FastHMR と ECPose の preflight テストで、Hydra の設定合成時にレシピを選ぶようにした。レシピグラフの身体配置ハッシュ4種を、各経路が実際に記録する値に更新した。修正はテスト2ファイルに限り、PR #3404 の既存ブランチへ push した。",
  "verification": [
    "修正前に FastHMR の preflight と標準レシピグラフの失敗をローカルで再現した。",
    "修正後は CI で失敗した7件を含む関連 pytest 107件が通過した（18.35秒）。",
    "git diff --check と pre-commit の Ruff・mypy が通過した。検証結果を PR 本文に追記した。",
    "規約テスト一式と実データの再生・採点は再実行していない。新しい HEAD の CI は呼出側に引き継いだ。"
  ],
  "parent_request": null
}