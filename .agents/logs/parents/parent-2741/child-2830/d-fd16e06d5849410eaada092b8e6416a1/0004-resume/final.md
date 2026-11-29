{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 2835,
  "outcome": "repaired",
  "head_sha": "4dc39e7966dcb6fe1e82923f0986bcea01468c8f",
  "summary": "最新の main を取り込み、レシピ分割後の import と ball_points v5 のグラフ期待値を更新しました。分割前の参照データを使った全ノード比較を維持し、同じ PR ブランチへ push しました。",
  "verification": [
    "レシピグラフ9件、検出器キャッシュ再利用、観測の結合、三角測量、保存・再読込を含む関連 pytest 34件が通過しました（9.84秒）。",
    "pre-commit の Ruff・mypy と git diff --check が通過し、取得した最新 main とのマージに競合がないことを確認しました。",
    "全件 pytest と実クリップの再生は今回未実施です。push 後の CI は呼出側 CLI に引き渡しました。"
  ],
  "parent_request": null
}