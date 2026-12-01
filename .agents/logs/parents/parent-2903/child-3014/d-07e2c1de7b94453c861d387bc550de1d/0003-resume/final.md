{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 3016,
  "outcome": "repaired",
  "head_sha": "5790a4a4c20483f0503262e6f32af70fe1a1da23",
  "summary": "可視化テストの review パッケージとの名前衝突を解消しました。単体・文書テストの import を運用コードと同じ lib.ops_review.knowledge_evidence に変更し、既存ブランチへ push しました。",
  "verification": [
    "可視化テストと同じプロセスで CI と同じ import エラー11件を再現しました。修正後は同じ構成で13件すべて通過しました。",
    "可視化・単体・文書・名前空間衝突の回帰テストを2並列で実行し、159件が通過しました。",
    "ruff の検査と書式確認、pre-commit の ruff・mypy、git diff --check が通過しました。",
    "新HEADのPR CI結果は呼出側CLIの確認待ちです。"
  ],
  "parent_request": null
}