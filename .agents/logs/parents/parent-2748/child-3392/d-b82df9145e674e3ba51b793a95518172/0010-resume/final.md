{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 3434,
  "outcome": "repaired",
  "head_sha": "657b1ad11f6bfba6a45c3de7a0118ed14250afc7",
  "summary": "C22 #3427 を取り込み、Auto の split 集計と C21 の全試合集計を両立させました。C21 にクリップの部分集合を渡す呼び出しは明示的に拒否します。動画バッチのテストでは両方の実行順を維持し、重複した knowledge ノード番号は C21 側を194へ移しました。同じ ready PR に push しました。",
  "verification": [
    "明治 V6 の保存済みデータから読み取り専用で C21 の全1,646セルを再計算し、差分0件でした。",
    "C22 の split 集計、C21・Auto・旧 DB の PostgreSQL 結合テストを含む81件と、動画バッチ2件が通過しました。コミット後の集計範囲の確認2件も通過しました。",
    "knowledge 検証は865ノードでエラー0件でした。pre-commit の ruff と mypy が通過し、最新 main との競合解消を確認しました。",
    "C18 の推定コードは前回検証時と一致しています。C18 の再採点と全件 CI はこの修正ターンでは未実施です。"
  ],
  "parent_request": null
}