{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 3676,
  "outcome": "repaired",
  "head_sha": "b024f219dfd4498cde852cbc0d82865afdcf4503",
  "summary": "main との競合を解消し、生成 API クライアントを統合した。失点内訳の実用根拠で A・B 両方を必須とし、OpenAPI と TypeScript 型を再生成した。既存ブランチへ push 済み。",
  "verification": [
    "Python 19件が通過。OpenAPI と実際の API の一致、推定勝敗・推定着地の応答、認可済みメディアを確認。",
    "frontend 単体165件、lint、型検査を含むデモビルド、失点グラフとサーブ分析の PC Playwright 2件が通過。",
    "Ruff・mypy の pre-commit と git diff --check が通過。",
    "集計ロジックの差分は0件。V6 再計測、Playwright 全件、prepush は先行 HEAD の実績。push 後の CI は呼出側 CLI へ引き継いだ。"
  ],
  "parent_request": null
}