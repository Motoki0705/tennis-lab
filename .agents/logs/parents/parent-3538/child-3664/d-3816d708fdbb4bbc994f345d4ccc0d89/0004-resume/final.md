{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 3676,
  "outcome": "repaired",
  "head_sha": "0b61124217baf3fb84968b82947c67c88b38cd7f",
  "summary": "main の取り込み競合を解消し、サーブ分析のコース割合・母数・試行一覧が同じ実用集計を参照するよう統合した。PR #3676 の既存ブランチへ push 済み。",
  "verification": [
    "frontend単体165件、型検査、lint、デモビルド、起動テスト6件が通過。",
    "サーブ画面のPC Playwright 1件が通過。実用集計5本中2本と厳格集計4本中1本の表示、および結果未記録の推定サーブを含む試行一覧を確認。",
    "対象Python 92件、Ruff・mypyのpre-commit、git diff --checkが通過。",
    "統合前後でanalyticsとbackendの差分は0件。V6再計測、Playwright全件、prepush 291件は取り込み前HEADでの実績。push後のCIは呼出側CLIへ引き継いだ。"
  ],
  "parent_request": null
}