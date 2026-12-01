{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 3060,
  "outcome": "repaired",
  "head_sha": "bbbbcef70f7459aa2b0d834e08b7e5f5800b2f14",
  "summary": "子プロセスに起動元が選んだソースディレクトリを渡し、pytestとpytest-xdistを実行世代の依存検査に登録しました。CIで失敗した2件を修正し、同じPRにpushしました。",
  "verification": [
    "CIで失敗した2件を含む実行経路・資源調停のテスト102件と、世代検証・文書テスト124件が通過しました。",
    "ロック固定版のpytest 9.2.0を使った一時環境で、運用依存34件のバージョン照合が通過しました。共有venvのpytestは9.1.1のため、実運用で新世代を有効化するには固定版との整合が必要です。",
    "pre-commit、ruff、bash構文検査、差分の空白検査が通過しました。新HEADのPR CI結果は未確認です。"
  ],
  "parent_request": null
}