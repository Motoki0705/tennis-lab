{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 3597,
  "outcome": "repaired",
  "head_sha": "af34f454dc04741bbc5f25ab0337b3fe4043c244",
  "summary": "V6照合テストを tests/unit/scripts/tennis_web/ に移し、src から scripts への逆参照を解消しました。勝者と終了原因の欠落を検出する2ケースを内容そのままで移し、既存PRのブランチへ push しました。",
  "verification": [
    "修正前に、CIと同じ逆参照エラーをローカルで再現しました。",
    "修正後は、失敗していた規約テストを含む入口テスト5件とV6照合テスト2件が30.76秒で成功しました。",
    "pre-commit の ruff と mypy が成功しました。",
    "全件テスト、prepush、DB再構築は今回の自動修正では未実施です。新HEADのCI確認は呼出側CLIに引き継ぎました。"
  ],
  "parent_request": null
}