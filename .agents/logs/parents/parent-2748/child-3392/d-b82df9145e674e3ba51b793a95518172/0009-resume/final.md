{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 3434,
  "outcome": "repaired",
  "head_sha": "0b9354da254b67811ea1e2d59d20403b22dca65a",
  "summary": "進捗 JSON のキー順への依存を結合テストから外しました。共有モデルのロード失敗で1クリップが失敗し、もう1クリップがブロックされることを確認し、失敗クリップの ID を実際に失敗した打球検出ノードと照合します。同じ ready PR に push しました。",
  "verification": [
    "クリップの実行順を逆にし、修正前の CI と同じ順序不一致をローカルで再現しました。",
    "修正後は既定順と逆順の2ケースが通過しました。各ケースの実行時間は6.80秒と6.78秒でした。",
    "pre-commit の ruff と mypy が通過しました。",
    "全件テストはこの修正ターンでは未実施です。push 後の CI は呼出側 CLI に引き継ぎます。"
  ],
  "parent_request": null
}