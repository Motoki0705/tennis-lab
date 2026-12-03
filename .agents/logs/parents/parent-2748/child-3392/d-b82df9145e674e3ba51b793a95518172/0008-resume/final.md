{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 3434,
  "outcome": "repaired",
  "head_sha": "d64e79901df93bf0f1504989fb834fac4d0b43eb",
  "summary": "Auto の outcome GT 拒否メッセージを従来の表記に戻し、系列4表を外部キーと所有チームのインデックスの検査対象に加えました。PostgreSQL が一意制約に作成するインデックスも検査し、同じ ready PR に push しました。",
  "verification": [
    "CI の失敗2件をローカルで修正前に再現しました。",
    "スキーマ、Auto、系列の対象テスト39件が21.64秒で通過しました。",
    "pre-commit の ruff と mypy が通過しました。",
    "全件テストと明治 V6 の再生成はこの修正ターンでは未実施です。push 後の CI 結果は呼出側 CLI に引き継ぎます。"
  ],
  "parent_request": null
}