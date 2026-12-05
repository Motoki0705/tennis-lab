{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 3570,
  "outcome": "repaired",
  "head_sha": "bb26654789cb083dbd26e96cb20ddb85c442118d",
  "summary": "`.gitignore` の競合を解消し、Web フロントエンド用の例外を取り込んで旧互換表の例外を削除しました。検証結果を PR 本文に追記し、同じブランチに push しました。",
  "verification": [
    "現行 FP32 の保存・load・公開マーカー再利用、旧スキーマと旧マーカーの拒否、公開 V6 の読込、共有 memory の引用検査を含む8件が成功しました（24.97秒）。",
    "Git の無視規則を確認し、Web フロントエンド用の5パスが追跡可能で、廃止した互換表は無視されることを確認しました。",
    "pre-commit の Ruff と mypy が通過し、push 直前に確認した main との競合は0件でした。",
    "prepush 440件の成功は競合解消前の HEAD で確認しました。新 HEAD では対象を絞った回帰検証を実施しました。"
  ],
  "parent_request": null
}