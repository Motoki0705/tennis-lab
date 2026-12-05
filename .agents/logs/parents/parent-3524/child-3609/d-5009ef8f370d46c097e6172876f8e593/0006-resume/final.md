{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 3620,
  "outcome": "repaired",
  "head_sha": "1392e1a6f66b9000142a85c4d1bf4ccde0344aae",
  "summary": "アトミック公開で一時ディレクトリが移動した際も、リソース計測が残りのディレクトリを走査するよう修正しました。同じブランチへ push し、PR #3620 に実行証拠を追記しました。",
  "verification": [
    "走査直前にディレクトリを移動させ、修正前に CI と同じ FileNotFoundError を再現しました。修正後は残りの集計と入出力エラーの伝播を確認しました。",
    "リソース計測・記録の単体31件と、CI で失敗した公開テストの rule ケース1件が成功しました。",
    "pre-commit の Ruff・mypy と git diff --check が成功しました。",
    "prepush は選択内容を確認しました。規約テストの実行と新 HEAD の CI 全件照合は未実施です。"
  ],
  "parent_request": null
}