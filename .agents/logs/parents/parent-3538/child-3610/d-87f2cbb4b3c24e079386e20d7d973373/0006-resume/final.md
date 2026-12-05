{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 3632,
  "outcome": "repaired",
  "head_sha": "43bfebeb06b3c24f53d5dd1f1943730ce6535226",
  "summary": "#3626 を取り込んだ main をマージして PR #3632 の競合を解消し、同じブランチへ push しました。新旧のベースに対する PR の実質差分が一致することを確認しました。",
  "verification": [
    "単体・API契約テスト130件、PostgreSQL・HTTP結合テスト3件、フロントエンドテスト23件と型検査が成功しました。",
    "pre-commit の Ruff・mypy と PR 差分の git diff --check が成功しました。Alembic 0012 が 0011 に続くことを確認しました。",
    "prepush の選択範囲は前回と同じでした。規約テスト290件と固定V6照合は直前のHEADで成功しており、今回のマージ後は再実行していません。push 後の CI 確認は親 CLI に引き渡しました。"
  ],
  "parent_request": null
}