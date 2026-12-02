{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 3205,
  "outcome": "repaired",
  "head_sha": "c58a0f10a51c465c5a335aa4e3e184773064291f",
  "summary": "完了再開テストの共通 fixture に自律親の役割を明示した。受理済みの自律親は、担当世代が進んだ後も、同じ root ID と予約時の認可を照合して再開できるようにした。初回受理では現在の担当世代との一致を引き続き要求する。同じブランチへ push し、PR #3205 の実行証拠を更新した。",
  "verification": [
    "CI ログで21件すべてが owner_mode の指定漏れによるセットアップエラーであることを確認した。fixture 修正だけでは既存の世代変更後の再開テストが失敗し、本体の修正後に成功した。",
    "CI で失敗した21件と dispatcher の関連12件がすべて成功した（120.93秒）。registry 契約38件（1.00秒）と再開・旧形式の担当情報に関する追加確認6件（5.77秒）も成功した。",
    "pre-commit の Ruff・mypy と git diff --check が成功した。コミット後の prepush 規約テストは120件成功した（実行計測59.73秒、終了コード0）。",
    "新 HEAD の PR CI 結果は未確認。"
  ],
  "parent_request": null
}