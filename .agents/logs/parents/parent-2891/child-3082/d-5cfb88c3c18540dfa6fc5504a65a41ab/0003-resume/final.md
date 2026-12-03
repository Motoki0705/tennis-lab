{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 3094,
  "outcome": "repaired",
  "head_sha": "0db2b43dd9e98a42cfdcb1184cb4ab53d2374e6f",
  "summary": "state_contract.check() が検査済みパスの一覧を返す契約を復元し、verifier は移行要否も返す入口を使うようにした。同じ ready PR に検証結果を追記し、修正を push した。",
  "verification": [
    "CI と同じ WAL テストの失敗を修正前に再現した。修正後は既存の期待値を保ったまま runtime context の unit 23件が通過した。",
    "v6→v7 の自動切替と、検査後に作成された DB の移行を含む runtime E2E 10件が通過した。",
    "push 前規約テスト211件が64.07秒で通過した。コミット時の pre-commit は対象外ファイルのためスキップされ、変更した2ファイルには Ruff と mypy を直接実行して成功した。",
    "修正 HEAD での PR CI 完了確認と退避済み v6 実 DB コピーでの再検証は未実施。"
  ],
  "parent_request": null
}