{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 3631,
  "outcome": "needs_parent",
  "head_sha": "3fa4f5ebfa448f342c95963203292d66550c77a9",
  "summary": "レビュー進行に保存された base は main ですが、#3631 の現在の base は指定された取り込み順に従い #3632 の codex/parent-3538-issue-3610-primary です。この不一致が停止理由です。",
  "verification": [
    "ローカルと GitHub の HEAD が一致し、#3631 は競合なし。#3626 はマージ済みで、#3632 は open です。",
    "現HEADの Python（run 47530696501）と frontend（run 47530696507）は成功済みです。",
    "コード差分がないため、ローカルテスト、pre-commit、prepush の再実行、コミット、push は未実施です。"
  ],
  "parent_request": "#3632 のマージ後に #3631 の base を main に切り替え、比較差分を確認してください。進行 run parent-3538-69c1ce92c9514b27a5067ce0b382cdfa が parent_wait に入ったら、同じ run を merge-rebind して再開してください。"
}