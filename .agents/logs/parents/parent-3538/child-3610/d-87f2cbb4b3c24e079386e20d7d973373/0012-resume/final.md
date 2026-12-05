{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 3632,
  "outcome": "needs_parent",
  "head_sha": "bfa8052ef29925e0d74208d40dd231c3f4cb8162",
  "summary": "レビュー進行に #3626 の旧ベース `codex/parent-3538-issue-3590-primary` が保存されています。GitHub 上の PR #3632 のベースは `main` で、この差により進行ゲートが停止しています。",
  "verification": [
    "PR は open・ready・mergeable です。ローカルとリモートの HEAD は報告値に一致し、CI チェック17件すべてが成功しています。",
    "保存済みの対象と現行 PR を使って `PR branch or base changed` を再現しました。メモリ上のコピーでベースを `main` にすると、同じゲートを通過しました。",
    "最新の `origin/main` との競合がないことを確認しました。このターンでコード変更、pre-commit、commit、push は実施していません。"
  ],
  "parent_request": "run `parent-3538-fa6df1f859cb40a1a4f3257cdc82c30e` が parent_wait に移ったら、現 HEAD と `main` を `review-preflight` で照合し、同じ run を `merge-rebind` してください。正式レビューの引き継ぎ可否を確認したうえで `merge-continue` をお願いします。"
}