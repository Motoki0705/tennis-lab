{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 2798,
  "outcome": "needs_parent",
  "head_sha": "693e9294ddc3d100058f2f827d208dffd29bb43a",
  "summary": "正式レビューの進行記録が、先行 PR #2791 の統合前のベース `codex/parent-2756-issue-2782-primary` を保持しています。GitHub 上の PR #2798 は承認済みの切替先 `main` を向いており、このベース名の差でゲートが停止しています。",
  "verification": [
    "GitHub API で PR #2798 が open・ready・mergeable であることを確認しました。ローカルとリモートの HEAD は報告値に一致し、作業ツリーは clean です。",
    "実際の PR データと保存済みの対象情報を進行ゲートに渡し、`PR branch or base changed` を再現しました。対象情報のコピーでベース名だけを `main` にすると、同じゲートの形状検査を通過しました。",
    "コード変更、pre-commit、commit、push、CI 待機は未実施です。"
  ],
  "parent_request": "旧ベースを保持する run `parent-2756-83bd38fd0caf47cabfa51991a2ed5459` の扱いと既存レビューの引継ぎ可否を判断し、PR #2798 の現行 HEAD と `main` を対象に進行を再設定してください。通常の `merge-continue` は保存済みベースを維持し、`review-request` の再送は既存 run を返すため、進行側での復旧が必要です。"
}