#3507 のmajor 3件を修正し、`a589715ceed092ced351d9c32904cc824be61578` にコミットしました。 [PR #3507](https://github.com/Motoki0705/tennis-lab/pull/3507)

- コメント取得・本文更新・終了通知が失敗しても、期限切れIssueのcloseを試みます。再実行で終了通知が重複しないことを確認しました。
- 正規Issueの壊れた期間マーカーを `problems` に出し、期間が確定済みのIssueは閉じます。現在期間の作成・追加・共感は、一意性を確認できるまで保留します。
- コメントの投稿試行をPOST前に保存します。応答を失った場合は、認証アカウントのコメントを照合できるまで、当該Issueへの書き込みを保留します。

回帰8件を追加し、影響範囲のpytest 178件とpre-commitが通過しました。実リポジトリのdry-runは作成予定1件、終了対象0件でした。規約テストの成功確認後、同じPRへpushして受入表と実行証拠を更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T105347Z_7fbf86364aee_prepush"]}}