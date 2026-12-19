[PR #4804](https://github.com/Motoki0705/tennis-lab/pull/4804) を ready で作成しました。**CI の結果待ちです。**

| 検証 | 結果 |
|---|---|
| 保存記録と API の照合 | 両モード各3,412セル一致 |
| 日本語説明の網羅 | 実データの54規則・9出所すべて登録済み |
| browser-auth | 両モード各14件合格 |
| Python / フロント単体 | 166件 / 189件合格 |
| push 前検査 | 289件合格、302.48秒 |

専用DBは削除済みです。動画再生には合成動画を使用しました。本番への接続、マージは行っていません。

[CI](https://github.com/Motoki0705/tennis-lab/actions/runs/50512539403) と [Tennis Web](https://github.com/Motoki0705/tennis-lab/actions/runs/50512536447) の完了結果を受け取り、同じHEADでの合否を確認します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261219T164231Z_4e58823018ff_tl4781-ci-results"]},"pr":4804,"head":"2e5da2b892e1f8bd50c8dfece20e165d4f3c27c5","verification":[{"status":"passed","summary":"reviewed_sequence両モード各3412セルの保存記録・API一致。54規則と9出所の日本語登録漏れなし。browser-auth各14件合格。専用DB削除確認済み"},{"status":"passed","summary":"Python 166件、フロント189件、lint、型チェック、招待制ビルド、pre-commit、prepush 289件合格"},{"status":"not_run","summary":"GitHub ActionsのCIとTennis Webは起動済み。完了結果の確認待ち"}]}