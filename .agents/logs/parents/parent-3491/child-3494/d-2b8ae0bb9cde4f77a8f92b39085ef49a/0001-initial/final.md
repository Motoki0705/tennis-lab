#3494 の第1段階を `codex/parent-3491-issue-3494-primary` にコミットしました。HEAD は `a4f53f9cfc1ddf3a0669880787bd82f9f5465899` です。

- 初回サーブチームを A に固定し、開始エンドを観測できない場合は理由付きで保留します。終端モードの明示、M1〜M4 の評価と採否比較、事前登録による test 採点ガードを実装しました。
- C18 の固定予測を再採点し、得点後の単一解 5/69、勝者エンド 46/69、終了原因 35/62、ゲーム終了 8/9 を再現しました。
- C23 の劣化入力12条件は保存済みの編集と一致しました。関連 pytest は PostgreSQL を含む93件が成功し、pre-commit の ruff と mypy も通過しました。

push 前の規約テストは独立ジョブに切り替えました。成功を確認した継続ターンで push し、`Closes #3494` を含む draft PR を作成します。第2段階には人手確認済みの終了原因参照と #3490 のマージが必要です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T094343Z_8dcfea8af09c_issue3494-prepush"]}}