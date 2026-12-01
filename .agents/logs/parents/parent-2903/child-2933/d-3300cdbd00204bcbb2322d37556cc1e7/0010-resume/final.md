C7 を含む `origin/main` の `649c272eec08aaf9bde5d306f3dccca642e5d56c` を取り込みました。衝突は0件です。修正 HEAD は `95a5aa40e61a450072229b42773f521547beda92` です。

世代検査は `registry.lock` の共有取得を最大30秒待ちます。時間切れは終了75・`registry_lock_busy` となり、新しい Supervisor は準備済みの同じ候補を次の通常更新で再検査します。旧 Supervisor では終了75が `update_failed` となり、次の周期に候補を準備し直します。

回帰試験 `test_verifier_registry_lock_contention` の2ケースと、Rust の `registry_lock_busy_retries_the_same_candidate_on_the_next_update` が通過しました。関連 pytest は65件、Rust は27件が成功し、fmt・Clippy・pre-commit も通過しました。

一時 runtime での実際の30秒待ち、次回更新での候補再利用、`tl-registry` の配備と欠落時の失敗、および agents_ops 全体を検証するジョブを起動しました。結果を確認して同じ ready PR に push します。[実装 PR #2951](https://github.com/Motoki0705/tennis-lab/pull/2951)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261130T091355Z_0ab1d2164646_registry-lock-verification"]}}