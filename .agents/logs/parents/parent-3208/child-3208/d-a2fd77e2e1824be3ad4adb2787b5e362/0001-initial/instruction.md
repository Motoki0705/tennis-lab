# #3208 期限削除で終了済みrunへのstopを送らない

Issue #3208 の本文（原因・影響・Acceptance checklist）を読んでから着手する。対象は `.agents/ops/worktree_cleanup/lifecycle.py` の `Stopper.stop_run()` と、そのe2eテスト・README。

## 親が確認した原因

- `Stopper.stop_run()` は、最初に必ず `runtime.inspect(directory, stop=True)`（共通ランナーの `stop`）を呼ぶ。
- 共通ランナーの `stop` は `runner_lost` のrunを `stop_lost_runner()` に渡す。sessionの `latest_run` がそのrunでなければ `ValueError("stop recovery requires the latest session run")` で終了2を返す（session復旧の安全策で、これは変えない）。
- 実機の3件のrunは `result=failed`、`exit_code=143`、`turn_end_reason=stopped`、`cleanup_complete=true`（supervisorの回収確認あり）で、`status` ではrunner・agent・groupがすべて `false`。同じsessionの最新runは `completed`。`status` だけなら `Runtime.ended()` を満たすのに、先に `stop` を呼ぶので失敗する。

## 作業範囲

1. `stop_run()` は先に読み取り専用の `status`（`runtime.inspect(directory)`）で照合し、`runtime.ended()` が真なら `stop` を送らずに停止済みとして扱う。`check_contract` の照合は従来どおり行う。終了済みでなければ従来どおり `stop` を呼び、終了の確認を待つ。期限削除の他の停止経路（`stop_moved`・`finish_legacy`・dry-runの `preflight` など）にも、終了済みrunへ `stop` を送る経路がないか確認し、同じ問題があれば同じ方針で直す。
2. 回帰テスト（既存のfake runner・fixtureを再利用する）:
   - `status` が終了済み（`result=failed`、`cleanup_complete=true`、全生存 `false`）を返し、`stop` が終了2になるrunが関係する期限切れworktreeを、期限削除で削除できる。`stop` が呼ばれないことも確認する。修正前のコードでこのテストが失敗することを確認し、その事実をPRに書く。
   - `status` が未終了を返すrunでは `stop` が呼ばれ、`stop` が失敗すればworktreeが削除されず、結果がエラーになる。
3. README（`.agents/ops/worktree_cleanup/README.md` の「停止と再実行」）に、終了・回収を `status` で確認できたrunには `stop` を送らないことを、既存の記述と重複しない最小限の文で追記する。

## 範囲外（行わないこと）

- 共通ランナー（`.agents/ops/lib/agent_exec.sh`・`agent_runtime_impl.py`）と `dispatcher/runtime.py` の契約の変更。
- 実機のstate・runner記録の変更、`tl worktree-cleanup` / `spin worktrees` / `agent_exec.sh stop` の実機実行、systemd unitの操作。実機での確認はmerge後に親が日次実行で行う。
- 336時間で強制削除する方針・免除条件の変更。

## 検証と受け渡し

- `.venv/bin/python -m pytest -n 4 tests/e2e/agents_ops/test_worktree_cleanup.py tests/e2e/agents_ops/test_worktree_generation_races.py tests/e2e/agents_ops/test_worktree_identity_migration.py tests/e2e/agents_ops/test_worktree_reference_gate.py tests/e2e/agents_ops/test_ops_control.py tests/e2e/agents_ops/test_cleanup.py` を通す（1分以上かかる場合は共通指示のローカルjobで起動して宣言する）。
- pre-commit を通してcommitし、共通指示の規約テスト（`scripts.ci_metrics.prepush`）を実行してからpushする。
- ready PRを日本語の本文で作成し、`Closes #3208` を書く。ただしAcceptance checklistの3項目目（実機の3件の削除）はmerge後に親が日次実行で確認するため、PRでは「merge後に親が確認」と明記する。
- ready PRの番号・完全なHEAD・規約テストを含む検証結果（テスト件数・所要）を報告して、PR CI完了前に `state: "done"` を返す。
