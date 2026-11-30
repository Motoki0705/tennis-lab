# C6（#2933）の続き: 全体 pytest と PR CI の失敗を直す

## 状況
- 前のターンで投入した local job（registry-profile-pytest）は、終了コード1で終わった。結果は 47 failed、7189 passed、22 errors で、maxfail で途中で止まっている。ログは `[local path]` にある。
- 自動の再開は `git merge-base failed` で拒否された。C1（PR #2946）の HEAD が、レビューの修正と main の取込みで ac633d030 に進んでいたためである。
- 担当親が、origin/claude/2903-c1-profiling（ac633d030e1d3bc1e3d6d757626c38bf6a394efd）をこの branch に merge し、push した。新しい HEAD は 783753c2b である。
  - 衝突は3件あった。`lib/checkout_lock.py` と `tests/support/agents_ops/checkout_cli.py` は C1 の版を採った。C1 の版には、C3 の launcher と C4 の passthrough がすでに入っている。`test_parent_storage_split.py` は、コメント1行の違いだった。
  - 担当親の手元で、registry の契約試験、`test_parent_storage_split`、C1 の metrics の単体・結合・profile 試験、`test_parent_entry_forwarding` を実行し、204 passed だった。
  - 作業の前に `git pull --ff-only` などで、この HEAD に合わせること。
- C1 は、まもなく main に merge される。その後は origin/main を取り込むこと。

## 直すもの
1. 手元の全体 pytest で失敗したもの。一覧は下にある。多いのは `test_worker_followup.py`（19件）、`test_checkout_registry_order.py`（13件、収集時の error）、`test_merge_gate_service.py`（4件）。
   - `tests/unit/tennis_scene/analytics` と `tests/integration/tennis_scene/analytics` の失敗は、共有 `.venv` に `sqlalchemy` が無いためである。この PR とは関係ないので、扱わなくてよい。
2. PR #2951 の CI（run 46324759054）の84件。主な失敗:
   - `parent.registry_native.RegistryStateError: invalid ownership index entry or parent-session data types`（22件）
   - `ValueError: parent records require an active registry view`（14件）
   - dispatcher の `init` が exit 2（13件）
   - decision-log と worker-log の公開が未完了（各16件）
   - 一覧は `gh run view 46324759054 --log-failed` で見られる。
3. 原因が契約の違い（Python 版が許していた形を Rust 版が拒否するなど）であれば、Python 版の挙動を正として揃える。揃えたことを、registry の契約試験に足す。
4. 直した後に、agents_ops の全体 pytest を、maxfail なしで `parent.local_jobs` から実行する。最後まで実行すること。

## 計測について
- 担当親が、2026-11-30 10:02:07〜10:02:09 JST に、共有 `.venv` の ops の依存だけを `uv.lock` の版へ更新した。click、fastapi、markdown-it-py、opentelemetry-api、pillow、pydantic、pydantic-core、typing-extensions、typing-inspection、uvicorn、spin の11件で、torch などは変えていない。
  - 親CLIと `tests/benchmarks/agents_ops` は、これらを import しない。
- C1 は Baseline を測り直した（c5・50ms・warm の CPU p95）:
  - register 7.52 s、delegate 15.29 s、review-request 10.76 s
  - registry の割合: 書込み系 90〜93%
  - knowledge: `knowledge/nodes/parent_cli/000001-run-i2931-parent-cli-profile-baseline.md`
- C6 の比較は、Baseline の版（C1 が merge された main）と C6 の版を、同じ時間帯・同じ `.venv` でまとめて測る。C1 の `parent_profile.py` の `--checkout`[local path]`--revision` を使う。
  - 前のターンで投入した c5・c1/c10 の計測が、まだ有効ならそれを使ってよい。その場合は、比較した版と時間帯を記録する。
- 計測は、テストがすべて通ってから行う。長い計測は local job で起動し、`waiting`（`kind: "local"`）で宣言して終える。

## ホストの状況
- `tl` と `tl-runtime` を導入済みである。世代 `000002-5f53923dc531` が active で、`doctor` は healthy。
- C6 の merge は C5（PR #2950、入口の切替）の後になる。C5 は checkout の経路を消す。
- ホストの runtime と systemd は変更しないこと。

## 返すもの
完全な HEAD、直した失敗の原因と対策、全体 pytest の結果、計測の状況。テストがすべて通ってから、PR を ready にする。正式レビューの依頼は担当親が行う。

## 手元の全体 pytest の失敗一覧
```
ERROR tests/e2e/agents_ops/test_checkout_registry_order.py::test_board_request_during_update_does_not_block_graceful_resident_stop
ERROR tests/e2e/agents_ops/test_checkout_registry_order.py::test_borrowed_checkout_requires_real_flock_and_lifecycle_command[exclusive-run]
ERROR tests/e2e/agents_ops/test_checkout_registry_order.py::test_borrowed_checkout_requires_real_flock_and_lifecycle_command[unlocked-descriptor]
ERROR tests/e2e/agents_ops/test_checkout_registry_order.py::test_maintenance_can_stop_a_running_worktree_runner_during_main_update
ERROR tests/e2e/agents_ops/test_checkout_registry_order.py::test_maintenance_lifecycle_under_registry_reuses_exclusive_lock_without_downgrade[status]
ERROR tests/e2e/agents_ops/test_checkout_registry_order.py::test_maintenance_lifecycle_under_registry_reuses_exclusive_lock_without_downgrade[stop]
ERROR tests/e2e/agents_ops/test_checkout_registry_order.py::test_resident_skips_cycle_when_source_is_updating_a_different_job_checkout
ERROR tests/e2e/agents_ops/test_checkout_registry_order.py::test_update_first_never_waits_for_a_registry_owner_waiting_for_checkout[api-consistent-snapshot]
ERROR tests/e2e/agents_ops/test_checkout_registry_order.py::test_update_first_never_waits_for_a_registry_owner_waiting_for_checkout[api-ownership]
ERROR tests/e2e/agents_ops/test_checkout_registry_order.py::test_update_first_never_waits_for_a_registry_owner_waiting_for_checkout[api-recover-judgement]
ERROR tests/e2e/agents_ops/test_checkout_registry_order.py::test_update_first_never_waits_for_a_registry_owner_waiting_for_checkout[api-shutdown]
ERROR tests/e2e/agents_ops/test_checkout_registry_order.py::test_update_first_never_waits_for_a_registry_owner_waiting_for_checkout[cli-recover-judgement]
ERROR tests/e2e/agents_ops/test_checkout_registry_order.py::test_update_first_never_waits_for_a_registry_owner_waiting_for_checkout[cli-shutdown]
ERROR tests/integration/tennis_scene/analytics
ERROR tests/unit/tennis_scene/analytics/point_outcome/test_ground_truth.py
ERROR tests/unit/tennis_scene/analytics/test_export.py
ERROR tests/unit/tennis_scene/analytics/test_identity_anchors.py
ERROR tests/unit/tennis_scene/analytics/test_ingest.py
ERROR tests/unit/tennis_scene/analytics/test_schema.py
FAILED tests/e2e/agents_ops/test_dispatcher_supervisor.py::test_unknown_judgement_result_versions_cannot_reserve[1]
FAILED tests/e2e/agents_ops/test_knowledge_merge.py::test_knowledge_registration_requires_verified_current_execution_evidence[skip-bundled run scripts require execution evidence]
FAILED tests/e2e/agents_ops/test_merge_gate_service.py::test_git_sync_during_merge_wait_preserves_controller_and_waiter_can_rejoin
FAILED tests/e2e/agents_ops/test_merge_gate_service.py::test_service_requires_auto_merge_opt_in_from_its_caller
FAILED tests/e2e/agents_ops/test_merge_gate_service.py::test_start_failure_is_visible_and_continue_launches_a_fresh_checkout[dirty]
FAILED tests/e2e/agents_ops/test_merge_gate_service.py::test_start_failure_is_visible_and_continue_launches_a_fresh_checkout[restore]
FAILED tests/e2e/agents_ops/test_parent_self_managed.py::test_labelled_self_worker_continues_and_split_cancels_new_turn
FAILED tests/e2e/agents_ops/test_parent_self_work.py::test_ended_reparented_child_keeps_history_without_blocking_its_sibling
FAILED tests/e2e/agents_ops/test_runtime_generation.py::test_verifier_exit_contract[state-3-state_incompatible]
FAILED tests/e2e/agents_ops/test_worker_followup.py::test_auto_resume_records_admission_refusal_for_parent
FAILED tests/e2e/agents_ops/test_worker_followup.py::test_auto_resume_retries_after_another_worker_releases_the_only_slot
FAILED tests/e2e/agents_ops/test_worker_followup.py::test_ci_rejects_stale_head_and_shares_the_review_lease
FAILED tests/e2e/agents_ops/test_worker_followup.py::test_ci_resumes_on_pr_conflict_and_finishes_after_new_head_passes
FAILED tests/e2e/agents_ops/test_worker_followup.py::test_ci_resumes_only_for_failure_or_follow_on_work[failure-False]
FAILED tests/e2e/agents_ops/test_worker_followup.py::test_ci_resumes_only_for_failure_or_follow_on_work[success-False]
FAILED tests/e2e/agents_ops/test_worker_followup.py::test_ci_resumes_only_for_failure_or_follow_on_work[success-True]
FAILED tests/e2e/agents_ops/test_worker_followup.py::test_git_sync_runs_during_native_wait_worker_and_queue_completion_is_received
FAILED tests/e2e/agents_ops/test_worker_followup.py::test_local_jobs_survive_worker_exit_and_resume_same_worker_once
FAILED tests/e2e/agents_ops/test_worker_followup.py::test_local_missing_completion_is_returned_by_wait_worker
FAILED tests/e2e/agents_ops/test_worker_followup.py::test_local_rejects_unknown_job_instead_of_waiting_forever
FAILED tests/e2e/agents_ops/test_worker_followup.py::test_queue_deduplicates_events_and_stops_at_the_resume_limit[False-11-automatic_resume_limit]
FAILED tests/e2e/agents_ops/test_worker_followup.py::test_queue_deduplicates_events_and_stops_at_the_resume_limit[True-2-event_already_consumed]
FAILED tests/e2e/agents_ops/test_worker_followup.py::test_queue_missing_completion_is_returned_by_wait_worker
FAILED tests/e2e/agents_ops/test_worker_followup.py::test_queue_monitor_pins_main_code_without_holding_checkout_lock
FAILED tests/e2e/agents_ops/test_worker_followup.py::test_queue_rejects_unknown_job_instead_of_waiting_forever
FAILED tests/e2e/agents_ops/test_worker_followup.py::test_queue_waits_for_every_job_and_duplicate_controller_cannot_resume
FAILED tests/e2e/agents_ops/test_worker_followup.py::test_run_worker_rejects_invalid_declaration[\u5831\u544a\u672c\u6587\n\nPARENT_RESULT {"schema_version": 1, "state": "waiting", "wait": {"kind": "unknown", "job_ids": ["100_1_a.job"]}}]
FAILED tests/e2e/agents_ops/test_worker_followup.py::test_run_worker_rejects_invalid_declaration[\u6210\u679c\u306e\u307f]
FAILED tests/e2e/agents_ops/test_worktree_checkout_job.py::test_deletion_defers_update_and_preserves_resume_and_operator_off[False]
FAILED tests/e2e/agents_ops/test_worktree_checkout_job.py::test_deletion_defers_update_and_preserves_resume_and_operator_off[True]
```
