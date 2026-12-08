## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 3768}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "6a8cd890c0c60e4678be76f014ebde77eff58f8b",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B1",
      "prs": [
        3768
      ],
      "title": "二本目のPRを一本目の検証証拠で最終受入できる",
      "detail": "一本目のPRを検証済みの状態でマージし、同じ子の二本目に成功した受領検証もPR本文の検証節もない状態で `review-request` を実行すると、子には一本目の検証証拠が残ります。二本目がblockerの自動修正を経てマージされると、`verify_completion` は最新ターンが修正ターンの場合に受入済みターンとの一致を免除し、保存済み証拠にある一本目だけを照合します。`acceptance-template` と `release --ended` は、二本目を最終受入の検証対象から外したまま機械照合を通せます。#3722 が要求する現行成果の検証根拠の確認が抜けます。二本目のE2Eには成功した検証があり、最終受入までは実行していません。静的根拠は `.agents/ops/review/merge_gate_impl.py:243`、`.agents/ops/parent/development.py:728` と同759行、`.agents/ops/parent/completion.py:445` です。",
      "related_prs": [
        3739
      ]
    },
    {
      "id": "B2",
      "prs": [
        3768
      ],
      "title": "手動ワーカーの起動直前に人間保留が付くと、案内どおりにレビューを続けられない",
      "detail": "自動修正の予約後、ランナー起動前に親・子・PRのいずれかへ `needs-human` が付くと、起動は拒否されます。応答はラベル解除後のレビュー続行を案内しますが、手動ワーカーの台帳には実行ディレクトリのない `reserved` の修正が最新ターンとして残ります。解除後の `merge-continue` は `progression_workers.refresh` から `runner_ended` を呼び、存在しないランナー記録の検証で失敗します。`worker-diagnostics` も同じ予約を見て `runtime_unconfirmed` を返すため、直前に実行したターンへ戻るIDを得られません。既存テスト `test_repair_workers.py:318` は未起動と `reserved` の残存を確認しており、ラベル解除後の続行は検証していません。静的根拠は `.agents/ops/parent/repair_admission.py:35`、`.agents/ops/parent/manual_workers.py:1808` と同2088行、`.agents/ops/review/progression_workers.py:153`、`.agents/ops/parent/review_handoff.py:63` です。"
    },
    {
      "id": "B3",
      "prs": [
        3768
      ],
      "title": "dispatcherでは予約後の台帳競合で修正直送が親待ちになる",
      "detail": "dispatcherが修正を予約した後、起動判定や起動直前のGitHub照会中に `receive-worker` が同じ親の台帳を更新すると、`RegistryConflict` が発生します。dispatcherは予約を起動前取消として保存し、レビュー側の `recover_repair` はその取消を `needs_parent` として扱います。競合が一度で解消しても、指摘は作成セッションへ届かず、同じ修正IDで再試行する経路にも入りません。READMEが示す修正直送の再試行は、提出済みの並行テストでは手動ワーカーの経路で検証されています。静的根拠は `.agents/ops/dispatcher/supervisor.py:827` と同895行、`.agents/ops/review/progression_backend.py:540`、`.agents/ops/review/README.md:81`、`tests/e2e/agents_ops/test_progression_repairs.py:250` です。"
    }
  ],
  "wait_result": {
    "kind": "local",
    "jobs": [
      {
        "job_id": "20261207T140138Z_844162dff06d_issue-3761-review-blockers-prepush",
        "name": "issue-3761-review-blockers-prepush",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 91.569,
        "log": "[local path]",
        "log_excerpt": "tests/e2e/agents_ops/test_agents_docs.py ............................... [ 15%]\n........................................................................ [ 52%]\n.......................                                                  [ 64%]\ntests/e2e/development/test_architecture_boundaries.py ....               [ 66%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 67%]\ntests/e2e/development/test_license_documents.py ........................ [ 79%]\n.......                                                                  [ 83%]\ntests/e2e/development/test_readme_layout.py ............................ [ 97%]\n.....                                                                    [100%]\n\n======================== 195 passed in 87.83s (0:01:27) ========================\nPre-push pytest exited 0 in 91.39s"
      },
      {
        "job_id": "20261207T140138Z_01211bea3f39_issue-3761-review-blockers-regression",
        "name": "issue-3761-review-blockers-regression",
        "state": "failed",
        "exit_code": 1,
        "duration_seconds": 126.54,
        "log": "[local path]",
        "log_excerpt": "[gw2] [ 33%] PASSED tests/e2e/agents_ops/test_progression_repairs.py::test_live_adapter_concludes_a_repair_turn_that_did_not_complete[runtime_failed] \n[gw0] [ 77%] FAILED tests/e2e/agents_ops/test_parent_delegation.py::test_delegate_resumes_creating_session_after_automatic_blocker_repair \ntests/e2e/agents_ops/test_dispatcher_supervisor.py::test_reservation_starts_once_across_a_handover_during_scope_registration[failed] \n[gw2] [ 89%] PASSED tests/e2e/agents_ops/test_dispatcher_supervisor.py::test_reservation_starts_once_across_a_handover_during_scope_registration[failed] \n=================================== FAILURES ===================================\n        failure = json.loads(rejected.stdout)\n        assert \"no longer the latest turn\" in failure[\"reason\"]\n        (action,) = failure[\"next_actions\"]\nE           AssertionError: parent-session: acceptance snapshot is not an explicit checklist\ntests/e2e/agents_ops/test_parent_session.py:625: AssertionError\nFAILED tests/e2e/agents_ops/test_parent_delegation.py::test_delegate_resumes_creating_session_after_automatic_blocker_repair - AssertionError: parent-session: acceptance snapshot is not an explicit checklist\n=================== 1 failed, 56 passed in 123.42s (0:02:03) ==================="
      }
    ]
  }
}