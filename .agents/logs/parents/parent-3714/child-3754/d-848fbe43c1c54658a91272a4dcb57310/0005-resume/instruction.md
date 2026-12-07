## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 3769}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "5072f68b72c3d53cbe625363638ad344c6123dbf",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B1",
      "prs": [
        3769
      ],
      "title": "既存の固定方針で一回限りの test 採点ができなくなる",
      "detail": "main に保存された #3737 の reviewed_sequence 方針には台帳 SHA-256 `83c20a84…` が固定されています。同じ方針と明治V6入力で #3769 が生成した台帳は、#3770 の比較 JSON で `a46ef5b9…` でした。`facts/audit_cli.py:228–249` が新しい台帳のハッシュを渡し、`facts/test_scoring.py:33–40` が方針の入力ピンと完全一致しないため、初回の `facts audit --policy … --score-test …` が採点予約前に失敗します。両ハッシュをコミット済み成果物から照合しました。PostgreSQL テストは同じコードで方針を導出してから採点するため、この更新時の失敗を検出しません。",
      "related_prs": [
        3749
      ]
    },
    {
      "id": "B2",
      "prs": [
        3769
      ],
      "title": "未採用の位置サンプル群が、有効な4人分の設問を消す",
      "detail": "同じ接触に異なる `input_sha256` の位置計算が保存され、片方は4人とも確定、もう片方は4スロットの行があるものの1人のゾーンが保留の状態を考えます。DB は入力ハッシュごとの保存を許し、`analytics/export.py:269` は両方を取得します。`db_qa/questions.py:347–369` は教師読み出しを適用する前に生のスロット数で両方を完全と数え、`position_input_ambiguous` で設問を落とします。教師読み出し上は成立する組が一つに決まっており、未採用の行を追加しただけで `net_zone_player_count` が消えます。種類別テストは単一の入力ハッシュしか作らないため、このケースを検出しません。"
    },
    {
      "id": "B3",
      "prs": [
        3769
      ],
      "title": "隣接する観測区間を欠測と判定して打数設問を落とす",
      "detail": "観測範囲が `[0, 100)` と `[100, 360)`、確定した開始サーブがフレーム60、最後の打球が180の場合、ラリーの121フレームはすべて観測されています。隣接区間は `analytics/events.py:106–114` が許容し、Auto 入力の `analytics/ingest/auto.py:199–206` はそのまま保存します。`db_qa/questions.py:661–666` は一つの区間に全体が収まる場合だけ通すため、同じ観測範囲を二つの区間で保存すると `rally_coverage_gap` で設問が消えます。読み取り専用の計算で、全121フレームが区間の和集合に含まれ、現行条件が偽になることを確認しました。既存テストは実際に間が空く場合を検証しています。"
    },
    {
      "id": "B4",
      "prs": [
        3769
      ],
      "title": "QA の参照集計が、共有した出典を照合せず同一出典に分類する",
      "detail": "#3770 の `knowledge/runs/run-i3754-meiji-v6-ledger-qa/compare.py:235–256` は、監査が独立とした系列由来のサーブ結果でも、参照の根拠が `returned_after_bounce` だけなら同一出典に変えます。参照が返球を使い、採用した系列結果がその返球を根拠にしていない場合も、根拠イベント ID を照合せず分母から外します。着弾でも `returned_in` などを出典名だけで除きます。`facts/references.py:557–602,604–662` は、V4 の返球を共有する場合に、対応するイベントと根拠を照合して出典関係を決めます。提出済み CSV の86問の答えは一致していますが、この実装では同一出典と独立参照の件数が監査と同じ定義であることを示せません。",
      "related_prs": [
        3770
      ]
    },
    {
      "id": "B5",
      "prs": [
        3769
      ],
      "title": "コート側が未確定の注釈を独立した正解として採点する",
      "detail": "`analytics/ingest/store.py:208–213` はコート側の欠測を `0` として保存し、`facts/spatial.py:22–33` は `0` を側が未確定の観測として扱います。一方、`facts/references.py:497–519` は `None` だけを除くため、Auto の確定した側 `1` が、コート側 `0` の確実な接触注釈に位置合わせされた場合、独立参照 `0` が作られます。`facts/audit.py:91–109` はこれを誤確定に数え、監査の正解率を変えます。追加された PostgreSQL テストの欠測値は `None` のため、標準取り込みで保存される `0` を検出しません。"
    }
  ],
  "wait_result": {
    "kind": "local",
    "jobs": [
      {
        "job_id": "20261207T135352Z_36d201617e6c_issue-3754-review-regression",
        "name": "issue-3754-review-regression",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 169.019,
        "log": "[local path]",
        "log_excerpt": "19.87s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_statistics_cli_replays_counts_and_retraces_source_frames\n17.39s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_geometry_reference_generation_persists_and_reads_s4_row_ids\n10.81s call     tests/integration/tennis_scene/analytics/test_postgres.py::test_cli_query_and_scoped_exports_agree_with_the_persisted_rows\n9.83s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_auto_cli_accepts_unmodified_pipeline_sidecars_without_gt\n8.84s call     tests/integration/tasks/event_vlm/test_web_campaign.py::test_blind_review_is_retryable_and_publishes_with_pts\n8.39s call     tests/integration/tasks/event_vlm/test_web_campaign.py::test_stopped_publication_checks_saved_review_and_isolates_test\n8.14s call     tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_rebuilt_auto_link_uses_public_analytics_pipeline\n7.19s call     tests/unit/tennis_scene/analytics/point_outcome/sequence/test_baseline.py::test_joint_reference_changes_only_scoring_and_development_omits_test\n7.13s call     tests/unit/tennis_scene/analytics/point_outcome/sequence/test_degradation.py::test_eligibility_draw_and_both_methods_finish_before_reference_read\n6.62s call     tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_hybrid_pins_detached_auto_links_for_native_annotated_release\n=========== 1212 passed, 25 skipped, 9 warnings in 154.60s (0:02:34) ===========\nregression elapsed 158.99 s"
      },
      {
        "job_id": "20261207T135352Z_8c6d8cbe265e_issue-3754-review-prepush",
        "name": "issue-3754-review-prepush",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 269.583,
        "log": "[local path]",
        "log_excerpt": "..............................                                           [ 60%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 289 passed in 264.91s (0:04:24) ========================\nPre-push pytest exited 0 in 269.42s"
      }
    ]
  }
}