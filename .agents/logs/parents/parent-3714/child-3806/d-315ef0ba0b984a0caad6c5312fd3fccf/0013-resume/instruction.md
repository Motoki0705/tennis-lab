## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 3826}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "8992a696b11d5741ac005a5f1cbef082c671b6b3",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B1",
      "prs": [
        3826
      ],
      "title": "直接観測が途切れた箇所の推定3Dで打球候補を削除する",
      "detail": "勝者が新たに決まった `clip_016` では、846フレームの利用可能な4視点がすべて推定座標で、845フレームも直接観測は1視点です。固定マニフェスト、シーン記述子、可視性配列のハッシュを照合して確認しました。外部座標の取り込みでは推定座標も三角測量に使い、`ball_3d_valid=true` になります（`pipeline/components/ball/annotation_triangulation.py:32`、`pipeline/imports/external_ball_update.py:474`）。このシーンに `ball_3d_estimated` はなく、`analytics/contact_refinement.py:121, :234, :364` は直接観測の有無を検査せずに846・853を統合し、候補を削除します（同 `:410`）。人手の勝者との一致は確認できていますが、欠測区間の推定座標を統合の裏付けに使う経路が実際に通っています。`test_contact_refinement.py:147` の欠測ケースは3D有効マスク自体を偽にするため、この経路を検出しません。",
      "related_prs": [
        3823
      ]
    },
    {
      "id": "B2",
      "prs": [
        3826
      ],
      "title": "統合した打点の時刻と位置が得点判定・S4・打者帰属で分かれる",
      "detail": "`clip_016` の統合打点は845.8099フレーム、位置は約 `(−5.171, −13.144, 0.685) m` です。固定シーンの846フレームの生座標は約 `(−5.167, −13.196, 0.724) m` でした。得点側は `point_outcome/inputs.py:295, :367` で補正位置と小数時刻を使いますが、打球側と打者の推定は丸めたフレーム周辺の生座標を読みます（同 `:274`、`ingest/auto_store.py:166`、`hitter.py:185`）。保存時刻は `846 / fps` になり、S4 には補正時刻を持たないイベントが渡り、整数フレームを中心に位置と時刻を再推定します（`ingest/auto_store.py:185, :213`、`analytics/geometry.py:440, :970`）。打点が選手の到達範囲やサービスコートの境界付近にあれば、同じイベントIDでも得点側と統計側で根拠が変わります。追加されたDBテストはこの統合イベントの時刻・位置・帰属の一致を検査していません。",
      "related_prs": [
        3815,
        3811
      ]
    },
    {
      "id": "B3",
      "prs": [
        3826
      ],
      "title": "候補の最近傍選手が同じという条件では近接した別々の打球を排除できない",
      "detail": "ダブルスで2人が続けて触れ、両候補の球位置で同じ選手が最近傍になる場合、`ball_events/rules.py:277` が付けるIDは同じになります。`analytics/contact_refinement.py:218` はこのIDを使って飛行時間の検査を省き、`:247` は両方の独立した境目を確認できた場合だけ統合を止めます。2打目の速度変化が水平6 m/s未満などで独立した境目を確認できず、1打目を境にした当てはめが許容残差に収まると、1打目の時点で到達できる選手が一人いるだけで2候補を削除できます（同 `:91, :134, :174, :262, :407`）。近接する別々の接触を保持する受入検証が必要です。`test_contact_refinement.py:166` の近接例は打球とバウンドの組み合わせで、打球どうしの統合分岐に入りません。"
    },
    {
      "id": "B4",
      "prs": [
        3826
      ],
      "title": "当てはめで確認できない区間の理由が得点判定まで届かない",
      "detail": "3Dの有効マスクが真でも、残差過大や前後の飛行の不一致で当てはめが不成立になる入力があります。`analytics/contact_refinement.py:78` は当てはめの失敗理由を捨て、`:423` は候補IDだけを `unconfirmed_refinement` に追記します。区間や理由は保存されず、元の候補の適格性とストリームのカバレッジもそのままです（同 `:448`）。`point_outcome/auto_point.py:466` は元の候補を得点判定へ渡し、`point_outcome/evidence.py:103, :224` は元の適格な接触とカバレッジで接続を判定します。したがって、3Dが連続していて当てはめだけが不成立の区間を、新しい補正の失敗を理由に保留できません。`test_contact_refinement.py:147` は候補の保持とID一覧を検査しますが、子issue #3806 が求める理由付きの未確認区間を検査していません。",
      "related_prs": [
        3815
      ]
    },
    {
      "id": "B5",
      "prs": [
        3826
      ],
      "title": "新旧producerの混在を取り込みと事実台帳の入口で拒否しない",
      "detail": "補正済みクリップと旧V3または明示的な再生クリップを同じ `AutoRelease` に入れると、`ingest/auto_store.py:286, :321, :373` は各版を記録してそのまま保存します。`input_policy.py:558` により統計の読み込みでは混在を拒否しますが、台帳の読み込みはその検査を経ずに事実を投影します（`facts/reader.py:78, :199, :268`）。QAのスナップショット生成も同じ台帳経路を使うため、統計では拒否されるスコープを厳格・教師の読み出しに使えます（`db_qa/snapshot.py:30`、`db_qa/__main__.py:140`）。`test_auto_postgres.py:789` は読み出し後に作った混在テーブルを `validate_inputs` に直接渡しており、混在取り込みの拒否や台帳側への流入は検査していません。",
      "related_prs": [
        3799
      ]
    },
    {
      "id": "B6",
      "prs": [
        3826
      ],
      "title": "子issueで指定された重複打球が補正後も残る",
      "detail": "#3806 が重複の具体例に挙げた `clip_008` の403・416フレームは、固定スナップショットでは両方とも適格な打球候補で、近傍の人手参照は416フレームの1件です。59.94 fpsで13フレーム離れており、`analytics/contact_refinement.py:238` の0.20秒上限を超えるため候補は残ります。提出された `merged-rackets.csv` の統合は `clip_016` と `clip_033` の2組だけで、`contacts.csv` の物理打球の重複候補は train 7件、val 1件でした。再現率・適合率の維持は再集計で確認できましたが、同じ接触の重複をなくす受入条件は満たしていません。",
      "related_prs": [
        3823
      ]
    }
  ],
  "wait_result": {
    "kind": "local",
    "jobs": [
      {
        "job_id": "20261207T205833Z_37e8d9f8affb_i3806-review-import-prepush",
        "name": "i3806-review-import-prepush",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 234.923,
        "log": "[local path]",
        "log_excerpt": "..............................                                           [ 61%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 63%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 78%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 296 passed in 230.27s (0:03:50) ========================\nPre-push pytest exited 0 in 234.74s"
      },
      {
        "job_id": "20261207T205833Z_a97a3b7223a3_i3806-review-import-unit",
        "name": "i3806-review-import-unit",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 38.414,
        "log": "[local path]",
        "log_excerpt": "........................................................................ [ 88%]\n........................................................................ [ 96%]\n................................                                         [100%]\n============================= slowest 7 durations ==============================\n7.10s call     tests/unit/tennis_scene/analytics/point_outcome/sequence/test_baseline.py::test_joint_reference_changes_only_scoring_and_development_omits_test\n7.02s call     tests/unit/tennis_scene/analytics/point_outcome/sequence/test_degradation.py::test_eligibility_draw_and_both_methods_finish_before_reference_read\n3.56s call     tests/unit/tennis_scene/analytics/outcome_gt/test_auto_boundary.py::test_auto_entries_exist_and_never_import_the_outcome_gt\n0.99s call     tests/unit/tennis_scene/analytics/outcome_gt/test_auto_boundary.py::test_the_boundary_detects_a_module_that_reads_the_gt\n0.85s call     tests/unit/tennis_scene/analytics/comparison/test_comparison.py::test_visual_hitter_exchange_moves_only_matched_test_shots[gt-visual]\n0.82s call     tests/unit/tennis_scene/analytics/test_statistics.py::test_terminal_cause_counts_exclude_annotation_only_net\n0.67s call     tests/unit/tennis_scene/analytics/test_statistics.py::test_contact_conditions_and_score_deduplicate_at_different_units\n896 passed in 34.43s"
      },
      {
        "job_id": "20261207T205833Z_cf15f1b2a12a_i3806-review-import-postgres",
        "name": "i3806-review-import-postgres",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 45.483,
        "log": "[local path]",
        "log_excerpt": "============================= slowest 10 durations =============================\n9.69s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_auto_cli_accepts_unmodified_pipeline_sidecars_without_gt\n4.90s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_detector_window_release_uses_observed_boundaries_and_scene_v2\n4.49s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_model_stream_is_registered_in_its_own_input_scope\n4.42s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_held_rule_winner_produces_a_score_rate_interval_without_gt\n4.30s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_observed_rule_point_conflict_interrupts_auto_score_ledger\n3.14s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_e_control_inference_is_independent_of_annotation_and_scoring_labels\n1.88s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_stream_evidence_preserves_content_across_database_insert_orders\n1.43s teardown tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_stream_evidence_preserves_content_across_database_insert_orders\n1.40s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_projected_contact_and_ball_conditions_use_the_same_database_and_cell_keys\n0.76s setup    tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_detector_window_release_uses_observed_boundaries_and_scene_v2\n10 passed, 1 warning in 40.00s"
      }
    ]
  }
}