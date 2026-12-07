## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 3811}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "ea2cbd9c2d0968d4224e3e2b7e4672ee7a1c919d",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B1",
      "prs": [
        3811
      ],
      "title": "探索範囲外の接地を探索端の座標で確定する",
      "detail": "`localization.py:172–197` は前後の飛行が最も近づく時刻を探索端に切り詰めます。`:215–263` はそのずれを位置誤差に含めず、前後とも探索内に接地根がなくても、平均高さと速度の符号が通れば採用します。軌道を独立に数値積分して式を照合したところ、30 fps、検出フレーム10、真の接地フレーム11.90、真の着弾Y=12.000 m、接地前後の鉛直速度−4/+4 m/s、水平速度20 m/s、軟式の抗力係数0.035 m⁻¹で、採用候補はフレーム11.25、Y≈11.563 m、Y誤差≈0.106 mでした。前後の接地根は両方とも探索外で、残差が小さいため採用されます。`geometry.py:797–827` の0.15 mの下限を適用しても判定は `in` になり、真の着弾は `out_long` です。探索端に切り詰めた候補を理由つきで保留するか、切り詰めによる位置のずれを判定に伝える必要があります。"
    },
    {
      "id": "B2",
      "prs": [
        3811
      ],
      "title": "最終のライン判定基準が独立した val で検証されていない",
      "detail": "軸ごと0.15 mの下限は、train の初回計測で名目判定が誤った2件の絶対余白0.059 m・0.081 mと、水平誤差幅の95パーセンタイル0.126 mに基づいています。一方、#3814 の `knowledge/runs/run-i3802-meiji-v6-trajectory-localization/README.md:35` によると、val の初回照合で高さの偏りを見て、接地高さへの投影による水平変位を誤差に加えた後、同じ val を再評価しています。この変更で確定・保留が変わります。最終CSVで val の32/36件確定・誤り0件は再集計できましたが、最終方式を固定してから独立に照合した証拠がなく、既知の val の不一致だけが保留に変わり、同じ種類の未見の着弾が誤確定する失敗を検出できません。親 issue の「train で決め、val で確かめる」条件に対する検証が不足しています。再現スクリプトでは test は件数集計に限られ、正誤照合から除外されていました。",
      "related_prs": [
        3814
      ]
    },
    {
      "id": "B3",
      "prs": [
        3811
      ],
      "title": "新版の着弾を使うとサーブコースの厳格集計が欠落する",
      "detail": "打点側と得点側が一致し、観測サンプルから着弾も確定した `s4_geometry.v5` のサーブでも、`serve_analysis.py:240–262` の `_course` は新版が保存しない `landing_window_fully_observed` を要求し、`serve_landing_window_incomplete` を返します。`:391–408` を経由してサーブ明細と `serve.course_share` の厳格集計からコースが落ちます。実用経路はこの検査を飛ばして名目Xを三分割するため、新版の誤差幅がコース境界をまたいでもコース候補を出せます。静的に、`tests/unit/tennis_scene/analytics/test_serve_analysis.py:71–82` の新版フィクスチャは書き込み側が出力しない旧キーを手で付けており、`:169–177` の成功ケースでは欠落を検出できないことを確認しました。"
    },
    {
      "id": "B4",
      "prs": [
        3811
      ],
      "title": "打点の時刻を推定できなくても注釈時刻からネット到達時間を保存する",
      "detail": "打点前のサンプルが足りず、ネット通過自体は観測できる場合、`geometry.py:941–962` は打点を理由つきで保留し、時系列の目印として注釈時刻を残します。ところが `:1109` と `:530–535` はその目印を推定打点と同じように引き、`db/geometry.py:203–207` は算出元を区別せず `time_to_net_s` を保存します。打点時刻が不明でも打点からネットまでの所要時間が測れたように見えます。`tests/unit/tennis_scene/analytics/test_geometry.py:271–282` はフレーム0の打点で前側サンプルが存在しない入力に対して、注釈時刻からの0.15秒を実際に期待しています。絶対のネット通過時刻はこの入力でも有効です。"
    },
    {
      "id": "B5",
      "prs": [
        3811
      ],
      "title": "境界をまたいだ新版の打点ゾーンから台帳の候補が消える",
      "detail": "例えば推定打点の `abs(y)` が7.40 m付近で、誤差区間が `service_line` と `midcourt` にまたがる場合、`shot_analysis.py:88–95` は保留理由だけを返します。`facts/observations.py:363–387` の候補生成は旧 `contact_zone.v1` の代表値に限られるため、新版では `prediction=None`、`candidates=()`、`prediction_missing_reason=no_candidate` になります。推定座標から列挙できる候補が台帳に届かず、親 issue が求める候補つきの保留監査ができません。`tests/unit/tennis_scene/analytics/test_geometry.py` の境界テストは幾何での保留までを確認し、`tests/unit/tennis_scene/analytics/facts/test_projection.py:399` 付近の候補テストは旧版行を使っています。実用統計への採否と、監査用候補の保存はそれぞれ制御できます。"
    },
    {
      "id": "B6",
      "prs": [
        3811
      ],
      "title": "事実台帳の読取が旧版と新版の混在を受け入れる",
      "detail": "同じイベントに `s4_geometry.v4`[local path]`s4_bins.v2` と `s4_geometry.v5`[local path]`s4_bins.v3` が残るDBでは、`facts/reader.py:53–68` から呼ばれる `facts/observations.py:441–459` が各行を個別に検査し、両方を同じ接触の事実として投影します。旧行の `in` と新行の `out_long` が両方とも観測値なら、同じ接触に対する矛盾した確定が返ります。未対応の `s4_geometry.v1` も `readable_geometry` の `False` が捨てられるため投影に進みます。統計側は `geometry.py:72–76` と `statistics_inputs.py:410–422` で混在や同一イベントの複数行を拒否します。版を検査する単体テストはこの統計用ヘルパーを通るため、保存済みDBを事実台帳から読む場合の不一致を検出できません。"
    }
  ],
  "wait_result": {
    "kind": "local",
    "jobs": [
      {
        "job_id": "20261207T164901Z_677c15bbd9d5_issue-3802-blockers-v6",
        "name": "issue-3802-blockers-v6",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 72.718,
        "log": "[local path]",
        "log_excerpt": "reviewed_sequence clips 69 shots 330\nauto clips 69 shots 425"
      },
      {
        "job_id": "20261207T164901Z_94d18a013192_issue-3802-blockers-regression",
        "name": "issue-3802-blockers-regression",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 102.952,
        "log": "[local path]",
        "log_excerpt": "5.51s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_observed_rule_point_conflict_interrupts_auto_score_ledger\n5.23s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_held_rule_winner_produces_a_score_rate_interval_without_gt\n5.23s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_detector_window_release_uses_observed_boundaries_and_scene_v2\n3.41s call     tests/unit/tennis_scene/analytics/outcome_gt/test_auto_boundary.py::test_auto_entries_exist_and_never_import_the_outcome_gt\n1.91s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_stream_evidence_preserves_content_across_database_insert_orders\n1.77s call     src/tennis_web/tests/test_read_api.py::test_logout_revokes_only_that_session_and_expiry_blocks_live_tokens\n1.65s teardown tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_stream_evidence_preserves_content_across_database_insert_orders\n1.43s call     tests/integration/tennis_scene/analytics/test_geometry_postgres.py::test_geometry_cli_persists_and_exports_crossing_and_missing_landing_evidence\n1.42s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_projected_contact_and_ball_conditions_use_the_same_database_and_cell_keys\n1.37s call     tests/integration/tennis_scene/analytics/test_geometry_postgres.py::test_measured_override_replaces_default_rows_atomically\n1.17s call     tests/unit/tennis_scene/analytics/test_statistics.py::test_terminal_cause_counts_exclude_annotation_only_net\n================== 828 passed, 1 warning in 98.78s (0:01:38) ==================="
      },
      {
        "job_id": "20261207T164902Z_75f765421ba1_issue-3802-blockers-prepush",
        "name": "issue-3802-blockers-prepush",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 276.855,
        "log": "[local path]",
        "log_excerpt": ".....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 289 passed in 272.05s (0:04:32) ========================\nPre-push pytest exited 0 in 276.66s\nreal 276.82\nuser 260.38\nsys 9.55"
      }
    ]
  }
}