## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 3811}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "d159d67e3cf770faeab616c0b2be5364e74c3ba1",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B2",
      "detail": "軸ごと0.15 mの下限は、train の初回計測で名目判定が誤った2件の絶対余白0.059 m・0.081 mと、水平誤差幅の95パーセンタイル0.126 mに基づいています。一方、#3814 の `knowledge/runs/run-i3802-meiji-v6-trajectory-localization/README.md:35` によると、val の初回照合で高さの偏りを見て、接地高さへの投影による水平変位を誤差に加えた後、同じ val を再評価しています。この変更で確定・保留が変わります。最終CSVで val の32/36件確定・誤り0件は再集計できましたが、最終方式を固定してから独立に照合した証拠がなく、既知の val の不一致だけが保留に変わり、同じ種類の未見の着弾が誤確定する失敗を検出できません。親 issue の「train で決め、val で確かめる」条件に対する検証が不足しています。再現スクリプトでは test は件数集計に限られ、正誤照合から除外されていました。",
      "prs": [
        3811
      ],
      "related_prs": [
        3814
      ],
      "title": "最終のライン判定基準が独立した val で検証されていない",
      "parent_reason": "指摘は妥当。val を見てから方式を変え、同じ val で再照合した結果は、独立した確認にならない。既知の val の再照合を受入の証拠として扱わない。次を行う。(1) train だけで方式を固定した時点（val を見る前。接地高さへの投影による水平変位を誤差に含める前）の方式で、val の36件を照合した結果を、着弾ごとに示す（確定・保留、判定、参照との一致）。保存済みの初回照合があればそれを使い、なければその時点の実装で再実行する。(2) 最終方式の val の確定が、(1) の確定の部分集合で、判定が同じかを示す。(1) の確定に誤りがなく、最終方式が確定を保留へ移しただけなら、(1) を独立した val の確認として記録し、最終方式はそれより保守的であることを根拠にする。(3) (1) の確定に誤りがあった場合は、val を開発データとして記録し、独立した確認は未実施と明記する。そのうえで、接地高さへの投影の項が train だけから導けるかを示す（train の診断で同じ差が出ているか、train のどの着弾の確定・保留がこの項で変わるか）。導けない項は外す。(4) V6 と独立した確認を加える。観測ノイズを train の残差の大きさに合わせた合成軌道を、速度・入射角・フレーム位相・前後のサンプル数の格子で作り、ラインから ±0.3 m 以内の着弾について、確定した判定の誤り率と保留率を報告する。確定の誤りが出る条件があれば、その条件を保留にする。合成の条件は V6 の個別の着弾に合わせない。(5) 記録 PR #3814 に (1)〜(4) の結果を載せ、ライン判定の最終方式の独立した実データでの確認は、親 #3714 の1回限りの test 採点で行う項目として明記する。test の正誤は見ない。"
    },
    {
      "id": "B1",
      "detail": "`localization.py:172–197` は前後の飛行が最も近づく時刻を探索端に切り詰めます。`:215–263` はそのずれを位置誤差に含めず、前後とも探索内に接地根がなくても、平均高さと速度の符号が通れば採用します。軌道を独立に数値積分して式を照合したところ、30 fps、検出フレーム10、真の接地フレーム11.90、真の着弾Y=12.000 m、接地前後の鉛直速度−4/+4 m/s、水平速度20 m/s、軟式の抗力係数0.035 m⁻¹で、採用候補はフレーム11.25、Y≈11.563 m、Y誤差≈0.106 mでした。前後の接地根は両方とも探索外で、残差が小さいため採用されます。`geometry.py:797–827` の0.15 mの下限を適用しても判定は `in` になり、真の着弾は `out_long` です。探索端に切り詰めた候補を理由つきで保留するか、切り詰めによる位置のずれを判定に伝える必要があります。",
      "prs": [
        3811
      ],
      "title": "探索範囲外の接地を探索端の座標で確定する",
      "previous_fix": {
        "commit": "d159d67e3cf770faeab616c0b2be5364e74c3ba1",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "探索端への切り詰めで生じた時間差を位置誤差に反映した。独立数値積分による30 fpsの合成軌道で、探索範囲の前後それぞれにある真の着地点を誤差区間が含むことを確認した。"
          },
          {
            "status": "passed",
            "summary": "修正HEADでV6を3構成とも再生成した。reviewed_sequenceのゾーン保留48/330、深さ保留18/226、ライン確定163/173・誤り0件。Python回帰828件、push前規約検査289件、Ruff・mypyに合格した。"
          }
        ]
      }
    },
    {
      "id": "B3",
      "detail": "打点側と得点側が一致し、観測サンプルから着弾も確定した `s4_geometry.v5` のサーブでも、`serve_analysis.py:240–262` の `_course` は新版が保存しない `landing_window_fully_observed` を要求し、`serve_landing_window_incomplete` を返します。`:391–408` を経由してサーブ明細と `serve.course_share` の厳格集計からコースが落ちます。実用経路はこの検査を飛ばして名目Xを三分割するため、新版の誤差幅がコース境界をまたいでもコース候補を出せます。静的に、`tests/unit/tennis_scene/analytics/test_serve_analysis.py:71–82` の新版フィクスチャは書き込み側が出力しない旧キーを手で付けており、`:169–177` の成功ケースでは欠落を検出できないことを確認しました。",
      "prs": [
        3811
      ],
      "title": "新版の着弾を使うとサーブコースの厳格集計が欠落する",
      "previous_fix": {
        "commit": "d159d67e3cf770faeab616c0b2be5364e74c3ba1",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "v5の保存形式からサーブコースを厳格集計に採用できることと、着弾誤差が三分割境界をまたぐ例では厳格・実用の両方が保留になることを確認した。"
          }
        ]
      }
    },
    {
      "id": "B4",
      "detail": "打点前のサンプルが足りず、ネット通過自体は観測できる場合、`geometry.py:941–962` は打点を理由つきで保留し、時系列の目印として注釈時刻を残します。ところが `:1109` と `:530–535` はその目印を推定打点と同じように引き、`db/geometry.py:203–207` は算出元を区別せず `time_to_net_s` を保存します。打点時刻が不明でも打点からネットまでの所要時間が測れたように見えます。`tests/unit/tennis_scene/analytics/test_geometry.py:271–282` はフレーム0の打点で前側サンプルが存在しない入力に対して、注釈時刻からの0.15秒を実際に期待しています。絶対のネット通過時刻はこの入力でも有効です。",
      "prs": [
        3811
      ],
      "title": "打点の時刻を推定できなくても注釈時刻からネット到達時間を保存する",
      "previous_fix": {
        "commit": "d159d67e3cf770faeab616c0b2be5364e74c3ba1",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "フレーム0で打点時刻を推定できない例で、絶対のネット通過時刻を保持し、打点からの到達時間を欠測にすることを確認した。推定打点が得られるケースの保存回帰にも合格した。"
          }
        ]
      }
    },
    {
      "id": "B5",
      "detail": "例えば推定打点の `abs(y)` が7.40 m付近で、誤差区間が `service_line` と `midcourt` にまたがる場合、`shot_analysis.py:88–95` は保留理由だけを返します。`facts/observations.py:363–387` の候補生成は旧 `contact_zone.v1` の代表値に限られるため、新版では `prediction=None`、`candidates=()`、`prediction_missing_reason=no_candidate` になります。推定座標から列挙できる候補が台帳に届かず、親 issue が求める候補つきの保留監査ができません。`tests/unit/tennis_scene/analytics/test_geometry.py` の境界テストは幾何での保留までを確認し、`tests/unit/tennis_scene/analytics/facts/test_projection.py:399` 付近の候補テストは旧版行を使っています。実用統計への採否と、監査用候補の保存はそれぞれ制御できます。",
      "prs": [
        3811
      ],
      "title": "境界をまたいだ新版の打点ゾーンから台帳の候補が消える",
      "previous_fix": {
        "commit": "d159d67e3cf770faeab616c0b2be5364e74c3ba1",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "7.40 m付近の打点を保留とし、service_lineとmidcourtの両候補が台帳に届くことを確認した。台帳には候補の曖昧さを記録し、代表の予測値は空欄にした。"
          }
        ]
      }
    },
    {
      "id": "B6",
      "detail": "同じイベントに `s4_geometry.v4`[local path]`s4_bins.v2` と `s4_geometry.v5`[local path]`s4_bins.v3` が残るDBでは、`facts/reader.py:53–68` から呼ばれる `facts/observations.py:441–459` が各行を個別に検査し、両方を同じ接触の事実として投影します。旧行の `in` と新行の `out_long` が両方とも観測値なら、同じ接触に対する矛盾した確定が返ります。未対応の `s4_geometry.v1` も `readable_geometry` の `False` が捨てられるため投影に進みます。統計側は `geometry.py:72–76` と `statistics_inputs.py:410–422` で混在や同一イベントの複数行を拒否します。版を検査する単体テストはこの統計用ヘルパーを通るため、保存済みDBを事実台帳から読む場合の不一致を検出できません。",
      "prs": [
        3811
      ],
      "title": "事実台帳の読取が旧版と新版の混在を受け入れる",
      "previous_fix": {
        "commit": "d159d67e3cf770faeab616c0b2be5364e74c3ba1",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "台帳と統計でイベント別のS4読取を共通化した。台帳の投影入口で旧新版の混在と同一イベントの重複を拒否し、未対応のs4_geometry.v1を除外することを確認した。"
          }
        ]
      }
    }
  ],
  "wait_result": {
    "kind": "local",
    "jobs": [
      {
        "job_id": "20261207T171316Z_23aa3484ace1_issue-3802-b2-final-v6",
        "name": "issue-3802-b2-final-v6",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 108.458,
        "log": "[local path]",
        "log_excerpt": "reviewed_sequence clips 69 shots 330\nauto clips 69 shots 425\nval complete\nsynthetic complete\nsynthetic complete"
      },
      {
        "job_id": "20261207T171316Z_b1c97f361de2_issue-3802-b2-final-regression",
        "name": "issue-3802-b2-final-regression",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 93.148,
        "log": "[local path]",
        "log_excerpt": "4.73s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_detector_window_release_uses_observed_boundaries_and_scene_v2\n4.71s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_model_stream_is_registered_in_its_own_input_scope\n4.26s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_held_rule_winner_produces_a_score_rate_interval_without_gt\n3.51s call     tests/unit/tennis_scene/analytics/outcome_gt/test_auto_boundary.py::test_auto_entries_exist_and_never_import_the_outcome_gt\n2.68s teardown tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_stream_evidence_preserves_content_across_database_insert_orders\n1.81s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_stream_evidence_preserves_content_across_database_insert_orders\n1.65s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_projected_contact_and_ball_conditions_use_the_same_database_and_cell_keys\n1.29s call     tests/integration/tennis_scene/analytics/test_geometry_postgres.py::test_geometry_cli_persists_and_exports_crossing_and_missing_landing_evidence\n1.27s call     tests/integration/tennis_scene/analytics/test_geometry_postgres.py::test_measured_override_replaces_default_rows_atomically\n1.14s call     tests/integration/tennis_scene/analytics/test_geometry_postgres.py::test_reextraction_refreshes_prior_s4_definition_for_the_same_pins[s4_geometry.v2]\n1.03s call     tests/unit/tennis_scene/analytics/test_statistics.py::test_contact_conditions_and_score_deduplicate_at_different_units\n================== 829 passed, 1 warning in 89.29s (0:01:29) ==================="
      },
      {
        "job_id": "20261207T171316Z_aff8a88e1d46_issue-3802-b2-final-prepush",
        "name": "issue-3802-b2-final-prepush",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 262.175,
        "log": "[local path]",
        "log_excerpt": ".....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 289 passed in 257.49s (0:04:17) ========================\nPre-push pytest exited 0 in 261.98s\nreal 262.15\nuser 248.19\nsys 9.44"
      }
    ]
  }
}