## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 4586}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "9117f86397612cd2ab230b2f383133ee856c3a63",
  "blocker_round": 2,
  "blockers": [
    {
      "id": "R2-B1",
      "prs": [
        4586
      ],
      "title": "旧取り込みへの座標追加で既存のstrictの根拠と位置統計が使えなくなる",
      "trigger": "mainでidentityとstrict統計を保存したDBに対し、更新後にREADMEの案内どおり同じ入力でidentityを再実行する。追加の障害や競合は不要です。",
      "failure": "座標だけを追加する操作で選手IDとペアの行が削除・再作成されます。既存のstrictスナップショットは根拠照会で世代不一致となり、Webも古い統計として拒否します。reviewed_sequenceでは位置統計も再抽出するまで集計から消えます。取り込み自体は残り、positioningとmetrics generateの再実行で新しい世代を作れますが、既存IDでの照会は復旧しません。",
      "detail": "src/tennis_scene/analytics/db/identity.py:481-485,542-575,649-670では、旧行にないserve_root_xy_mを空辞書の場合も追加し、evidence_json全体の不一致で全行を置換します。db/statistics.py:90-105,225-249,255-258,770-772,1357-1364はstrictと位置情報の指紋にもこれらの行とIDを含めます。src/tennis_web/backend/matches.py:545-558も同じ照合を行います。追加されたPostgreSQLテストは新形式同士の再実行しか検証していません。座標の補充で既存IDを維持し、strictと位置情報の指紋から推定専用の追加情報を分離する必要があります。"
    },
    {
      "id": "R2-B2",
      "prs": [
        4586
      ],
      "title": "最初のサーブが系列で保留されると後のペアをチームAにする",
      "trigger": "annotated_sequenceで、試合冒頭の採用済みサーブは注釈上プレー内でペアも観測できるが、打点時刻の順序やポイント対応が未確定で共通のポイント行に投影されない状態にする。その後、別ペアのサーブが最初にポイントへ投影される。追加の障害やタイミング条件は不要です。",
      "failure": "後のサーブを試合最初のサーブとしてA/Bを割り当てます。以後はその誤った対応をペアキーで維持するため、コートチェンジ後を含むチーム別の打球帰属が逆転します。記録には後のサーブだけが残り、冒頭を飛ばしたことは伝わりません。同じ入力で再生成しても解消しません。",
      "detail": "src/tennis_scene/analytics/statistics_identity.py:52-69はin_pointが真のサーブだけを時刻順に選びます。ingest/sequence_store.py:143-167とingest/store.py:228-256では、in_pointは系列のポイントに投影できたかを表し、元の注釈の判定はprovenance_json.annotation_in_pointに別途保存されます。point_outcome/sequence/joint_evaluation.py:94-104とprojection.py:255-280では、時刻順の保留などで採用済みのサーブも投影対象から外れます。最初の観測の選択とポイント対応の確定を分離し、冒頭の帰属を決められない場合に後のサーブへ移らない検査が必要です。"
    },
    {
      "id": "R2-B3",
      "prs": [
        4586
      ],
      "title": "対角側の観測が欠けても反対コートの残った選手をレシーバーにする",
      "trigger": "ダブルスのサーブ時にサーバーの座標を(-3,-11)、観測できた相手選手を(-2,8)とし、対角側のもう一人は位置のvalidが偽、またはグローバルID未解決とする。指定レシーバーの既存値がない状態で最善推定を実行する。追加の障害は不要です。",
      "failure": "対角側に観測された選手がいないのに、同じX側の選手がdiagonal_to_serverとして採用されます。選手別のリターン母集団や失点帰属が変わり、観測不足の保留が消えます。推定の印は付きますが、必要な位置が欠けていたことは分かりません。",
      "detail": "src/tennis_scene/analytics/statistics_identity.py:186-205はYの符号が逆の全選手を候補にし、候補が一人ならXの符号や対角側の観測の有無を問わず返します。229-235でその値をレシーバーとして保存します。tests/unit/tennis_scene/analytics/test_statistics_identity.py:142-182は座標がまったくない例と全員分が揃った例を検査していますが、対角側だけが欠ける例を検査していません。"
    },
    {
      "id": "R2-B4",
      "prs": [
        4586
      ],
      "title": "確定済みサーバーと異なる打者を基準にレシーバーを推定する",
      "trigger": "系列でサーバーA1が確定しており、レシーバーだけが未確定のポイントを使う。例えば第1サーブの観測でA1が確定し、第2サーブの打者推定は相手側のB2を選ぶ。座標はA1=(-3,-11)、A2=(4,-5)、B1=(-2,8)、B2=(1,10)とする。追加の障害は不要です。",
      "failure": "A1のサーバー帰属を維持したままB2を起点に対角判定するため、A1自身をレシーバーにもできます。同じポイントが同じ選手のサービスとリターンの両方に入ります。矛盾の警告はなく、再生成でも同じ結果です。",
      "detail": "src/tennis_scene/analytics/statistics_identity.py:207-235はinの打点を優先して選び、既存のpoint.server_playerを上書きしない場合も_diagonalにはactor.playerを渡します。point_outcome/sequence/projection.py:128-172の確定サーバーは最初のサーブの観測に由来します。statistics_sequence.py:202-210はこの矛盾を検査せず、欠けたreceiver_playerを補います。確定サーバーを基準にし、打点との矛盾を解消できない場合は保留を維持する必要があります。"
    },
    {
      "id": "R2-B5",
      "prs": [
        4586
      ],
      "title": "reviewed_sequenceで推定したサーバーの根拠が選手別セルに残らない",
      "trigger": "reviewed_sequenceで得点と開始時のペアは確認済み、開始サーブの打者は未確定でスコア付き候補から補えるポイントを最善推定で集計する。系列の確定サーバーは空か推定した選手と一致しているものとする。追加の障害は不要です。",
      "failure": "補った打者がサーバーとして採用され、serve.point_win_rateなどで本人の採用と他選手の除外が決まりますが、セルの推定入力件数は0になり得ます。打球の記録を別途調べなければ推定依存を識別できません。",
      "detail": "src/tennis_scene/analytics/statistics_attribution.py:199-208は推定後の打者をreviewed_pointのサーバーとして返します。statistics_outcomes.py:987-994では選手とserver_contact_idだけを引き継ぎます。statistics_identity.py:219-228のinferredはserver_contact_idがあると偽になり、server_estimatesが空のままです。statistics.py:944-950,1004-1016,1095-1104,2467-2473はその空の根拠と打点の採用根拠しかセルに渡しません。"
    },
    {
      "id": "R2-B6",
      "prs": [
        4586
      ],
      "title": "確認済みのチーム帰属にも最初のサーブによる推定が付く",
      "trigger": "reviewed_sequenceで、開始サーブと得点台帳から両ペアのチームが確認済みで、S2の打者とS3のペアも確定している試合を最善推定で集計する。追加の障害は不要です。",
      "failure": "strictですでに帰属できるチーム別shot.countなどにもno_confirmed_scoring_anchorが付きます。確認済みの値と推定で補った値の区別が崩れ、推定入力数とWebの印が過大になります。",
      "detail": "src/tennis_scene/analytics/facts/statistics_reading.py:172-181はレビュー由来のチームを通常のペア行から分離します。statistics_identity.py:151-183はこの状態で先頭サーブの推定を作ります。statistics_attribution.py:170-180はreviewed_pointの確定した対応を適用してもteam_estimatesを取り除きません。statistics.py:1474-1475,1534,1574でその推定が採用・除外セルへ渡ります。確認済みの対応を優先し、実際に必要だった打者・ペアの推定だけを引き継ぐ必要があります。"
    },
    {
      "id": "R2-B7",
      "prs": [
        4586
      ],
      "title": "前後のポイントから補ったペアの根拠がゲーム率から消える",
      "trigger": "得点とA/Bの対応が確認済みの完結した通常ゲームで、中間の1ポイントだけペア区間が不足し、前後のポイントには両ペアが揃っている状態で最善推定を実行する。追加の障害は不要です。",
      "failure": "strictでgame_subject_unknownだったペア別ゲーム率が採用または他の役割として除外されますが、pair_participation_unknownを補った記録が付かず、GTでは推定入力0件のexactになり得ます。Autoの候補経路でも同じ補完を根拠にした採否を追跡できません。",
      "detail": "src/tennis_scene/analytics/statistics_identity.py:246-260は既知のチームを持つペアを借りるとpair_estimatesだけを設定します。statistics.py:1322-1337のゲーム集計はteam_estimatesしか収集しません。statistics_score_candidates.py:188-213の候補ゲームもペアの推定をRateUnitに渡していません。既存のtests/unit/tennis_scene/analytics/test_statistics.py:1497-1541に、途中のポイントだけペアが欠ける入力があり、最善推定への拡張で検出できます。"
    },
    {
      "id": "R2-B8",
      "prs": [
        4586
      ],
      "title": "推定したチームで返球を認定してもラリー数とエース判定に根拠が残らない",
      "trigger": "GTの完全に収録されたポイントに、人がinと確認したサーブとcertainの返球を置く。返球のcourt_sideは不明で、打者の最高スコア候補を使うと相手チームと判定できる状態にする。追加の障害は不要です。",
      "failure": "推定によって返球が認定され、ラリー接触数が2になり、エースでないことも判定できます。しかし他の推定がなければ、これらのセルは推定入力0件のexactになります。利用者は保留を解消した打者・チーム推定を追跡できません。",
      "detail": "src/tennis_scene/analytics/statistics_outcomes.py:236-244,325-354はチーム推定を使った相手判定の根拠をrole_estimatesへ格納し、570-575,1059-1068でその役割をラリーとエース判定に使います。ところが953-969のCOVERED_SERVICE_POINTとrally_estimatesには非アクティブ区間しか入りません。statistics.py:1358-1363,2467-2473も打点自身のestimatesのみを収集します。既存のtest_statistics_estimates.py:155-175にある非アクティブ区間の検査と同様に、役割の推定依存も検証できます。"
    },
    {
      "id": "R2-B9",
      "prs": [
        4586
      ],
      "title": "終端打球の確定に使ったチーム推定が選手別の失敗率に伝わらない",
      "trigger": "GTで勝者と終端のアウトが手動確認済みのポイントに、反対側と分かる有効なサーブと返球を置く。最後の返球の選手IDは確定し、ペアだけが短い区間のため未解決で、前後の安定区間から補える状態にする。追加の障害は不要です。",
      "failure": "最善推定では最後の選手が敗者側と判定され、選手別shot.terminal_error_rateにアウトが計上されます。選手ID自身は確定しているため、ペアとチームの補完が記録されず、推定入力0件のexactになり得ます。",
      "detail": "src/tennis_scene/analytics/statistics_outcomes.py:433-450は非サーブの帰属チームと勝敗の一致を終端認定に要求します。同ファイル827-849では即時結果に非アクティブ区間しか記録していません。statistics.py:1534,1574-1576,1824-1836は選手自身の帰属とimmediate_estimatesを使うため、終端認定に必要だったteam_estimatesが脱落します。"
    },
    {
      "id": "R2-B10",
      "prs": [
        4586
      ],
      "title": "勝者が不明な条件別ポイント率で、推定帰属による除外の記録が欠ける",
      "trigger": "annotated_sequenceで、勝者が複数候補のポイントに条件ビンを満たす打球があり、その選手は確定しているがペアは前後の区間から補う必要がある状態で、選手別conditional.point_win_rateを集計する。追加の障害は不要です。",
      "failure": "補ったペアで打球の得点側を一つに絞れると、winner_unknownの保留から結果依存の除外へ変わり、率の区間計算に入ります。この判断に使ったペアの根拠がセルに記録されません。",
      "detail": "src/tennis_scene/analytics/statistics.py:1880-1883では選手自身の帰属だけがestimatedに入ります。1917-1933は推定したペアからsidesを求め、勝者不明ならそのまま返します。ペア・チーム推定を追加する1937-1947には到達しません。採否に使用した帰属を早期returnより前に収集する必要があります。"
    },
    {
      "id": "R2-B11",
      "prs": [
        4586
      ],
      "title": "未返球の帰属に実際には使っていない最高スコア規則を記録する",
      "trigger": "打者の選手IDは確定しているがペア区間だけが不安定な未返球の得点打を用意し、前後の安定区間からペアを補ってshot.unreturned_point_countを集計する。追加の障害は不要です。",
      "failure": "ペアの補完しか行っていない打球にも、未返球の帰属をhighest_hitter_scoreで決めたと記録されます。スコア候補を選択していない場合にも同じ記録が作られ、利用者が実際の判定を再現できません。",
      "detail": "src/tennis_scene/analytics/statistics_identity.py:126-149は既知の選手についてnearest_stable_rosterとnearest_player_pairを使います。一方、statistics.py:1898-1903では、ペアに何らかの推定があれば無条件でhighest_hitter_scoreを追加します。最寄りのIDだけを使った場合も同様です。実際に適用した規則に基づいて未返球の帰属を記録する必要があります。"
    },
    {
      "id": "R2-B12",
      "prs": [
        4586
      ],
      "title": "Auto取り込みではサーブ時の座標が常に空になる",
      "trigger": "選手位置が観測され、サーブ試行と得点チームが復元できるダブルスをingest --mode autoで取り込み、metrics generate --mode auto --best-estimateを実行する。追加の障害は不要です。",
      "failure": "有効なサーブ時の位置があってもレシーバーを推定できず、選手別のリターンに保留が残ります。通常の観測不足と区別できず、READMEで案内されたidentityの再実行もAutoでは拒否されます。",
      "detail": "src/tennis_scene/analytics/ingest/auto_store.py:188-234,388-412ではイベントとサーブ試行の保存後にstore_auto_linked_clipsを呼びますが、db/identity.py:763-765は_Clipに空のイベント辞書を渡します。542-572の座標抽出はその辞書だけを参照します。さらにpoint_outcome/auto_point.py:186-202のルール打点にはサーブのsubtypeがなく、サーブ試行とのリンクを使う必要があります。db/identity.py:808-809ではAutoの再実行を拒否しています。"
    }
  ],
  "wait_result": {
    "kind": "local",
    "jobs": [
      {
        "job_id": "20261212T184123Z_7b03f57226de_issue-4510-r2-strict",
        "name": "issue-4510-r2-strict",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 2169.435,
        "log": "[local path]",
        "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit, memory_mib: 26624 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 22528 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit, memory_mib: 26624 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (memory_mib: 22528 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 25600 reserved + 6144 requested > 26741 limit)\n2ee98da52d6ba880fe4c615b7b49af0273fc4fe5 strict cells 3304 held 2777 seconds 1052.99\nDB removed"
      },
      {
        "job_id": "20261212T184123Z_622e7d5fc4b6_issue-4510-r2-best",
        "name": "issue-4510-r2-best",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 2038.311,
        "log": "[local path]",
        "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit)\n2ee98da52d6ba880fe4c615b7b49af0273fc4fe5 best cells 3304 held 2578 seconds 1038.31\nDB removed"
      },
      {
        "job_id": "20261212T184123Z_eb1cd2e923c1_issue-4510-r2-regression",
        "name": "issue-4510-r2-regression",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 1104.035,
        "log": "[local path]",
        "log_excerpt": "============================= slowest 10 durations =============================\n43.04s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_geometry_reference_generation_persists_and_reads_s4_row_ids\n19.10s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_statistics_cli_replays_counts_and_retraces_source_frames\n11.40s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_auto_cli_accepts_unmodified_pipeline_sidecars_without_gt\n9.24s call     tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_rebuilt_auto_link_uses_public_analytics_pipeline\n6.59s call     tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_hybrid_pins_the_match_automatic_links\n5.22s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_legacy_annotation_and_snapshots_survive_upgrade_and_regenerated_export\n5.16s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_model_stream_is_registered_in_its_own_input_scope\n4.88s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_observed_rule_point_conflict_interrupts_auto_score_ledger\n4.76s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_held_rule_winner_produces_a_score_rate_interval_without_gt\n4.71s teardown tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_stream_evidence_preserves_content_across_database_insert_orders\n================== 42 passed, 5 warnings in 172.33s (0:02:52) =================="
      },
      {
        "job_id": "20261212T184123Z_9316c9c4fa1f_issue-4510-r2-prepush",
        "name": "issue-4510-r2-prepush",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 284.697,
        "log": "[local path]",
        "log_excerpt": "..............................                                           [ 58%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 60%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 68%]\n.....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 275 passed in 277.02s (0:04:37) ========================\nPre-push pytest exited 0 in 283.99s"
      }
    ]
  }
}