## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 4794}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "565ef6e4ed0339b94f4c9ddba5bb62464639f8f3",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B1",
      "prs": [
        4794
      ],
      "title": "人が確認したエースにリターン成功と完了ショットを同時に補える",
      "trigger": "reviewed best で、採用済みの高確信度ラベルが unreturned・serve_ace、決め手の打点IDが未指定、有効サーブの後に注釈の空白を挟んで相手の打点とS4の in 判定がある場合です。追加障害は不要です。",
      "failure": "人の ace=true を保持したまま、相手の打点を return・legal、return_in_play=true とし、完了ショットにも数えます。相互に矛盾する結果が同じポイントに出ますが、補完後の矛盾は通知されません。原入力は残るため修正後の再集計で復旧できます。",
      "detail": "statistics_outcome_gt.py:157–162 と statistics_outcomes.py:913–931 は cause_detail からエースを確定します。一方、statistics_reviewed.py:84–99 は決め手IDがない場合に打点の制限を外し、unreturned を一律に legal と照合します。statistics_play.py:259–275、314–331、448–453、466–484、510–516 はエースとの整合を確認せずに補完します。point_outcome/ground_truth.py:365–369、379–408 では決め手IDの省略が許されています。採用済みの終端の詳細も補完条件に含める必要があります。"
    },
    {
      "id": "B2",
      "prs": [
        4794
      ],
      "title": "決め手の打点より後のサーブに結果を補ってしまう",
      "trigger": "reviewed best で、人の決め手の打点より後に同じポイントの採用済みサーブがあり、その結果が未確定で、対応するGT試行の制約がなく、S4にサービスボックスの判定がある場合です。追加障害は不要です。",
      "failure": "決め手の後のサーブを in または fault と推定します。in が唯一の有効サーブなら、リターン機会にも選ばれます。終端との矛盾を理由に停止せず、サーブの集計に混入します。原入力から再集計できます。",
      "detail": "statistics_play.py:367–389 は各サーブの _serve を先に実行し、変更後の試行をポイントへ戻します。394–397行の after_decision 判定はその後です。statistics_reviewed.py:72–82 の allows_serve に決め手の時刻の制約がなく、statistics_inputs.py:787–803 は補完済みの in を採用します。test_statistics_reviewed.py:227–249 でも決め手42フレームの後に50フレームのサーブを置いていますが、結果は既知の in に固定されています。未確定結果での拒否を追加してください。"
    },
    {
      "id": "B3",
      "prs": [
        4794
      ],
      "title": "後続サーブがレットだと先行サーブの in を禁止できない",
      "trigger": "同じポイントに、結果未確定でS4が in のサーブと、その後のレットとなったサーブがあり、打ち直しが観測されていない場合です。先行サーブのGTはAI下書きの unknown など、補完を禁止しない状態です。追加障害は不要です。",
      "failure": "後続サーブが実在するのに先行サーブを in とし、有効サーブやラリー開始に使えます。レットの除外自体は記録されますが、先行判定との矛盾は検出されません。原入力から再集計できます。",
      "detail": "statistics_outcomes.py:275–278、314–330 はレットに excluded=service_let を付けます。statistics_play.py:367–379 は excluded のない打点だけから後続サーブを探すため、statistics_reviewed.py:72–74 の禁止条件に届きません。番号付けや集計からレットを外す処理と、後続のサーブが存在するかの確認を分ける必要があります。追加テストは context_hold のある後続サーブしか扱っていません。"
    },
    {
      "id": "B4",
      "prs": [
        4794
      ],
      "title": "終端の other を一律に打者のエラーとして個人に失点を付ける",
      "trigger": "ダブルスの reviewed best で、人が終端を other として採用し、決め手の打点を指定していない場合です。例えば最後の打者は敗者側のB1で、失点理由はペアのB2によるネット接触、B1の打球失敗を示す幾何はない状態です。追加障害は不要です。",
      "failure": "B1に other の失点が付き、選手別の失点原因の分子・分母が誤ります。勝者側の検査は通るため、誤帰属は保留になりません。原入力は変わらず、修正後に再集計できます。",
      "detail": "statistics_outcomes.py:47–49 の SHOT_FAILURES は other を含みます。statistics.py:961–982 はポイントの cause がこの集合に入れば、決め手IDが空でも最後の打者に帰属させ、当該打球が失敗したかを確認しません。point_outcome/ground_truth.py:368–370 と point_outcome_review/point_outcome.html:136–149 では other の詳細は任意のコードで、打球エラーに限定されません。test_statistics_reviewed.py:370–384 の自コートバウンド例に加え、打球失敗の根拠がない other を保留する必要があります。"
    },
    {
      "id": "B5",
      "prs": [
        4794
      ],
      "title": "R1で推定したポイント終端がエース率の独立した確認根拠として扱われる",
      "trigger": "reviewed best で end_frame が欠け、人がサーブを in に訂正済み、終端原因は unknown、サーブから返球までの注釈は確実で空白も時刻の重なりもない場合です。R1で最後の注釈フレームを終端にできます。追加障害は不要です。",
      "failure": "strict では返球を見たという片側の根拠で除外されるポイントが、best では終端まで確認済みとして serve.ace_rate の分母に入ります。他の推定がなければ推定入力0件で exact の値になります。推定による判定変更が利用者に伝わりません。原入力から再集計できます。",
      "detail": "statistics_inputs.py:1037–1043 は推定区間を bind_point より先に設定します。statistics_outcomes.py:615–622、668–675 はその end_frame を使って COVERED_SERVICE_POINT を選び、statistics_confirmation.py:276–289 はこれを独立した根拠とします。statistics.py:1124–1128、2627–2649 ではエースのセルに bounds が引き継がれません。確認済みの終端と推定終端を区別し、少なくとも推定に依存する判定を無印の独立確認にしない回帰テストが必要です。"
    },
    {
      "id": "B6",
      "prs": [
        4794
      ],
      "title": "GTで有効になったサーブから補うリターンで元ラベルの参照が落ちる",
      "trigger": "S3のサーブ結果が unknown で、採用された人のGTだけが in を供給し、次の相手打点までに注釈の空白がある場合です。reviewed best でR4aによって初めて return が成立します。追加障害は不要です。",
      "failure": "返球を数える shot.count、shot.type_share などに役割の推定は記録されますが、その根拠になったGTラベルIDと出所が残りません。終端自体が未確定なら、補完したラリーにも有効サーブのGT参照が残らない場合があります。集計は成功し、根拠の欠落は通知されません。再集計で修復できます。",
      "detail": "既存の statistics_outcomes.py:361–364 は legal_serve_gt_ref を role_outcome_gt に保存します。新しい statistics_play.py:267–275 は previous.immediate_estimates だけを引き継ぎ、GT参照を付けません。448–453行でラリーを新設する際も rally_start_gt を設定しません。statistics.py:1427–1440、1605–1608、1694–1695 が参照する情報が欠けます。analytics/README.md:935 の契約と、test_statistics_outcome_gt.py:863–937 で守っている既存の固定経路の追跡性を新経路でも維持してください。"
    },
    {
      "id": "B7",
      "prs": [
        4794
      ],
      "title": "推定した有効サーブでレシーバーを選んでも選手別の得点率に推定根拠が伝わらない",
      "trigger": "reviewed best のダブルスで、最初のサーブは fault、次のサーブはS4から in に補完し、指定レシーバーは未確定とします。対角の選手を特定できる位置観測が2本目にだけある場合です。追加障害は不要です。",
      "failure": "2本目の in 推定によって選手別 return.point_win_rate の対象が決まりますが、セルには対角位置による選手推定しか残らず、サーブ結果を補った規則と入力が欠落します。推定の依存関係を追えないまま集計が成功します。原入力から再集計できます。",
      "detail": "statistics_inputs.py:1081–1082、1109–1111 でR4cの補完後に選手を確定します。statistics_identity.py:231–255 は immediate が in の打点を優先して位置を選びますが、receiver_estimates に delivery.immediate_estimates を含めません。statistics.py:993–998、1056–1064、2615–2626 でも return.point_win_rate にこの依存が追加されません。test_statistics_identity.py:273–297 の2本目を推定による in に変え、対象選手と除外された選手の根拠を確認できます。"
    },
    {
      "id": "B8",
      "prs": [
        4794
      ],
      "title": "プレー外のサーブを除いて番号を振り直す際に除外根拠が欠落する",
      "trigger": "reviewed best で1本目が inactive_ball_intervals 内にあり、残るサーブは開始0.5秒より後で、S3・GTの番号が未確定の場合です。追加障害は不要です。",
      "failure": "残るサーブを1本目と推定しながら、番号付きサーブのセルには clip_serve_order だけが残り、先行サーブをプレー外として除いた根拠が伝わりません。集計は成功し、セル単位で番号が変わった理由を説明できません。原入力から再集計できます。",
      "detail": "statistics_inputs.py:861–870、989–995 が区間内の打点と試行を除いた後、statistics_play.py:153–172 は残った試行の数と直前の有効打点だけで番号の根拠を作ります。statistics.py:909–914 はその情報しか受け取りません。既存の test_statistics_estimates.py:179–238 は注釈経路で同じ振り直しに serve_number_unknown と no_active_ball の両方を要求しています。reviewed 経路にも該当する除外区間を引き継いでください。"
    }
  ],
  "wait_result": {
    "kind": "local",
    "jobs": [
      {
        "job_id": "20261219T154322Z_f5766997bc70_tl4779-3fb159847-prepush",
        "name": "tl4779-3fb159847-prepush",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 351.324,
        "log": "[local path]",
        "log_excerpt": "...............................                                          [ 60%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n================= 289 passed, 6 warnings in 344.77s (0:05:44) ==================\nPre-push pytest exited 0 in 350.51s"
      },
      {
        "job_id": "20261219T154322Z_774f4ebc3255_tl4779-3fb159847-regression",
        "name": "tl4779-3fb159847-regression",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 64.89,
        "log": "[local path]",
        "log_excerpt": "0.00s teardown tests/unit/tennis_scene/analytics/test_statistics_reviewed.py::test_a_terminal_failure_requires_matching_s4_label_and_sequence[unknown-net_stopped-None]\n0.00s teardown tests/unit/tennis_scene/analytics/test_statistics_reviewed.py::test_a_terminal_failure_requires_matching_s4_label_and_sequence[other-self_court_bounce-other]\n0.00s teardown tests/unit/tennis_scene/analytics/point_outcome/test_evaluation.py::test_terminal_error_quantiles_use_absolute_offsets_in_each_timebase"
      },
      {
        "job_id": "20261219T154322Z_6a46761a0a17_tl4779-3fb159847-match",
        "name": "tl4779-3fb159847-match",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 460.244,
        "log": "[local path]",
        "log_excerpt": "vice_box_geometry': 3, 'use_center_course': 3, 'extrapolate_last_flight': 2, 'project_to_diagonal_half': 2, 'opponent_half_geometry': 2, 'nearest_stable_roster': 2, 'out_call_followed_by_serve': 1, 'prefer_opponent_reply': 1, 'use_annotated_ground_contact': 1, 'clip_serve_order': 1, 'first_adopted_bounce': 1, 'own_court_bounce_failure': 1, 'exclude_disputed_landing': 1, 'count_probable_serve': 1})"
      }
    ]
  }
}