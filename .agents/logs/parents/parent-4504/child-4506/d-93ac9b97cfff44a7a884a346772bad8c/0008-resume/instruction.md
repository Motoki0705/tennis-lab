## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 4533}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "d6a393466929283ab156f08c4813f02264ca21ae",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B2",
      "detail": "src/tennis_web/backend/snapshots.py:84-105は未アーカイブの最大IDを選択します。backend/matches.py:674-690は保存方針のbest_estimateをread_statistics_tablesに渡していません。analytics/db/statistics.py:273-274で方針不一致となり、同ファイル328-370の再利用処理によりstrict再実行でも復旧しません。後続のWeb切り替え機能とは別に、既存の閲覧経路が停止する問題です。",
      "failure": "Webは最新の最善推定世代を選び、その入力をstrictとして読み直すため、方針の不一致で409 metrics_staleになります。両世代のデータは残りますが、同じ入力でstrictを再生成しても既存IDが再利用され、最新世代の選択は変わりません。最善推定の追加前のDBを別途利用するか、読み取り側の修正が必要です。",
      "prs": [
        4533
      ],
      "title": "最善推定を後から保存すると共存しているstrictも既存Webから閲覧できない",
      "trigger": "Webで閲覧できる同一試合のDBに、READMEの手順どおりstrict、最善推定の順でmetrics generateを実行し、試合詳細を開く。追加の障害は不要です。",
      "parent_reason": "既存の Web の閲覧経路が、最善推定を保存しただけで止まる。これは #4512 の切り替え機能とは別の後退である。Web の既存の経路が strict の世代を明示して選ぶように直し、最善推定の世代があっても strict を表示し続けることをテストで示す。黙って最善推定に切り替えない。最善推定の表示と切り替えは #4512 で扱う。"
    },
    {
      "id": "B3",
      "detail": "src/tennis_scene/analytics/statistics_inputs.py:762-768で打点をcertainに変更し、statistics_outcomes.py:309-335で隣接打点の役割と直前打球の結果を決定します。一方、statistics_inputs.py:564-568のContact.estimatesには当該打点自身の推定しか入りません。statistics.py:1407-1423,1452-1456,1493ではAを他主体として除外し、B自身の推定だけを付与します。500-510,640でそのまま件数とexact判定が決まります。役割や結果を成立させた隣接打点の根拠も伝播させる必要があります。",
      "failure": "直前の打点を採用したことでBの打点がrallyとして集計可能になりますが、Bのshot.countは推定入力0件のexactになり得ます。推定に依存して保留が解消したことが利用者に伝わりません。再生成しても同じ結果です。",
      "prs": [
        4533
      ],
      "title": "推定した打点から決まる別の打点の役割に推定根拠が引き継がれない",
      "trigger": "GTの確定ポイントに、Aのprobableの非サーブ打点と、その後のBのcertainの非サーブ打点を置き、両方の帰属を確定し、ほかの打点がない状態で最善推定を集計する。追加の障害は不要です。",
      "parent_reason": "受入条件 3「各セルに推定で埋めた入力の数が残る」と、親の合意「推定値に印を付ける」に関わる。推定した打点によって別の打点の役割や直前の結果が決まる場合は、その推定入力を依存するセルにも引き継ぐ。指摘の再現条件でテストする。"
    },
    {
      "id": "B4",
      "detail": "src/tennis_scene/analytics/serve_analysis.py:179-208は系列の値をEstimatedInputにしますが、statistics.py:1126-1136は除外されたSampleを根拠の付与前に返します。1146-1152の除外条件は推定したserver、side、point_outcomeに依存します。README.md:318-322の母集団判定にも根拠を引き継ぐ契約に反します。tests/unit/tennis_scene/analytics/test_serve_analysis.py:419-461は条件に一致するセルだけを検査しています。",
      "failure": "strictのhuman_score_not_confirmedがoutside_serve_conditionやother_service_teamによる除外に変わりますが、その判断に使った系列の得点根拠はセルから消えます。ほかに推定入力がなければ件数は0になり、母集団を決めた推定を追跡できません。",
      "prs": [
        4533
      ],
      "title": "推定得点でサーブを母集団から除外したセルに根拠が残らない",
      "trigger": "人の得点確認がなく、系列からAのサーブ、deuce、失点と推定できる有効なサーブを最善推定で集計し、Aのdeuce・得点時のセルやBのサーブセルを確認する。追加の障害は不要です。",
      "parent_reason": "受入条件 3 と README の契約（母集団の判定に使った推定も残す）に反している。推定した得点で母集団から除外した場合も、その推定入力をセルに残す。指摘の再現条件でテストする。"
    },
    {
      "id": "B5",
      "detail": "src/tennis_scene/analytics/statistics_inputs.py:750-761で作る区間のEstimatedInputは、db/statistics.py:979のレポート全体にのみ出力されます。statistics_outcomes.py:126-159,197-206では区間内の欠測を解消した場合にcoverage_estimatesへ何も追加しません。statistics.py:1278-1298のラリー集計は打点自身の推定だけを収集します。追加テストtest_statistics_estimates.py:92-114は区間と打球結果を確認していますが、セルを破棄しているため、この欠落を検出できません。",
      "failure": "strictで未解決だったラリー接触数が確定しても、区間の推定根拠がセルに付かず、推定入力0件のexactになり得ます。レポート全体には区間が残りますが、どのセルがその判定に依存したかを識別できません。",
      "prs": [
        4533
      ],
      "title": "非アクティブ区間で解消したカバレッジ保留がセルの推定入力に残らない",
      "trigger": "確定した有効サーブと返球の間に注釈不能区間があり、その区間全体を全カメラがno_active_ballと記録している、ほかに欠測のないGTポイントを最善推定で集計する。追加の障害は不要です。",
      "parent_reason": "受入条件 3 に関わる。非アクティブ区間でカバレッジの保留を解消したら、その区間の推定入力（coverage_estimates）を、依存するセルに残す。セルを確かめるテストにする。"
    },
    {
      "id": "B6",
      "detail": "src/tennis_scene/analytics/ingest/match_reader.py:145-146は新規取込時に区間を追加しますが、ingest/store.py:279-299,311-358では取込定義と識別子が従来どおりで、既存行のクリップを更新しません。annotated_sequenceもingest/sequence_store.py:390-392,415-425,487-489,538-563で同じ入力の既存行を再利用します。statistics_inputs.py:796-801は未収録と区間なしを区別できません。取込定義の更新や明示的な移行と、未収録を検出する仕組みが必要です。",
      "failure": "既存の取込行が再利用され、区間情報が欠けたまま、区間が存在しないものとして処理されます。該当区間の打点を数えるなどの誤結果が警告なしに発生します。READMEの再取込手順では解消せず、新規DBでの取込なら区間を保存できます。",
      "prs": [
        4533
      ],
      "title": "旧版で取り込んだ試合は再取込してもno_active_ball区間を取得できない",
      "trigger": "全カメラがno_active_ballと記録した区間を含む試合をmainで取り込み、更新後に同じDB・同じ入力で再取込して最善推定を生成する。追加の障害や競合は不要です。",
      "parent_reason": "repo の静かなフォールバックの禁止に反する。区間の情報が収録されていないことと、区間がないことを区別する。旧版で取り込んだ行を最善推定で読むときは、明示的に止めるか、取込定義を更新して取り直させる。テストで示す。"
    },
    {
      "id": "B7",
      "detail": "src/tennis_scene/analytics/statistics_inputs.py:758-761,857-864はイベントと試行を除外しますが、statistics.py:2182-2185,2275-2279は元のtablesからSequenceRatePopulationを構築します。statistics_sequence.py:126-132,234-282,54-80は未加工のmatch_sequence_options.evidence.servesを使い、除いたイベントIDを確認しません。既存のtest_sequence_postgres.py:1026-1145が検証する候補結果の経路にも、非アクティブ区間の条件を適用する必要があります。",
      "failure": "打点一覧と共通のサーブ試行から除いた接触が、serve.first_in_rateなどの候補結果や区間推定には残ります。例えば唯一の第1サーブがinの候補なら、除いた打点を根拠にwonが残ります。同じ出力内で接触の有無が矛盾し、警告は出ません。",
      "prs": [
        4533
      ],
      "title": "annotated_sequenceのサーブ率がプレー外の打点を系列候補から再利用する",
      "trigger": "全カメラが非アクティブとしたフレームのサーブが、保存済みの支持された系列候補に番号・結果付きで含まれる状態で、annotated_sequenceの最善推定を生成する。追加の障害は不要です。",
      "parent_reason": "同じ出力の中で、打点の有無が食い違う。プレー外として除いた打点を、系列候補（annotated_sequence のサーブ率と区間推定）でも同じく除く。指摘の再現条件でテストする。"
    },
    {
      "id": "B8",
      "detail": "src/tennis_scene/analytics/statistics_inputs.py:1034-1044の排他検査はpractical_inputの入口にあります。772-807の既存reading受け取り経路はfacts/statistics_reading.py:65-68に保持されるpolicyを検査しません。statistics.py:1937-1945も再利用入力のbest_estimateの一致しか検査しません。共通の入力結合時に排他を検査し、既存readingの再利用を含む拒否テストを追加する必要があります。",
      "failure": "同時指定が拒否されず、fact policyで採用した予測と最善推定の規則を混ぜた実用集計が生成できます。最善推定だけの結果として扱われ、方針の混在を知らせるエラーがありません。CLIとgenerate_statisticsの直接指定では拒否されます。",
      "prs": [
        4533
      ],
      "title": "既存のStatisticsReadingを渡すPython経路でfact policyと最善推定を併用できる",
      "trigger": "fact policy付きのpractical_inputからreadingを取得し、statistics_inputにそのreadingとbest_estimate=TrueのInputPolicyを渡す。返された入力をaggregate_statisticsのpracticalに指定する。追加の障害やオブジェクトの改変は不要です。",
      "parent_reason": "fact policy と最善推定は併用しないという契約が、Python の経路で破られる。入力を結合する共通の場所で排他を検査し、既存の reading を再利用する経路の拒否テストを足す。"
    }
  ],
  "wait_result": {
    "kind": "local",
    "jobs": [
      {
        "job_id": "20261212T164922Z_a2bdbd771929_p4506-r2-prepush",
        "name": "p4506-r2-prepush",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 272.557,
        "log": "[local path]",
        "log_excerpt": "tests/e2e/development/test_sync_github_labels.py ....................... [ 76%]\n..................                                                       [ 81%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 81%]\ntests/e2e/development/test_precommit.py ...                              [ 82%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 82%]\ntests/e2e/development/test_license_documents.py ........................ [ 89%]\n.......                                                                  [ 91%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 373 passed in 267.67s (0:04:27) ========================\nPre-push pytest exited 0 in 272.40s"
      },
      {
        "job_id": "20261212T164922Z_7ba606ba4ba1_p4506-r2-analytics",
        "name": "p4506-r2-analytics",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 181.762,
        "log": "[local path]",
        "log_excerpt": "============================= 909 passed in 50.43s =============================\n================== 31 passed, 4 warnings in 115.54s (0:01:55) =================="
      },
      {
        "job_id": "20261212T164923Z_ac4897b5b32e_p4506-r2-web",
        "name": "p4506-r2-web",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 154.855,
        "log": "[local path]",
        "log_excerpt": "======================== 49 passed in 136.32s (0:02:16) ========================"
      },
      {
        "job_id": "20261212T164923Z_2b61734fe5b1_p4506-r2-strict",
        "name": "p4506-r2-strict",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 1203.843,
        "log": "[local path]",
        "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit)\n./src/tennis_scene/analytics/db/migrations/env.py:30: SAWarning: Can't validate argument 'dialect_options'; can't locate any SQLAlchemy dialect named 'dialect'\n  context.run_migrations()\n{\"clip_count\": 69, \"estimation_mode\": \"strict\", \"fact_policy_selection\": \"strict\", \"fact_policy_sha256\": null, \"mode\": \"annotated_sequence\", \"snapshot_count\": 3304, \"statistics_version\": \"analytics_statistics.v20\", \"status\": \"complete\"}\n, \"generation\": \"d81ba800101d6ca89d37576c06113a79134b953e4dd865daf0364d798095f7a7\", \"held\": 2777, \"kind\": \"strict\", \"manifest\": \"d2814e8bcf0b7918a311b9922df2e884783fad0b1f136127a6615d3ebe948e2d\", \"seconds\": 1041.5, \"snapshot_rows\": {\"d81ba800101d6ca89d37576c06113a79134b953e4dd865daf0364d798095f7a7\": 3304}, \"source\": \"76680ebb3d13499197fc39571bece66080244836\", \"version\": \"analytics_statistics.v20\"}"
      },
      {
        "job_id": "20261212T164923Z_bcb5056c0b99_p4506-r2-best",
        "name": "p4506-r2-best",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 1266.141,
        "log": "[local path]",
        "log_excerpt": "ff1e7ddbf4949f498882488d9be5\": 3304}, \"source\": \"76680ebb3d13499197fc39571bece66080244836\", \"target_holds\": {\"contact_not_certain\": 0, \"error_assessment_undetermined\": 0, \"human_score_not_confirmed\": 0, \"landing_line_call_unknown\": 0, \"point_contact_annotation_uncertain\": 0, \"point_contact_coverage_gap\": 0, \"serve_contact_uncertain\": 0}, \"traced_cells\": 1988, \"version\": \"analytics_statistics.v20\"}"
      }
    ]
  }
}