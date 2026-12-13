## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 4605}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "c9229c943a8f5408bda29c7fef433ccc32f9c519",
  "blocker_round": 2,
  "blockers": [
    {
      "id": "R2-B1",
      "prs": [
        4605
      ],
      "title": "推定用の観測を追加すると既存の strict 世代と選手位置の指紋が変わる",
      "trigger": "現在のv20で統計を保存済みの試合に対し、同じ入力とプロファイルで幾何を再抽出し、既存行に estimation_support を追加する。その後、既存IDの根拠照会または reviewed_sequence の統計再生成を行う。追加の障害や競合は不要です。",
      "failure": "幾何行IDは維持されますが、既存の strict スナップショットは入力不一致として根拠照会を拒否されます。さらに、保存済みの選手位置が新しい指紋で検索されるため、再集計しても position.zone_share が警告なく消えます。元の行は残り、positioning と統計の再生成で復旧できますが、既存の統計IDは再利用されません。",
      "detail": "geometry.py:1170-1171 が全モード共通のS4行に観測を追加します。db/statistics.py:90-105,225-251 は quality_json 全体をハッシュに含め、255-258,767-769 は同じ処理を選手位置にも使用します。db/positioning.py:29-43 は指紋の一致する行だけを返し、statistics.py:2291-2298 は空なら指標を生成しません。根拠照会の拒否は db/statistics.py:1352-1361 です。提出済みの初回比較ログでも main の世代は2c11bd20、実装側は64046997で異なります。今回のPostgreSQLテストは行IDと追加観測を検査しますが、指紋と既存位置の再利用は検査していません。strict と positioning の指紋から推定専用フィールドを除外する必要があります。"
    },
    {
      "id": "R2-B2",
      "prs": [
        4605
      ],
      "title": "プレー外として除いたバウンドをS4の補間で復活させる",
      "trigger": "打点が10フレーム、バウンドが31フレームの打球で、20・31・32フレームの3Dが欠測し、全カメラの inactive_ball_intervals が [31,33) を含む状態で最善推定を生成する。30・33フレームには有効な3Dがあるものとします。追加の障害は不要です。",
      "failure": "注釈の読み取りでは31フレームの接触を除外しても、幾何の読み取りはそのバウンドを補間し、着地位置やライン判定を分母に採用します。プレー外の接触を使ったことはセルに表示されず、再実行でも同じ結果になります。親の「プレー外・接触なし」という合意に反します。",
      "detail": "statistics_inputs.py:787-807,833-851 は非アクティブ区間内のイベントを除きますが、512-520 の estimate_geometry には除外情報を渡していません。geometry.py:1030-1050 は元のイベント列からバウンドの根拠を作り、statistics_geometry.py:175-194 がそのまま着地に復元します。test_statistics_geometry.py:223-241 の数値例にこの区間を加えても、30・33フレームから計算される位置は同じ (3.35, 6.7) m です。#4533 の非アクティブ区間のテストと今回の着地復元テストを接続する必要があります。"
    },
    {
      "id": "R2-B3",
      "prs": [
        4605
      ],
      "title": "外挿に使う末尾を直後のイベントで一律に切るため、別の飛行区間の速度を使う",
      "trigger": "30fpsで10フレームに打球、20フレームに net_in があり、30フレームまで観測が続いてバウンド前にポイントが切れる入力を最善推定する。または、終了フレーム未確定の打球の次に別ポイントのイベントがある入力を使う。追加の障害は不要です。",
      "failure": "net_in 後の有効な観測を無視してネット接触前の速度を外挿します。逆にポイント境界が未確定の場合は、次のポイントの直前までの帰属不明な観測を前の打球に使えます。どちらも通常の外挿として記録され、誤った着地区分やライン判定を警告なく返します。入力の再処理だけでは解消しません。",
      "detail": "geometry.py:656-718 の着地探索は net_in を越えて継続し、407-418 は別ポイントとの間を帰属不能とします。一方、1027-1029,1051-1055 は直後のイベントのフレームだけで末尾を決めます。独立計算で、打者が−Y側、X=0、18・19フレームの (Y,Z) が (−2,1.07),(−1,1.07)、29・30フレームが (1.8,0.5),(2,0.4) m の場合、実装の外挿は Y=12.303 m でロング、実際の末尾2点では Y=2.602 m でインです。既存の飛行区間とポイント境界の判定を再利用すべきです。"
    },
    {
      "id": "R2-B4",
      "prs": [
        4605
      ],
      "title": "接地解が存在しない末尾観測から架空の着地を生成する",
      "trigger": "point_truncated の末尾2点が有効な有限値で、例えば30fps、ボール半径0.033 m、最後の2点の高さが0 mと0.01 mである入力を最善推定する。追加の障害や競合は不要です。",
      "failure": "重力下でボール中心が半径の高さに達しない軌道でも、実装は着地時刻と座標を生成します。外れ値を補正したことや接地解がないことは利用者に伝わらず、着地依存の統計に値が入ります。再実行では復旧しません。",
      "detail": "statistics_geometry.py:141-150 は最後の高さと半径の差を max(0.0, …) で切り上げます。独立計算では例の終端鉛直速度は0.1365 m/s、最高到達高度は約0.01095 m、接地方程式の判別式は−0.43263です。実装は約0.02783秒後にZ=0.033 mの着地を返します。geometry.py:198-218 は有効な有限値を許容するため、この入力は到達可能です。物理的な解がない場合は保留を残す必要があります。"
    },
    {
      "id": "R2-B5",
      "prs": [
        4605
      ],
      "title": "飛行途中の欠測だけでも有効なバウンド位置を補間値で置き換える",
      "trigger": "打球からバウンドまでの途中に1フレームだけ欠測があり、バウンドフレーム自体とその両隣は有効な状態で最善推定する。例えばダブルスの着地で30・31・32フレームのXを5.50・5.51・5.55 m、31フレームをバウンドとする。追加の障害は不要です。",
      "failure": "欠測区間から離れた有効なバウンド位置まで両隣の平均に置き換えます。例では半径込みのサイドライン境界5.518 mに対して、実測中心5.51 mならイン、補間後5.525 mならワイドです。利用者には interpolation の記録が残りますが、有効な観測を捨てたことは分かりません。",
      "detail": "geometry.py:703-709 は飛行途中の欠測でも tracking_gap を返し、1000-1003 は有効なバウンド自身を anchor に保存します。しかし statistics_geometry.py:23-29,59-66 は tracking_gap なら無条件に anchor を無視します。153-178 で別途計算した欠測区間の補間結果も着地位置の選択には使いません。test_statistics_geometry.py:223-241 はバウンド自身も欠測する例だけを検証しています。欠測した区間と有効な観測を区別する必要があります。"
    },
    {
      "id": "R2-B6",
      "prs": [
        4605
      ],
      "title": "注釈時刻やイベント順を採用した際の位置補間が推定規則に残らない",
      "trigger": "例えばバウンド31フレームの不確かさを3フレーム、次の打球を34フレームとし、31フレームの3Dだけ欠測、30・32フレームは有効な状態で最善推定する。注釈時刻や接地を採用する他の規則でも、アンカーが欠測していれば同様です。追加の障害は不要です。",
      "failure": "座標は線形補間で求められますが、推定記録には use_annotated_order、use_annotated_frame または use_annotated_ground_contact しか残りません。実測座標を使った場合と補間した場合を判別できず、補間の入力件数も追跡できません。再生成しても同じ記録になります。",
      "detail": "statistics_geometry.py:59-70 は規則を先に決め、anchor がなければ _interpolate を呼んだ後も同じ規則名で1件だけ返します。geometry.py:695-702 は時間窓の重なりを欠測より先に判定するため、例の経路に入ります。test_statistics_geometry.py:244-251 の既存ケースはアンカーがある場合だけです。時刻・順序と座標の決定を別フィールドに記録するなど、実際に使った補間を識別できるようにする必要があります。"
    },
    {
      "id": "R2-B7",
      "prs": [
        4605
      ],
      "title": "重複視点や第2サーブとの不一致で保留したセルから推定根拠が消える",
      "trigger": "同じ打球の重複視点で、片方の観測判定がイン、他方の不確実な判定の中心値がロングとなる入力を最善推定する。または、結果不明の第1サーブの中心値がインで、独立に確認した第2サーブがある状態でGTの幾何参照を併用する。追加の障害は不要です。",
      "failure": "不一致の保留理由は残りますが、その不一致を発生させた中心値の推定入力がセルから欠落します。他に推定がなければ件数は0となり、利用者は推定に依存した保留と判別できません。再実行でも復元されません。",
      "detail": "statistics_line_calls.py:60-61 は視点間不一致で判定と行IDを返さず、statistics_inputs.py:575-584 は採用できた判定の入力だけを集めます。同様に区分の不一致は535-539で bins から外れ、非代表視点の根拠が失われます。第2サーブとの不一致は663-677で判定が保留となり、statistics.py:785-792,1741-1743 で根拠を付けずに返します。1546-1551 の修正は geometry_conflicts_with_shot_outcome だけを特別扱いしています。既存の test_statistics_outcome_gt.py:691-721,756-779 を拡張して、保留の判定に使った推定も検査できます。"
    },
    {
      "id": "R2-B8",
      "prs": [
        4605
      ],
      "title": "着地の復元が重複視点の代表行を変え、速度や高さが推定記録なしで変わる",
      "trigger": "GTで同じ打球を2クリップに収録し、両方の着地が未確定、先の視点の観測速度が25 m/s、後の視点が22 m/sとする。後の視点だけ着地を外挿できる状態で最善推定を生成する。打者と打球種別は確定済みで、追加の障害は不要です。",
      "failure": "着地の復元だけで代表行が後の視点に切り替わり、打球種別別の平均速度が90 km/hから79.2 km/hに変わります。速度自体は観測値なので、着地推定が選択に影響したことが記録されず、推定入力0件の exact になり得ます。代表行の高さやサーブの測定値にも同じ影響があります。",
      "detail": "statistics_inputs.py:505-523,568-590 が復元できた着地を優先して代表行を選びます。statistics.py:1487-1497,1628-1655 は速度・高さの測定にその行を使い、着地推定を引き継ぎません。642行では他の推定がなければ exact になります。着地用の代表行と従来の測定用の代表行を分離するか、代表選択を変えた推定を依存セルに記録する必要があります。"
    }
  ],
  "wait_result": {
    "kind": "local",
    "jobs": [
      {
        "job_id": "20261212T194421Z_51121e5c294d_i4508-r2-regression",
        "name": "i4508-r2-regression",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 1131.601,
        "log": "[local path]",
        "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit, memory_mib: 23552 reserved + 5120 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit, memory_mib: 24576 reserved + 5120 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (memory_mib: 25600 reserved + 5120 requested > 26741 limit)\nlocal_jobs: waiting for local resources (memory_mib: 24576 reserved + 5120 requested > 26741 limit)\n============================= 953 passed in 58.34s =============================\n================== 39 passed, 4 warnings in 140.62s (0:02:20) =================="
      },
      {
        "job_id": "20261212T194421Z_dc029ab70c27_i4508-r2-prepush",
        "name": "i4508-r2-prepush",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 1041.074,
        "log": "[local path]",
        "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 1 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 1 requested > 10 limit, memory_mib: 23552 reserved + 4096 requested > 26741 limit)\n\n======================= 275 passed in 286.39s (0:04:46) ========================\nPre-push pytest exited 0 in 291.33s"
      },
      {
        "job_id": "20261212T194422Z_0994b7315268_i4508-r2-main",
        "name": "i4508-r2-main",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 1878.266,
        "log": "[local path]",
        "log_excerpt": "  \"worktree\": \"[local path]",\n  \"output_root\": \"[local path]",\n  \"mirror_output_root\": null,\n  \"dry_run\": false,\n  \"actions\": [\n    \"link outputs to persistent E: [local path]",\n    \"link data to main checkout\",\n    \"link ckpt to main checkout\",\n    \"link .venv to main checkout\"\n  ]\n}\n{\"kind\": \"main\", \"head\": \"00f77c889a55f9363db5b1227d7d173d9ae47872\", \"seconds\": 1002.22, \"cells\": 3304, \"held\": 2777, \"traced\": 0, \"database\": \"removed\", \"generation\": \"04c43e79b6857efff3b3de0cdeb0af8cd85a0419996c01273cacf77e987c429b\", \"status\": {\"complete\": 160, \"partial\": 679, \"unavailable\": 2465}}"
      },
      {
        "job_id": "20261212T194422Z_a7e9ec11b936_i4508-r2-strict",
        "name": "i4508-r2-strict",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 1837.994,
        "log": "[local path]",
        "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 20480 reserved + 7168 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit, memory_mib: 23552 reserved + 7168 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 20480 reserved + 7168 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit, memory_mib: 24576 reserved + 7168 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 21504 reserved + 7168 requested > 26741 limit)\n499abf5c5f173efc9f2c497a858dd7a9e2614d508e9daf95e77acbbe738', 'best': '08f560d747cbac82585c969b2e346e7fdadd123a879e7b3fb4da26d91178f470', 'positions': '4a9e50f655c20e7c2389dce5b9a3f9fbc27e3a637aba8b45c044fab621199be2'}, 'support_rows': 23, 'heads': ['ba96d293bc33c87fa3f6cc62fb396a6b58efe7a4'], 'strict_using_main_source_head_only': '04c43e79b6857efff3b3de0cdeb0af8cd85a0419996c01273cacf77e987c429b'}\n{\"kind\": \"strict\", \"head\": \"ba96d293bc33c87fa3f6cc62fb396a6b58efe7a4\", \"seconds\": 1022.67, \"cells\": 3304, \"held\": 2777, \"traced\": 0, \"database\": \"removed\", \"generation\": \"912d7499abf5c5f173efc9f2c497a858dd7a9e2614d508e9daf95e77acbbe738\", \"status\": {\"complete\": 160, \"partial\": 679, \"unavailable\": 2465}}"
      },
      {
        "job_id": "20261212T194422Z_b8f49463eeaa_i4508-r2-best",
        "name": "i4508-r2-best",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 2088.487,
        "log": "[local path]",
        "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit, memory_mib: 23552 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit, memory_mib: 24576 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 21504 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (memory_mib: 25600 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (memory_mib: 24576 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 26624 reserved + 6144 requested > 26741 limit)\nlocal_jobs: waiting for local resources (memory_mib: 23552 reserved + 6144 requested > 26741 limit)\n{\"kind\": \"best\", \"head\": \"ba96d293bc33c87fa3f6cc62fb396a6b58efe7a4\", \"seconds\": 1035.46, \"cells\": 3304, \"held\": 950, \"traced\": 2719, \"database\": \"removed\", \"generation\": \"cb2f89828c82ea8b69a32e7167717ef27a33129aed9c3ec1bfdc11b12e4d58a9\", \"status\": {\"complete\": 1464, \"partial\": 312, \"unavailable\": 1528}}\nield\": {\"bin_version\": 0, \"candidate_count\": 0, \"confirmation_evidence\": 0, \"definition_version\": 0, \"denominator\": 0, \"estimate_kind\": 0, \"excluded_by_reason\": 0, \"lower_bound\": 0, \"metric_id\": 0, \"numerator\": 0, \"practical_estimate\": 0, \"resolved_count\": 0, \"source_ids\": 0, \"status\": 0, \"subject_id\": 0, \"subject_type\": 0, \"unknown_by_reason\": 0, \"unknown_count\": 0, \"upper_bound\": 0, \"value\": 0}}\ntarget_holds {} untraced []"
      }
    ]
  }
}