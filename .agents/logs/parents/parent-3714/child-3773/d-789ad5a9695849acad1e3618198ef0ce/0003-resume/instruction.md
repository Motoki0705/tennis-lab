## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 3828}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "fd9c8b483f2e963376cc9ccee5808c4e9b25e7d9",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B1",
      "prs": [
        3828
      ],
      "title": "軌道フィットの保留に、判定が比較した時刻と速度の値が残らない",
      "detail": "`trajectory_time_unresolved` は `src/utils/physics/ball/localization.py:230–246, 249–289` で、生の `time_sigma` が上限を超えるか、正規化した `velocity_change` が下限を割ると発火します。保存する `EventEstimate` には両方の比較値がなく、`time_error_s` は探索窓で上限をかけ、端の補正も加えた別の値です。したがって、生の `time_sigma` が0.070秒を超えていても、由来に載る時刻誤差は0.070秒以下になり得ます。`geometry.py:867–901` と `facts/observation_origins.py:133–142, 199–217` はこの保存内容と閾値を転記するため、台帳からどちらの条件が発火したか確認できません。#3829 の比較記録では両構成にこの理由が出現していますが、`verify.py` の由来検査は観測欄の存在を確認するため、この欠落を検出しません。"
    },
    {
      "id": "B2",
      "prs": [
        3828
      ],
      "title": "Auto のサーバー保留が、別の判断である勝者保留の原因に集計される",
      "detail": "サーブ側とフレームが分かっていても、その位置を覆うペア区間が0件なら、`point_outcome/rule_evidence.py:49–63, 73–91` はサーバーの A/B を `court_pair_unresolved` で保留します。同じ点の勝者がライン際で `near_line` なら、`facts/point_origins.py:74–92, 316–317, 342–385` はサーバーの由来にも局所勝者の `near_line` を入れ、`upstream` が埋まったため実際の役割判定の理由を加えません。該当するペア行がない場合、`facts/outcomes.py:176–195` の依存からも補えず、`facts/audit.py:263–288` はサーバーの保留を `near_line` 群に数えます。同じ原因選択で、系列全体が `one_point_per_clip_infeasible` として保存された行も、候補が空なので `local_outcome_unobserved` 群に入ります。後者の実際の理由は `point_outcome/sequence/projection.py:365–389` に残っています。"
    },
    {
      "id": "B3",
      "prs": [
        3828
      ],
      "title": "Auto の得点系列を止めた空クリップが由来と場面データから落ちる",
      "detail": "観測境界モードでポイントが0件のクリップがあると、`point_outcome/auto_score.py:274–286` はその欠落理由を得点系列に渡し、`ingest/auto_store.py:259–267` は原因をクリップのメタデータに保存します。後続の局所勝者が確定していても、`point_outcome/score_candidates.py:157–175` により得点は `score_chain_interrupted` になります。`facts/point_origins.py:367–385` は後続を `score_uncertainty_propagated` と記録するだけで停止元を参照せず、`facts/score_points.py:24–36, 61–98` はポイント行のないクリップを場面索引から飛ばします。利用者は前後参照をたどっても中断の理由に到達できません。提出した Auto 比較は oracle 境界で、追加の波及テストは reviewed_sequence のポイント行を使うため、この経路を通りません。"
    },
    {
      "id": "B4",
      "prs": [
        3828
      ],
      "title": "排他的な開始候補が、場面データで前後の別ポイントとしてつながる",
      "detail": "`bounded_single_point` では1クリップに得点遷移が1つですが、開始イベントが複数残れば `point_outcome/sequence/projection.py:438–470` は開始候補ごとに投影行を作ります。`facts/score_points.py:61–98` は同じ run の全投影行を開始フレームで並べて直結するため、例えば同一クリップの開始候補 A から `next_point_id` をたどると、同じ点の排他的な開始候補 B が次の得点として表示されます。#3773 が求める系列上の前後関係に反します。`test_projection.py:1131–1174` は別クリップと別 run を使い、#3829 の `verify.py` はリンクの相互性と run の一致を調べるため、同一クリップ内の誤接続を検出しません。"
    },
    {
      "id": "B5",
      "prs": [
        3828
      ],
      "title": "明治 V6 の再取り込みが、作成したコンテナとボリュームの同一性を維持しない",
      "detail": "`scripts/prepare_meiji_v6_analytics.sh:13–18, 36–44` は名前の空きを先に調べますが、その後に同名ボリュームが作られると `docker volume create` は既存ボリュームを返し、スクリプトはそのまま PostgreSQL を起動します。所有者検査は起動後の `build-v6.sh --prepare` にあります。また、起動時のコンテナ ID を捨て、`prepare_meiji_v6_analytics.sh:50–64` は reviewed の準備後に名前で `CREATE DATABASE` を実行します。この間に同名の別コンテナへ置き換わり、同じビルダーロールと開発 DB があれば、そちらに DB を作成できます。Auto 側の CLI は先に取得したポートを使うため、SQL と CLI の対象も分かれ得ます。`bash -n` は通過しましたが、専用 DB に限定する条件はこれらの経路で成立しません。"
    }
  ],
  "wait_result": {
    "kind": "local",
    "jobs": [
      {
        "job_id": "20261207T204344Z_e8ddc6feb3a6_meiji-v6-3773-repair-prepare",
        "name": "meiji-v6-3773-repair-prepare",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 1764.745,
        "log": "[local path]",
        "log_excerpt": "  \"ingest_run_id\": 1\n}\nauto-gt-upgrade\nauto-gt-schema\n./src/tennis_scene/analytics/db/migrations/env.py:30: SAWarning: Can't validate argument 'dialect_options'; can't locate any SQLAlchemy dialect named 'dialect'\n  context.run_migrations()\nauto-ingest\ngt-ingest\ngt-hitter\ngt-geometry\ngt-identity\ngt-outcome-gt"
      },
      {
        "job_id": "20261207T204835Z_b0c3790f8c7f_prepush-3773-blockers",
        "name": "prepush-3773-blockers",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 255.324,
        "log": "[local path]",
        "log_excerpt": "..............................                                           [ 61%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 63%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 78%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 296 passed in 250.36s (0:04:10) ========================\nPre-push pytest exited 0 in 255.15s"
      }
    ]
  }
}