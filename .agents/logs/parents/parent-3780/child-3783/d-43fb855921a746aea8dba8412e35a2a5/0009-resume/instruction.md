## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 3820}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "5b4147ffde7e2e713bf4a0617fab685cb83b3c66",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B1",
      "prs": [
        3820
      ],
      "title": "移行済みイベントJSONの54ファイルに旧版名が残る",
      "detail": "実データ69ファイルを読み取り専用で走査し、`clip_000.json` など54ファイルの `notes` に旧版名 `multiview-v2` が計56回残っていることを確認しました。#3821 の `migrate_annotations.py:282` が旧注記をそのまま保存し、`compare_events.py:78` も元の注記との完全一致を要求します。再変換しても版名が残り、`src/tennis_scene/ball_events/annotation.py:247` から再構成のイベント証拠にも渡ります。保存JSONから版名を除く条件に違反します。",
      "related_prs": [
        3821
      ]
    },
    {
      "id": "B2",
      "prs": [
        3820
      ],
      "title": "通常のCodexボール注釈経路が共通形式を出力・再読込しない",
      "detail": "`ball_detection.method=gpt_annotation` で登録済みクリップの注釈が完了しても、`src/tennis_scene/pipeline/orchestration/orchestrator.py:325` と `:340`–`:358` は従来のカメラ別注釈を読み、`pipeline/imports/video_ball_annotations.py:104` の専用読込で三角測量へ渡します。`export_video_ball_positions` の呼び出しはテストにしかなく、通常実行では `ai_annotation/ball_positions/clip_NNN.json` が生成されません。単体テストで変換関数を直接呼ぶ往復は、Codex経路も共通形式を書き出し、同じ読み手へ渡すという #3783 の合意を検証していません。"
    },
    {
      "id": "B3",
      "prs": [
        3820
      ],
      "title": "外部ボール座標を別カメラの幾何に渡せる",
      "detail": "移行済み外部注釈と同様に `source` が `null` の状態で、`cam0` と `cam1` のストリームを取り違えると、`input_file` に逆のカメラ名が残っていても `src/tennis_scene/ball_positions.py:153`–`:179` は通過します。`pipeline/imports/external_ball_update.py:261` の読込後、`:359`–`:361` が座標を誤ったカメラの幾何で三角測量します。旧 `external_ball_positions.py:106`–`:110` はこの不一致を拒否していました。削除された `test_external_ball_positions.py` に逆カメラのファイル名を拒否するケースがあり、置換後の境界値テストと実データ一致検証ではこの回帰を検出できません。"
    },
    {
      "id": "B4",
      "prs": [
        3820
      ],
      "title": "終了原因の評価が旧V4の注釈と評価分割を要求する",
      "detail": "`src/tennis_scene/analytics/point_outcome/sequence/meiji.py:350`–`:360` は、公開再構成V6を読み込んだ後も、終了原因を採点するために別途 `benchmarks/multiview-v4` を開きます。`:296`–`:298` はそのV4の分割を採点に使用します。V6と新配置を残して旧V4を外すと評価が停止し、`evaluation/splits.json` の所属を変更しても採点対象は旧分割のままです。`test_evaluate_confirmation.py:80`–`:93` の必須引数の検査は維持されていますが、`:170`–`:177` は観測を開いた時点で止まり、`:193`–`:204` は評価本体を置き換えるため、新配置からの採点や参照ダイジェスト不一致の拒否を検証していません。"
    },
    {
      "id": "B5",
      "prs": [
        3820
      ],
      "title": "選手IDの版別注釈ビルドと旧参照の読込が残る",
      "detail": "`src/tennis_scene/player_identity/meiji_tracking_identity.py:140`–`:154` は旧V4用の参照正解を固定ハッシュで読み、`:273`–`:317` と `:396`–`:409` はそれを旧追跡から付け替えて `multiview-v6` 名義の派生注釈を生成します。公開済み再構成の読取に加えて、削除対象の注釈生成が `src` に残っています。新しい `evaluation/player_identity.json` の読み手はテストからしか呼ばれず、`analytics/player_observations/audit.py:519`–`:532` の選手参照も旧V4・V5の対応を使います。旧注釈を撤去すると該当評価は止まり、新配置の参照正解には切り替わりません。"
    },
    {
      "id": "B6",
      "prs": [
        3820
      ],
      "title": "既存Web用DBに合成済み終了原因を再取り込みできない",
      "detail": "移行前と #3820 の実DB出力では、取り込み結果のIDと結果SHA-256が同じで、どちらもGT版は `2` ですが、GTダイジェストとアダプター版が異なります。既存DBで `build-v6.sh:111`–`:125` を再実行すると、`src/tennis_scene/analytics/db/outcome_gt.py:445`–`:485` が同じ取り込み・同じGT版の行に衝突し、内容差として `Stored outcome GT of the same version differs` で停止します。同じDBで後から人の訂正を反映する場合も同じ拒否に当たります。#3803 で確認した既存DBの再実行契約を、旧 `test_replay_fixed_gt_across_verified_match_migration` の削除後に引き継ぐ検証がありません。提出済みの専用DB照合は空のDBを作るため、この経路を通りません。",
      "related_prs": [
        3803
      ]
    },
    {
      "id": "B7",
      "prs": [
        3820
      ],
      "title": "レビュー時の映像やイベント証拠が変わっても既存レビューを適用する",
      "detail": "クリップID・FPS・フレーム数・カメラ名を維持して映像を差し替えると、`src/tennis_scene/human_annotation/point_outcome_review/__init__.py:67`–`:82` はメディアのハッシュ値を照合せず、差し替え後の映像でレビュー画面を作ります。`point_outcomes.py:80`–`:102` が照合するのは直前の終了原因行だけなので、イベント証拠や `media_sha256` が変わっても行が同じなら既存レビューを適用します。analyticsの `ground_truth.py:155`–`:168` もメディアのハッシュ値を比較しません。ハッシュ不一致の単体テストは前段レビューの欠落を検出しますが、映像や証拠が差し替わった状態を検出しません。"
    },
    {
      "id": "B8",
      "prs": [
        3820
      ],
      "title": "レビュー画面がanalyticsで拒否される訂正を保存する",
      "detail": "保留のないポイントで「返球なし」を選び、詳細に `返球なし`、根拠に任意の非空文字列を入力すると、`src/tennis_scene/human_annotation/web/static/point_outcome.html:125`–`:141` は訂正を追加し、`:157`–`:164` でJSONをダウンロードします。`analytics/point_outcome/ground_truth.py:335`–`:344` が許す詳細は `serve_ace` または `rally_untouched` だけなので、そのJSONを試合に置くと終了原因の取り込み全体が失敗します。提出されたブラウザ検証は確認操作とJSON出力までで、訂正を保存して取り込む往復を通していません。"
    },
    {
      "id": "B9",
      "prs": [
        3820
      ],
      "title": "サービス観測を固定のレビュー回と終了原因の特例で上書きする",
      "detail": "実データ `clip_041` では、AI側のサービス観測は `e001=unknown` のみで、人の訂正は `e001`・`e011` を2回のフォルトとしています。`src/tennis_scene/analytics/db/outcome_gt.py:241`–`:249` はGT版2の人手訂正かつダブルフォルトの場合だけ、試行結果を観測辞書へ上書きします。一方、`analytics/point_outcome/sequence/meiji.py:365`–`:376` は第1回レビュー時点との差で、変更したポイントの全試行を観測へ置き換えます。どちらも `serve_evidence.py:89`–`:95` に視覚観測として渡します。このため、同じ人手訂正でも採点は観測済みとし、DB取り込みはダブルフォルト以外で元観測との不一致をエラーにする場合があります。レビューに記録された訂正と観測の由来を、両経路で同じ規則から決められていません。",
      "related_prs": [
        3821
      ]
    }
  ],
  "wait_result": {
    "kind": "local",
    "jobs": [
      {
        "job_id": "20261207T192426Z_d405b91d131e_annotation-repair-final-prepush",
        "name": "annotation-repair-final-prepush",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 358.469,
        "log": "[local path]",
        "log_excerpt": "..................                                                       [ 77%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 77%]\ntests/e2e/development/test_precommit.py ...                              [ 78%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 84%]\n.......                                                                  [ 85%]\ntests/e2e/development/test_readme_layout.py ............................ [ 92%]\n.....                                                                    [ 93%]\ntests/e2e/development/test_ci_test_lanes.py ............................ [100%]\n\n======================= 425 passed in 274.94s (0:04:34) ========================\nPre-push pytest exited 0 in 280.05s"
      },
      {
        "job_id": "20261207T192426Z_054c9b41b350_annotation-repair-final-pytest",
        "name": "annotation-repair-final-pytest",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 278.836,
        "log": "[local path]",
        "log_excerpt": "........................................................................ [ 92%]\n....................................................................     [100%]\n============================= slowest 8 durations ==============================\n19.83s call     tests/integration/tasks/annotation/test_scene_workflow.py::test_blank_cli_pins_policy_runs_isolated_condition_and_reports_without_publication\n11.84s call     tests/integration/tennis_scene/test_annotated_sequence.py::test_ablation_keeps_references_out_of_player_and_graph_inference\n7.62s call     tests/unit/tennis_scene/analytics/point_outcome/sequence/test_baseline.py::test_joint_reference_changes_only_scoring_and_development_omits_test\n7.23s call     tests/unit/tennis_scene/analytics/point_outcome/sequence/test_degradation.py::test_eligibility_draw_and_both_methods_finish_before_reference_read\n5.83s call     tests/integration/tasks/annotation/test_scene_workflow.py::test_optional_publication_and_receipt_interruption_resume_only_publication[True]\n3.76s call     tests/unit/tennis_scene/analytics/outcome_gt/test_auto_boundary.py::test_auto_entries_exist_and_never_import_the_outcome_gt\n3.63s call     tests/integration/tasks/annotation/test_scene_workflow.py::test_optional_publication_and_receipt_interruption_resume_only_publication[False]\n2.03s call     tests/integration/tennis_scene/test_external_ball_update.py::test_external_ball_swaps_both_pointers_and_reuses_the_saved_scene[fallback]\n======================== 860 passed in 70.39s (0:01:10) ========================"
      },
      {
        "job_id": "20261207T192426Z_9c97ba9e6376_annotation-repair-final-postgres",
        "name": "annotation-repair-final-postgres",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 249.337,
        "log": "[local path]",
        "log_excerpt": "platform linux -- Python 3.11.15, pytest-9.2.0, pluggy-1.6.0\nrootdir: [local path] pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 14 items\n\ntests/integration/tennis_scene/analytics/test_outcome_gt_postgres.py ... [ 21%]\n......                                                                   [ 64%]\nsrc/tennis_web/tests/test_sequence_api.py ....                           [ 92%]\ntests/integration/tennis_scene/analytics/test_postgres.py .              [100%]\n\n================== 14 passed, 2 warnings in 79.12s (0:01:19) ==================="
      }
    ]
  }
}