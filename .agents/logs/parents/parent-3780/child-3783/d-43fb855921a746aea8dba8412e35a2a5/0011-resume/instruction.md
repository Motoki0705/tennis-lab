## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 3820}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "0dc500c843000f15b67aba4cc6262d3f1b6d8da6",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B1",
      "detail": "実データ69ファイルを読み取り専用で走査し、`clip_000.json` など54ファイルの `notes` に旧版名 `multiview-v2` が計56回残っていることを確認しました。#3821 の `migrate_annotations.py:282` が旧注記をそのまま保存し、`compare_events.py:78` も元の注記との完全一致を要求します。再変換しても版名が残り、`src/tennis_scene/ball_events/annotation.py:247` から再構成のイベント証拠にも渡ります。保存JSONから版名を除く条件に違反します。",
      "prs": [
        3820
      ],
      "related_prs": [
        3821
      ],
      "title": "移行済みイベントJSONの54ファイルに旧版名が残る",
      "parent_reason": "修正を求める。共有データの `match_001/ai_annotation/ball_events/` の該当ファイルを差し替えてよい（この子が作成した移行先で、移行元の旧配置は変更しない。一時ファイルから原子的に置き換える）。ただし版名の語だけを別の語句へ置き換える方法は採らない。`notes` のうち、旧配置の名前（`multiview-vN`、旧系列名 `video_000`、収録環境名）に触れる文を、句点区切りの文単位で丸ごと削除する。これらは注釈時点で旧配置のファイルと照合できなかったという検証範囲の注記で、移行時に試合内の clip.json・fps・フレーム数・映像ハッシュと照合済みのため古い記述になっている。削除対象の文に出所・検証範囲以外の観察内容が含まれる場合は削除せず、該当クリップと文を needs_parent で返す。`notes` の残りと他の全項目は元と一致させ、イベントの照合（採用620・除外293・判定不能1,885フレーム、内容一致）は `notes` の削除文を除いて元と比較する。記録PRにはクリップ別の削除文数と、削除前後の `notes` のSHA-256を残す。差し替え後に全69ファイルで旧配置の名前が0件であることを確認する。"
    },
    {
      "id": "B5",
      "detail": "`src/tennis_scene/player_identity/meiji_tracking_identity.py:140`–`:154` は旧V4用の参照正解を固定ハッシュで読み、`:273`–`:317` と `:396`–`:409` はそれを旧追跡から付け替えて `multiview-v6` 名義の派生注釈を生成します。公開済み再構成の読取に加えて、削除対象の注釈生成が `src` に残っています。新しい `evaluation/player_identity.json` の読み手はテストからしか呼ばれず、`analytics/player_observations/audit.py:519`–`:532` の選手参照も旧V4・V5の対応を使います。旧注釈を撤去すると該当評価は止まり、新配置の参照正解には切り替わりません。",
      "prs": [
        3820
      ],
      "title": "選手IDの版別注釈ビルドと旧参照の読込が残る",
      "parent_reason": "修正を求める。旧追跡への固定は採らない（旧版の再構成は後続の子で削除するため）。目視の対応確認を追加する作業も行わない。S2打者の目視ラベルは、現行の評価が使っている経路（ラベルの局所トラックIDを旧再構成のトラック軸と人物対応で試合内の選手IDへ変換する `visual_player_references` の結果）で一度だけ変換し、追跡に依存しない評価用の参照（クリップ、イベントID、フレーム、種別、選手ID、視認状態、注記）として `match_001/evaluation/` に保存する。現行評価が選手IDなしとして読み飛ばすラベルは、選手IDを null とし理由を記録して同じファイルに残す。評価はこのファイルを読み、ラベルから選手IDへの変換のために旧版を読まない。検証は、全111件について保存した参照が現行の `visual_player_references` の出力（キーと選手ID、読み飛ばしを含む）と一致すること、選手IDの名前空間が `evaluation/player_identity.json` と同じであること（異なる場合は4人の一対一対応を明示して検証）。新しい追跡のトラック位置との突き合わせは参照の作成条件にしない。旧経路の変換で現行評価の参照を再現できないラベルがあれば、件数と内訳を needs_parent で返す。公開再構成そのものの読み手（スコア・イベント・シーンの読込）の一本化は #3784 の範囲で、この子では変えない。"
    },
    {
      "id": "B7",
      "detail": "クリップID・FPS・フレーム数・カメラ名を維持して映像を差し替えると、`src/tennis_scene/human_annotation/point_outcome_review/__init__.py:67`–`:82` はメディアのハッシュ値を照合せず、差し替え後の映像でレビュー画面を作ります。`point_outcomes.py:80`–`:102` が照合するのは直前の終了原因行だけなので、イベント証拠や `media_sha256` が変わっても行が同じなら既存レビューを適用します。analyticsの `ground_truth.py:155`–`:168` もメディアのハッシュ値を比較しません。ハッシュ不一致の単体テストは前段レビューの欠落を検出しますが、映像や証拠が差し替わった状態を検出しません。",
      "prs": [
        3820
      ],
      "title": "レビュー時の映像やイベント証拠が変わっても既存レビューを適用する",
      "parent_reason": "修正を求める。レビューを映像とイベント証拠に結び付ける形式へ更新し、共有データの `match_001/human_annotation/point_outcome_review.json` を差し替えてよい（この子が作成した移行先で、移行元の旧配置は変更しない。一時ファイルから原子的に置き換える）。差し替え後に、合成結果が最新の確定版と69ポイント・全項目で一致すること、レビューは2回分（1ポイント、37ポイント）のままであること、レビュー担当者の個人名が入らないことを確認する。B1の `notes` の修正でイベント証拠のハッシュが変わる場合は、B1の差し替え後の内容に結び付ける。映像または証拠が変わった場合は既存レビューを適用せずエラーで止める（静かに読み飛ばさない）。記録PRの変換スクリプトと照合結果も同じ形式へ更新する。"
    },
    {
      "id": "B2",
      "detail": "`ball_detection.method=gpt_annotation` で登録済みクリップの注釈が完了しても、`src/tennis_scene/pipeline/orchestration/orchestrator.py:325` と `:340`–`:358` は従来のカメラ別注釈を読み、`pipeline/imports/video_ball_annotations.py:104` の専用読込で三角測量へ渡します。`export_video_ball_positions` の呼び出しはテストにしかなく、通常実行では `ai_annotation/ball_positions/clip_NNN.json` が生成されません。単体テストで変換関数を直接呼ぶ往復は、Codex経路も共通形式を書き出し、同じ読み手へ渡すという #3783 の合意を検証していません。",
      "prs": [
        3820
      ],
      "title": "通常のCodexボール注釈経路が共通形式を出力・再読込しない",
      "previous_fix": {
        "commit": "0dc500c843000f15b67aba4cc6262d3f1b6d8da6",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "登録済みクリップの通常のCodex注釈経路で、共通JSONの作成・再読込と、再構成コンポーネントへの観測の引き渡しを統合テストで確認しました。"
          }
        ]
      }
    },
    {
      "id": "B3",
      "detail": "移行済み外部注釈と同様に `source` が `null` の状態で、`cam0` と `cam1` のストリームを取り違えると、`input_file` に逆のカメラ名が残っていても `src/tennis_scene/ball_positions.py:153`–`:179` は通過します。`pipeline/imports/external_ball_update.py:261` の読込後、`:359`–`:361` が座標を誤ったカメラの幾何で三角測量します。旧 `external_ball_positions.py:106`–`:110` はこの不一致を拒否していました。削除された `test_external_ball_positions.py` に逆カメラのファイル名を拒否するケースがあり、置換後の境界値テストと実データ一致検証ではこの回帰を検出できません。",
      "prs": [
        3820
      ],
      "title": "外部ボール座標を別カメラの幾何に渡せる",
      "previous_fix": {
        "commit": "0dc500c843000f15b67aba4cc6262d3f1b6d8da6",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "sourceがnullでも入れ替えたカメラのファイル名を拒否することを確認しました。外部ボール取り込みの既存保存形式とCLIの統合テストも通過しました。"
          }
        ]
      }
    },
    {
      "id": "B4",
      "detail": "`src/tennis_scene/analytics/point_outcome/sequence/meiji.py:350`–`:360` は、公開再構成V6を読み込んだ後も、終了原因を採点するために別途 `benchmarks/multiview-v4` を開きます。`:296`–`:298` はそのV4の分割を採点に使用します。V6と新配置を残して旧V4を外すと評価が停止し、`evaluation/splits.json` の所属を変更しても採点対象は旧分割のままです。`test_evaluate_confirmation.py:80`–`:93` の必須引数の検査は維持されていますが、`:170`–`:177` は観測を開いた時点で止まり、`:193`–`:204` は評価本体を置き換えるため、新配置からの採点や参照ダイジェスト不一致の拒否を検証していません。",
      "prs": [
        3820
      ],
      "title": "終了原因の評価が旧V4の注釈と評価分割を要求する",
      "previous_fix": {
        "commit": "0dc500c843000f15b67aba4cc6262d3f1b6d8da6",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "旧V4が存在しないフィクスチャで、試合内の分割変更が採点対象に反映されることと、終了原因参照のダイジェスト不一致が拒否されることを確認しました。"
          }
        ]
      }
    },
    {
      "id": "B6",
      "detail": "移行前と #3820 の実DB出力では、取り込み結果のIDと結果SHA-256が同じで、どちらもGT版は `2` ですが、GTダイジェストとアダプター版が異なります。既存DBで `build-v6.sh:111`–`:125` を再実行すると、`src/tennis_scene/analytics/db/outcome_gt.py:445`–`:485` が同じ取り込み・同じGT版の行に衝突し、内容差として `Stored outcome GT of the same version differs` で停止します。同じDBで後から人の訂正を反映する場合も同じ拒否に当たります。#3803 で確認した既存DBの再実行契約を、旧 `test_replay_fixed_gt_across_verified_match_migration` の削除後に引き継ぐ検証がありません。提出済みの専用DB照合は空のDBを作るため、この経路を通りません。",
      "prs": [
        3820
      ],
      "related_prs": [
        3803
      ],
      "title": "既存Web用DBに合成済み終了原因を再取り込みできない",
      "previous_fix": {
        "commit": "0dc500c843000f15b67aba4cc6262d3f1b6d8da6",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "旧アダプターの同版レコードが入った専用PostgreSQLをアップグレードし、旧結果の保持、合成済み結果の追加、再取り込みの冪等性を確認しました。専用DBとWeb APIの14件が合格しました。"
          }
        ]
      }
    },
    {
      "id": "B8",
      "detail": "保留のないポイントで「返球なし」を選び、詳細に `返球なし`、根拠に任意の非空文字列を入力すると、`src/tennis_scene/human_annotation/web/static/point_outcome.html:125`–`:141` は訂正を追加し、`:157`–`:164` でJSONをダウンロードします。`analytics/point_outcome/ground_truth.py:335`–`:344` が許す詳細は `serve_ace` または `rally_untouched` だけなので、そのJSONを試合に置くと終了原因の取り込み全体が失敗します。提出されたブラウザ検証は確認操作とJSON出力までで、訂正を保存して取り込む往復を通していません。",
      "prs": [
        3820
      ],
      "title": "レビュー画面がanalyticsで拒否される訂正を保存する",
      "previous_fix": {
        "commit": "0dc500c843000f15b67aba4cc6262d3f1b6d8da6",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "Chromiumで無効な詳細を拒否し、有効な訂正を保存したJSONがanalyticsの取り込み検証を通ることを確認しました。ブラウザ検証後のコミットで画面と取り込みコードの差分はありません。"
          }
        ]
      }
    },
    {
      "id": "B9",
      "detail": "実データ `clip_041` では、AI側のサービス観測は `e001=unknown` のみで、人の訂正は `e001`・`e011` を2回のフォルトとしています。`src/tennis_scene/analytics/db/outcome_gt.py:241`–`:249` はGT版2の人手訂正かつダブルフォルトの場合だけ、試行結果を観測辞書へ上書きします。一方、`analytics/point_outcome/sequence/meiji.py:365`–`:376` は第1回レビュー時点との差で、変更したポイントの全試行を観測へ置き換えます。どちらも `serve_evidence.py:89`–`:95` に視覚観測として渡します。このため、同じ人手訂正でも採点は観測済みとし、DB取り込みはダブルフォルト以外で元観測との不一致をエラーにする場合があります。レビューに記録された訂正と観測の由来を、両経路で同じ規則から決められていません。",
      "prs": [
        3820
      ],
      "related_prs": [
        3821
      ],
      "title": "サービス観測を固定のレビュー回と終了原因の特例で上書きする",
      "previous_fix": {
        "commit": "0dc500c843000f15b67aba4cc6262d3f1b6d8da6",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "採点とDB取り込みに共通のサービス訂正規則を適用しました。専用PostgreSQLで、ダブルフォルト以外の人手訂正も反映し、元のAI視覚観測と訂正の出所を保持することを確認しました。"
          }
        ]
      }
    }
  ],
  "wait_result": {
    "kind": "local",
    "jobs": [
      {
        "job_id": "20261207T194535Z_6e1a9ef08975_annotation-evidence-prepush",
        "name": "annotation-evidence-prepush",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 264.275,
        "log": "[local path]",
        "log_excerpt": "..................                                                       [ 77%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 77%]\ntests/e2e/development/test_precommit.py ...                              [ 78%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 84%]\n.......                                                                  [ 85%]\ntests/e2e/development/test_readme_layout.py ............................ [ 92%]\n.....                                                                    [ 93%]\ntests/e2e/development/test_ci_test_lanes.py ............................ [100%]\n\n======================= 425 passed in 259.36s (0:04:19) ========================\nPre-push pytest exited 0 in 264.08s"
      },
      {
        "job_id": "20261207T194535Z_a92082c69fda_annotation-evidence-pytest",
        "name": "annotation-evidence-pytest",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 82.258,
        "log": "[local path]",
        "log_excerpt": "........................................................................ [ 99%]\n.                                                                        [100%]\n============================= slowest 8 durations ==============================\n21.92s call     tests/integration/tasks/annotation/test_scene_workflow.py::test_blank_cli_pins_policy_runs_isolated_condition_and_reports_without_publication\n13.48s call     tests/integration/tennis_scene/test_annotated_sequence.py::test_ablation_keeps_references_out_of_player_and_graph_inference\n7.36s call     tests/unit/tennis_scene/analytics/point_outcome/sequence/test_baseline.py::test_joint_reference_changes_only_scoring_and_development_omits_test\n7.24s call     tests/unit/tennis_scene/analytics/point_outcome/sequence/test_degradation.py::test_eligibility_draw_and_both_methods_finish_before_reference_read\n6.76s call     tests/integration/tasks/annotation/test_scene_workflow.py::test_optional_publication_and_receipt_interruption_resume_only_publication[True]\n4.26s call     tests/integration/tasks/annotation/test_scene_workflow.py::test_optional_publication_and_receipt_interruption_resume_only_publication[False]\n3.74s call     tests/unit/tennis_scene/analytics/outcome_gt/test_auto_boundary.py::test_auto_entries_exist_and_never_import_the_outcome_gt\n2.54s call     tests/integration/tennis_scene/test_external_ball_update.py::test_external_ball_swaps_both_pointers_and_reuses_the_saved_scene[saved_v3]\n======================== 865 passed in 78.44s (0:01:18) ========================"
      },
      {
        "job_id": "20261207T194535Z_6b645c150bc1_annotation-evidence-postgres",
        "name": "annotation-evidence-postgres",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 96.376,
        "log": "[local path]",
        "log_excerpt": "platform linux -- Python 3.11.15, pytest-9.2.0, pluggy-1.6.0\nrootdir: [local path] pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 14 items\n\ntests/integration/tennis_scene/analytics/test_outcome_gt_postgres.py ... [ 21%]\n......                                                                   [ 64%]\nsrc/tennis_web/tests/test_sequence_api.py ....                           [ 92%]\ntests/integration/tennis_scene/analytics/test_postgres.py .              [100%]\n\n================== 14 passed, 2 warnings in 81.16s (0:01:21) ==================="
      },
      {
        "job_id": "20261207T194536Z_73cc38cbd6d2_annotation-evidence-install",
        "name": "annotation-evidence-install",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 85.172,
        "log": "[local path]",
        "log_excerpt": "{\"clip\": \"clip_061\", \"events\": 7, \"excluded\": 3, \"intervals\": 0, \"removed_note_sentences\": 2, \"unknown\": 0}\n{\"clip\": \"clip_062\", \"events\": 7, \"excluded\": 0, \"intervals\": 1, \"removed_note_sentences\": 2, \"unknown\": 15}\n{\"clip\": \"clip_063\", \"events\": 4, \"excluded\": 2, \"intervals\": 0, \"removed_note_sentences\": 2, \"unknown\": 0}\n{\"clip\": \"clip_064\", \"events\": 14, \"excluded\": 2, \"intervals\": 2, \"removed_note_sentences\": 2, \"unknown\": 225}\n{\"clip\": \"clip_065\", \"events\": 5, \"excluded\": 1, \"intervals\": 0, \"removed_note_sentences\": 2, \"unknown\": 0}\n{\"clip\": \"clip_066\", \"events\": 11, \"excluded\": 0, \"intervals\": 0, \"removed_note_sentences\": 2, \"unknown\": 0}\n{\"clip\": \"clip_067\", \"events\": 8, \"excluded\": 0, \"intervals\": 1, \"removed_note_sentences\": 2, \"unknown\": 124}\n{\"clip\": \"clip_068\", \"events\": 9, \"excluded\": 0, \"intervals\": 0, \"removed_note_sentences\": 2, \"unknown\": 0}\n{\"array_matches\": {\"clip_009\": 7, \"clip_011\": 7, \"clip_026\": 7}, \"ball_refiner\": {\"clips\": 69, \"events\": 620}, \"clips\": 69, \"event_vlm_train\": {\"clips\": 47, \"events\": 414}, \"events\": 620, \"excluded\": 293, \"intervals\": 33, \"mismatches\": 0, \"note_files\": 54, \"release_manifest_sha256\": \"24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955\", \"removed_note_sentences\": 85, \"unknown\": 1885}\nChromium: invalid detail rejected; valid correction downloaded; four camera tiles loaded.\nAnalytics: browser correction accepted against the published shot timeline.\nReal sources: both review rounds retained; clip_041 AI and human service evidence remain distinct."
      }
    ]
  }
}