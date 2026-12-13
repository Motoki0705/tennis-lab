## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 4651}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "013022c636a009a9026ea3238eb26be8db6be8be",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B5",
      "detail": "src/tasks/base/visualization/detection/static/app.js:209-216,779 は ball_dataset を要求しますが、visualization/review/players/catalog.py:196-219 は ball_version を返します。visualization/inference/service.py:307-311 が新 reader を渡す一方、players/catalog.py:240-261 は旧 reader の clip_by_id・frames・clip_rows を使用します。変更された players/test_catalog.py:216-240 はこの preview を置換しているため検出できません。親が許可した暫定テストと担当分担は確認しました。既存機能を停止させない統合単位で、実装同士を接続した HTTP 検証が必要です。",
      "failure": "UI の選択肢から利用可能な player データが消えます。直接 API を呼ぶと BallDataset に clip_by_id がないため AttributeError となり、正常な overlay を返せません。データは残ります。合意済みの #4643 が復旧候補ですが、この HEAD 単独では main の機能を維持できません。",
      "prs": [
        4651
      ],
      "related_prs": [
        4643
      ],
      "title": "単独マージすると既存の player overlay と実 HTTP API が動作しない",
      "trigger": "#4651 の単独マージ後、#4643 の統合前に、既存の pose データを配置して Dataset Review を開くか、有効な新 dataset の scene を指定して [local path] を呼ぶ。追加障害は不要です。",
      "parent_reason": "指摘は妥当として修正を求める。#4651 単独のマージで、Dataset Review の選手 overlay と [local path] が AttributeError で止まり、親が許可した暫定テストがそれを隠している。CI が通るのに機能が壊れた main は作らない。親の分担指示（players は #4571 の担当）をこの範囲で変更し、#4643（ba306188d）から次を #4651 に移すこと: (1) src/tasks/ball_detection/visualization/review/players/ の実装・README・test_catalog.py、(2) src/tasks/player_detection/annotation/pose/dataset.py の PlayerPoseStore と、その読込に必要な最小限、(3) CameraClip.shard_sha256。あわせて dataset_statistics の pose 読込を PlayerPoseStore に切り替え、ApprovedPoses を削除して reader を1つにすること。pose の移行・書込み CLI、event_vlm、person_tracking は #4643 に残す。検証: 実装同士をつないだ実 HTTP（pose 側をテスト内で差し替えない）で、カタログの ball_dataset、状態フィルタ、raw_7、採用済み player_1、不正参照 422 を確認する。登録済みの新 pose データ（data/player_detection/poses-{web,tracknet,meiji}、読み取り専用）で、出自別の件数（Web 293、TrackNet 93、Meiji 3cam 115）が読めることも確かめる。PR 本文に、#4643 から移した範囲と元の commit を記録すること。全体 CI の比較は修正後の HEAD で取り直す。push したターンでは wait を報告しない。"
    },
    {
      "id": "B1",
      "detail": "src/tasks/ball_detection/generate_dataset/generation.py:96-100 は固定の DATA 出力先に check_local_storage=False を指定し、131-145 は新規 writer を開きます。data/datasets/writer.py:322-328 はローカルの存在だけを検査します。data/distribution/prepare.py:16-20,45-51 も物理パスの包含だけを確認します。src/utils/configuration/local_storage.py:177-229 の E: 存在検査が働きません。.agents/ops/storage_tier/engine.py:319-333,397-432,472-485,1243-1255 では index 済みの E: は置換可能で、変更のない旧ミラーを交換後に削除します。#4537 の提出記録にも3 dataset の E: 単独登録があります。生成・配布前に管理対象の同名アーカイブの存在を拒否する検査が必要です。",
      "failure": "生成は既存データを検出せず成功し、D: 側の Meiji は新しい4cam収録だけになります。続くミラー処理は既存の E: ツリーを交換・削除できるため、3cam 171 clipを含む従来の dataset が失われます。生成時に警告はありません。ミラー前なら新規生成物を管理対象外へ退避して既存データを hydrate できます。ミラー後に旧 dataset を復元できる独立したバックアップは確認できません。",
      "prs": [
        4651
      ],
      "title": "E: にのみ存在する既存 dataset を新規生成とミラー処理で置き換えられる",
      "trigger": "#4445 で E: に登録済みの Meiji が D: にない状態で、現行形式の4 camera収録を指定して生成 CLI を実行する。その後、生成先を使用中のプロセスがなく、E: の登録済みツリーが変更されていない状態で通常の storage-tier cycle が動く。独立した障害や狭い競合時間は不要です。TrackNet の再生成や、E: の dataset から同名の D: 配置先への部分配布でも同じ問題があります。",
      "previous_fix": {
        "commit": "013022c636a009a9026ea3238eb26be8db6be8be",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "生成・配布の共通writerでアーカイブを照合。E: 単独配置を模した生成・部分配布の2件は修正前に失敗し、修正後は作成拒否と元データの不変を確認。"
          }
        ]
      }
    },
    {
      "id": "B2",
      "detail": "src/tasks/annotation/README.md:334-346 は全準備 clip と採用結果の一致を要求し、operations.py:267-275 は reviews.py:381-436 の validate_closed を通します。一方、src/tasks/ball_detection/generate_dataset/generation.py:118-129 はパスの包含と要求の構文だけを確認して直接 publish します。publishing/publisher.py:188-209 は渡された採用だけを検証し、partition.py:19-32 は明示 split で件数を確認しません。自動分割でも同一動画内の clip 欠落は検出できません。publisher.py:101-106 が後続の全件公開を拒否します。生成 CLI でも登録済みの完了記録と採用集合を照合してください。",
      "failure": "もう一方が未完了でも片方だけが Web dataset に公開され、成功 receipt が返ります。その後、正式な全件公開を行うと既存 clip の重複で停止します。元の採用記録は残りますが、固定済み plan の通常の再送では解消できません。",
      "prs": [
        4651
      ],
      "title": "Web 生成 CLI が campaign の全 clip 採用確認を迂回できる",
      "trigger": "同一動画から2 clipを準備した production campaign で、片方だけの有効な採用 receipt を含む PublishRequest を annotation root 内に置き、source.input=review で生成する。明示 split を指定し、base_snapshot は未指定とする。追加障害は不要です。",
      "previous_fix": {
        "commit": "013022c636a009a9026ea3238eb26be8db6be8be",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "生成CLIからvalidate_closedを呼び、登録された完了記録と採用集合を照合。同一動画2クリップ中1件の採用、異なる採用集合を拒否し、正しい全件公開に成功。"
          }
        ]
      }
    },
    {
      "id": "B3",
      "detail": "generate_dataset/frame_store/publishing/publisher.py:293-307 は保存された previous_digest と現在の digest が等しいと常に _build を実行し、完了済みの web_publications を調べるのは交換後の357-375行です。data/datasets/writer.py:93-101,274-306 では元の注釈に戻すと画像・索引・順序・split が変わらず、内容由来の digest も A に戻ります。既存の訂正テストは一方向だけです。完了した request_id の再送と未コミットの復帰を交換前に区別してください。",
      "failure": "再送が未完了の公開と判断され、現在の注釈 A が再び B に置き換わります。既存の成功 receipt と同じ参照が返り、訂正の取り消しを上書きしたことが通知されません。A の保存注釈は残るため再訂正は可能です。",
      "prs": [
        4651
      ],
      "title": "完了済みの訂正要求を再送すると、その後に取り消した訂正が復活する",
      "trigger": "登録動画の注釈 A を公開し、固定した A の参照で B に訂正する。次に B を固定して元の保存注釈 A に戻し、以前に完了した A→B の要求をそのまま再送する。他の clip を変更する必要はなく、障害や競合も不要です。",
      "previous_fix": {
        "commit": "013022c636a009a9026ea3238eb26be8db6be8be",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "交換前に完了済み要求を照合。単独・複数カメラの両ケースでA→B→A後の旧要求を拒否し、Aの注釈と画像の不変を確認。中断復帰3ケースも合格。"
          }
        ]
      }
    },
    {
      "id": "B4",
      "detail": "publishing/adopted.py:56-64 では MP4 と公開 JPEG は別ファイルです。publisher.py:294-322 の再送経路は metadata と注釈行だけを比較します。data/datasets/integrity.py:117-129 の通常 open は長さまでの照合であり、reader.py:455-462 の verify_shard は呼ばれません。test_append_rejects_same_size_damage_before_replacing_the_inventory は別要求での追記時の検査です。再送で確定する対象シャードも検証してください。",
      "failure": "保存注釈と元 MP4 が正常なら破損した出力を成功として受理し、未保存だった receipt も確定できます。再送時には異常を通知しません。後から verify_shard や完全検証で検出でき、正常な原本からの復元が必要です。",
      "prs": [
        4651
      ],
      "title": "公開要求の再送では同じ長さの JPEG シャード破損を見逃す",
      "trigger": "prepared MP4 から Web dataset を公開し、出力シャードだけが同じ長さの別内容になった後、同じ要求を再送する。シャードの破損または置換が追加条件です。公開中の特定の瞬間に発生する必要はありません。",
      "previous_fix": {
        "commit": "013022c636a009a9026ea3238eb26be8db6be8be",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "receipt確定前に対象シャードのSHA-256を検証。正常なMP4原本と同長破損した出力、receipt保存前・保護登録前の破損を検出し、正常な復帰も確認。"
          }
        ]
      }
    },
    {
      "id": "B6",
      "detail": "data/datasets/contracts.py:32-40 と dataset_statistics/metrics/annotations.py:23-26 は7点種を集計します。visualization/static/statistics/plots.mjs:4-10,25-34 と dashboard.mjs:42-46 は従来の5種類だけを描画します。src/tasks/base/visualization/detection/static/play_intervals.mjs:2-5,168-172 も同じ2種類が未登録で、空文字を注釈なしへ変換します。静的に列挙値を突き合わせ、#4445 の件数から欠落分を再計算しました。全点種と構成比の合計、タイムラインの表示名を Node テストで確認してください。",
      "failure": "100%積み上げグラフから推定48,124件と候補支持6,320件が抜けます。提出件数を使うと Meiji 全体の棒は約80.1%しか埋まりません。タイムラインでは該当する単一球の位置があっても「球の注釈なし」と表示されます。警告はなく、集計 JSON と保存注釈には正しい件数が残ります。",
      "prs": [
        4651
      ],
      "title": "Meiji 4cam の推定点54,444件が統計グラフとタイムラインから欠落する",
      "trigger": "Meiji dataset の統計で球注釈の構成を表示するか、estimated または candidate_supported の frame をプレイ区間タイムラインで開く。追加障害は不要です。",
      "previous_fix": {
        "commit": "013022c636a009a9026ea3238eb26be8db6be8be",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "統計グラフとタイムラインにestimated・candidate_supportedを追加。Node全18件合格。7点種の構成比100%と表示名を確認し、実データでも推定48,124点・候補支持6,320点を確認。"
          }
        ]
      }
    },
    {
      "id": "B7",
      "detail": "data/datasets/README.md:46-49,57-59 と dataset_statistics/README.md:22-24 は処理状態とレビュー申告を区別しています。reader.py:253-267,307-314 は annotated=True と reviewed=None を保持しますが、observations.py:141 が reviewed 配列へ sample.annotated を代入します。metrics/annotations.py:14-22 と observations.py:108-116 はその配列をレビュー済みとして出力します。選択や教師に必要な処理状態と、独立レビューの申告・未記録を別の値として保持してください。",
      "failure": "reviewed が null の行も確認済みとして報告されます。Meiji 4cam の184,912行はすべて reviewed に加算され、未確認件数は0になります。利用者は実際のレビュー有無を判別できません。元の事実は reader に残っています。",
      "prs": [
        4651
      ],
      "title": "処理済みという事実を独立レビュー済みとして集計している",
      "trigger": "独立レビューが未記録の登録動画、または未レビューの Meiji 4cam を詳細統計やプレイ区間レビューで開く。追加障害は不要です。",
      "previous_fix": {
        "commit": "013022c636a009a9026ea3238eb26be8db6be8be",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "処理状態と独立レビューの申告・未記録を分離。Meiji 4cam実データ184,912行は処理済み184,912、レビュー未記録184,912、確認済み・明示的未確認各0。登録動画とWebの回帰も合格。"
          }
        ]
      }
    },
    {
      "id": "B8",
      "detail": "data/teacher.py:64-86 と data/sequences.py:70-80,119-126 は ConvNeXt で文脈を除外せず、4cam 以外は寸法未満の座標を受理します。publishing/adopted.py:145-156 の注記は空でも tuple です。data/datasets/observations.py:24-39 はこの形式で文脈を除外し、全出自に画素中心の上限を適用します。visualization/preview/dataset.py:72-82 は教師判定にさらにこの条件を重ねます。既存の test_quality.py:35,80-84 は旧形式の文脈しか扱いません。学習画像プレビューでは共通教師の結果をそのまま使う必要があります。",
      "failure": "ConvNeXt の学習では正例または負例になる行が、プレビューでは教師対象外になり、座標・評価参照も消えます。右端の例では保存座標が約1279.333となり、観測点が静かに除外されます。学習入力と表示の不一致は通知されません。",
      "prs": [
        4651
      ],
      "title": "ConvNeXt の教師プレビューが学習に使われる frame を除外する",
      "trigger": "通常の採用レビューで対象区間外の文脈 frame に確認済みの観測または不在を記録して公開する。あるいは、旧 Web の1920幅の右端 x=1919 を1280幅へ縮小した観測点を表示する。追加障害は不要です。",
      "previous_fix": {
        "commit": "013022c636a009a9026ea3238eb26be8db6be8be",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "ConvNeXtプレビューで共通教師の判定と座標を使用。公開済み文脈の正例・負例、幅64でx=63.5の観測点について教師と評価参照の保持を確認。heatmaps・spatial CLIも合格。"
          }
        ]
      }
    },
    {
      "id": "B9",
      "detail": "tests/unit/tasks/ball_detection/generate_dataset/test_ball_frame_store.py:16-39 は高さ48で元座標48、保存座標47という境界を明示しています。data/datasets/observations.py:155-166 は有効性を xy_image で判定し、位置には xy_native を代入します。visualization/preview/video.py:93-108 はその位置を正規化するため、この例では48/47となります。data/windows/plan.py:55-71 の学習入力は保存座標を使用して47/47です。動画プレビューも学習用の座標変換を共有してください。",
      "failure": "学習では最終画素に補正した有効な座標を使いますが、プレビューでは有効フラグが立ったまま正規化座標が1を超えます。変換後に範囲外として消えたり、人工遮蔽位置が学習と異なったりします。警告はなく、保存データ自体は正常です。",
      "prs": [
        4651
      ],
      "title": "動画プレビューが TrackNet の端点で学習と異なる座標を使う",
      "trigger": "TrackNet の配布 CSV で観測点が x=width または y=height と記録された frame を含む32 frame窓を動画プレビューする。追加障害は不要です。",
      "previous_fix": {
        "commit": "013022c636a009a9026ea3238eb26be8db6be8be",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "動画プレビューと学習の座標変換を共通化。TrackNetの高さ48・元y=48を保存座標47から正規化し1.0になることを32フレーム窓で確認。"
          },
          {
            "status": "passed",
            "summary": "修正HEADで重点Python31件、Node18件、関連回帰1,765件（5件スキップ）、配置・パス397件、規約374件（274.54秒）、pre-commitのruff・mypyが合格。3出自のdigest・件数・点種は#4445と一致。ready PRへのpushとHEAD一致を確認済み。"
          }
        ]
      }
    }
  ],
  "wait_result": {
    "kind": "local",
    "jobs": [
      {
        "job_id": "20261213T063314Z_5959db2ddfbf_i4570-b5-prepush-6a913aeff",
        "name": "i4570-b5-prepush-6a913aeff",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 263.077,
        "log": "[local path]",
        "log_excerpt": "tests/e2e/development/test_sync_github_labels.py ....................... [ 76%]\n..................                                                       [ 81%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 81%]\ntests/e2e/development/test_precommit.py ...                              [ 82%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 82%]\ntests/e2e/development/test_license_documents.py ........................ [ 89%]\n.......                                                                  [ 91%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 374 passed in 258.43s (0:04:18) ========================\nPre-push pytest exited 0 in 262.90s"
      },
      {
        "job_id": "20261213T063314Z_f5213d54a79d_i4570-b5-regression-6a913aeff",
        "name": "i4570-b5-regression-6a913aeff",
        "state": "failed",
        "exit_code": 1,
        "duration_seconds": 843.237,
        "log": "[local path]",
        "log_excerpt": "0.00s teardown tests/unit/tasks/ball_detection/data/components/test_source_mix_sampler.py::test_invalid_weights_fail[inf]\n0.00s teardown tests/unit/tasks/ball_detection/evaluation/test_candidate_recall.py::test_invalid_radius_fails[inf]\n0.00s teardown tests/unit/tasks/ball_detection/evaluation/test_candidate_recall.py::test_observed_nonfinite_target_fails\nERROR tests/unit/tasks/person_tracking/review/test_review.py::test_current_component_has_real_rgb_pts_and_separate_gsi\nERROR tests/unit/tasks/person_tracking/review/test_review.py::test_source_video_checksum_and_frame_count_must_match\nERROR tests/unit/tasks/person_tracking/review/test_review.py::test_old_component_contract_is_catalogued_without_implicit_upgrade\nERROR tests/unit/tasks/person_tracking/review/test_review.py::test_changed_component_array_is_rejected\nERROR tests/unit/tasks/person_tracking/review/test_review.py::test_selection_groups_retain_raw_origins_and_never_include_gsi[False]\nERROR tests/unit/tasks/person_tracking/review/test_review.py::test_selection_groups_retain_raw_origins_and_never_include_gsi[True]\nERROR tests/unit/tasks/person_tracking/review/test_review.py::test_retired_dependency_cannot_be_adopted_by_rehashing_the_descriptor\nERROR tests/unit/tasks/person_tracking/review/test_review.py::test_partial_reference_is_separate_from_raw_identity_assignments\n====== 1865 passed, 5 skipped, 22 warnings, 8 errors in 838.83s (0:13:58) ======"
      },
      {
        "job_id": "20261213T063315Z_67ce224c2224_i4570-b5-compare-6a913aeff",
        "name": "i4570-b5-compare-6a913aeff",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 85.536,
        "log": "[local path]",
        "log_excerpt": "FAILED tests/unit/tasks/ball_detection/visualization/test_preview_dataset.py::test_preview_window_identity_and_masks[preview_heatmaps]\nFAILED tests/unit/tasks/ball_detection/visualization/test_preview_dataset.py::test_preview_window_identity_and_masks[preview_augmentation]\nFAILED tests/unit/tasks/ball_detection/visualization/test_preview_dataset.py::test_video_preview_binds_rgb_positions_and_timestamps_to_the_selected_window[tracknet]\nFAILED tests/unit/tasks/ball_detection/dataset_statistics/test_statistics.py::test_annotation_states_preserve_visibility_reference_and_multiple_balls\nFAILED tests/unit/tasks/ball_detection/dataset_statistics/test_statistics.py::test_unrecorded_meiji_review_preserves_processed_points\nFAILED tests/unit/tasks/ball_detection/visualization/inference/test_service.py::test_reviewed_unresolved_and_estimated_labels_are_displayed_but_not_scored\n======================== 16 failed, 15 passed in 19.10s ========================\nℹ fail 2\nℹ fail 0\n0.09s setup    tests/unit/tasks/ball_detection/visualization/review/players/test_catalog.py::test_campaign_failure_is_distinct_from_not_started\n0.01s call     tests/unit/tasks/ball_detection/visualization/review/players/test_catalog.py::test_campaign_failure_is_distinct_from_not_started\n0.00s teardown tests/unit/tasks/ball_detection/visualization/review/players/test_catalog.py::test_campaign_failure_is_distinct_from_not_started"
      },
      {
        "job_id": "20261213T063315Z_2b838d9aebbe_i4570-b5-poses-6a913aeff",
        "name": "i4570-b5-poses-6a913aeff",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 590.517,
        "log": "[local path]",
        "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit, memory_mib: 26624 reserved + 4096 requested > 26741 limit)\nHEAD 6a913aeff8f2aaf644730ff5cc01dbfb7111a9f8\nweb validated 293 frames 165360 kinds {'keypoints': 251, 'boxes': 42} manifest 79ba4a9798583981c90436c9a5ce74d84c6f32cf5bc63595b876bb4cd6c01203 seconds 265.92\ntracknet validated 93 frames 18760 kinds {'keypoints': 90, 'boxes': 3} manifest 66f6610e7a9454d77c6451ca9f7a06a3dfde00d7c44923435d11547cc32f7c8b seconds 24.82\nmeiji validated 115 frames 40242 kinds {'keypoints': 101, 'boxes': 14} manifest 8125a10df2a7c0b39911fa69a93514d58bdb466cc3e1d8c844b7cce67a18c86c seconds 51.18\ntotal 501 frames 224362"
      },
      {
        "job_id": "20261213T063315Z_34be276fd247_i4570-b5-counts-6a913aeff",
        "name": "i4570-b5-counts-6a913aeff",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 240.147,
        "log": "[local path]",
        "log_excerpt": "verified web ae40f4872de420b7e6c958183c5e5912b9beb5eb6b6232dead1bd5c388fd6a0a\nreader web frames 957242 unknown 0 blocking 0 excluded 0 []\nweb (1534, 957242, {'observed': 647934, 'interpolated': 13016, 'occlusion_estimated': 1387, 'unresolved': 37358, 'out_of_frame': 22962}) expected (1534, 957242, {'observed': 647934, 'interpolated': 13016, 'occlusion_estimated': 1387, 'unresolved': 37358, 'out_of_frame': 22962}) 75.6\nHEAD 6a913aeff8f2aaf644730ff5cc01dbfb7111a9f8\nSaved 1 ball heatmap preview(s) to [local path] log directory [local path] (62, 368, 3) 77a32ff2c25e421c92417dc50daa09cccb545a127c79cb2210fd8dbebceb00e8\nSaved 1 augmentation preview(s) to [local path] log directory [local path] (142, 140, 3) 77a32ff2c25e421c92417dc50daa09cccb545a127c79cb2210fd8dbebceb00e8\nRejected log outside the configured output root before writing\nRejected alias before creating a Hydra log"
      },
      {
        "job_id": "20261213T063316Z_279d038781e1_i4570-b5-contracts-6a913aeff",
        "name": "i4570-b5-contracts-6a913aeff",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 375.335,
        "log": "[local path]",
        "log_excerpt": "0.00s teardown tests/unit/utils/configuration/test_paths.py::test_archived_input_fails_at_common_resolver_with_hydrate_command[checkpoint-ckpt]\n0.00s teardown tests/unit/utils/configuration/test_paths.py::test_missing_input_with_unmounted_e_has_a_clear_error\n0.00s teardown tests/unit/utils/configuration/test_paths.py::test_reserved_prefix_error_names_why_the_prefix_is_reserved[slcs/precompute/run-basename of the configured output_root]\n0.00s teardown tests/unit/utils/configuration/test_paths.py::test_reserved_prefix_error_names_why_the_prefix_is_reserved[external_asset/work-the name of the external_asset path role]\n=================================== FAILURES ===================================\nFAILED tests/unit/tasks/ball_detection/annotation/video/test_usage.py::test_masks_separate_completion_positions_origins_and_negatives\nFAILED tests/unit/tasks/ball_detection/visualization/review/test_quality.py::test_review_jump_positions_and_frame_states_are_row_aligned\n2 failed in 0.65s\n=================================== FAILURES ===================================\nFAILED tests/unit/tasks/ball_detection/annotation/video/test_usage.py::test_masks_separate_completion_positions_origins_and_negatives\nFAILED tests/unit/tasks/ball_detection/visualization/review/test_quality.py::test_review_jump_positions_and_frame_states_are_row_aligned\n2 failed in 0.61s"
      }
    ]
  }
}