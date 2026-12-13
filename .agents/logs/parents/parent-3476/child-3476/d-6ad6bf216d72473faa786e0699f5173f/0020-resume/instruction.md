## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 4328}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "eb9e339521139e0d67c81db7a9962a8e31f7f7cb",
  "blocker_round": 2,
  "blockers": [
    {
      "id": "R2-B1",
      "prs": [
        4328
      ],
      "title": "本番の match_pipeline が GPU ジョブ投入前に CUDA 不可で停止する",
      "trigger": "必要な重みと正常な5エンジンを配置し、README の手順で match_pipeline を直接起動する。追加の障害や競合は不要です。",
      "failure": "親プロセスは CUDA を隠していますが、再構成の識別情報を作る際に CLIP-ReID のエンジンから実 GPU を照会します。DeviceSelectionError が表示され、終了値1で停止します。GPU ジョブには到達せず、エンジンを作り直しても復旧できません。既存の入力は保持されます。",
      "detail": "src/tennis_scene/match_pipeline/__main__.py:246,327,551-557,674-682 で CUDA を無効にしたまま match_model_identity を呼びます。geometry.py:75-76、pipeline/recipes/assets.py:86-114、pipeline/runtime/model_resources.py:232-237 を経て、tensorrt_assets.py:47,68-73 が resolve_device('cuda') を実行します。src/utils/device.py:38-41 はこの状態を拒否します。tests/integration/tennis_scene/test_match_pipeline.py:525-539 は識別処理を置換し、1151-1155 は GPU 照会を置換しています。CPU 側の識別情報構築と GPU ワーカー側の実環境照合を分離し、実際の識別処理を通す回帰テストが必要です。"
    },
    {
      "id": "R2-B2",
      "prs": [
        4328
      ],
      "title": "従来の DINO 学習済み重みの指定が黙って無視される",
      "trigger": "main で案内されている people_models.dino_checkpoint=player_detection/chat-player-v1-e8-best-pr937.pth を指定して標準再構成を実行する。新しい標準資産が揃っていれば追加障害は不要です。",
      "failure": "指定した選手検出用 DINO 重みは推論に使用されず、RF-DETR-L が実行されます。指定の無効化を利用者に知らせるエラーや警告はありません。成果物のモデル識別を調べれば判別できますが、意図したモデルで得るには detector=dino を明示して再生成する必要があります。",
      "detail": "src/tasks/player_detection/README.md:9-12,129-134 は checkpoint の差し替えだけで利用できると案内しています。src/tennis_scene/configs/pipeline.yaml:125-130 の変更後もこの指定は受理されますが、pipeline/runtime/model_assets.py:157-158 と pipeline/components/people/person_detection.py:98-104 は選択子だけでモデルを決めます。tests/unit/tennis_scene/test_pipeline_configuration.py:453-464 は旧テストに選択子を加えており、従来の呼び出しを検査していません。新旧設定の矛盾を明示的に拒否し、関連する利用手順も合わせる必要があります。"
    },
    {
      "id": "R2-B3",
      "prs": [
        4328
      ],
      "title": "GVHMR の既定エンジンが標準の入力長上限を満たさない",
      "trigger": "例えば30 fps・1,200フレームのクリップで、選択されたカメラに同じ選手の連続した有効観測が1,200フレームある状態で標準再構成を行う。追加の障害は不要です。",
      "failure": "標準のフレーム数検査は通過しますが、HMR2 特徴生成後の GVHMR で系列長が TensorRT の上限を超えて停止します。従来の標準 PyTorch 経路で扱えた入力です。既存の生成物は残り、PyTorch の明示選択か、長い系列に対応する別エンジンの作成で再実行できます。既定の prepare を繰り返しても同じ上限になります。",
      "detail": "src/tennis_scene/configs/pipeline.yaml:197-201,262-264 は標準の上限を2,048フレームとしながら、scripts/tensorrt.py:281-296 は GVHMR の最大系列長を1,055に固定します。生成台帳 engine-inventory.json:512-515 でも上限は1,055です。pipeline/components/body/body_view_selection.py:44-59,76-97 は連続観測を分割せず、gvhmr.py:119-133 がその長さで推論します。src/utils/models/tensorrt_runtime.py:122-126 は範囲外を拒否します。既存の tests/unit/tennis_scene/test_pipeline_configuration.py:195-203 は2,048までのサンプリングしか確認していません。"
    },
    {
      "id": "R2-B4",
      "prs": [
        4328
      ],
      "title": "保存済みバッチの TensorRT エンジン参照先が変更され、既存の多視点再構成が壊れる",
      "trigger": "main の multiview_scene README に従い、artifact_root と checkpoint_root が異なる i2363 系の progress.json を渡して GPU の run 段階を実行する。元のエンジンが記録どおり artifact_root 配下に存在していても発生します。",
      "failure": "保存済みの相対パスが checkpoint_root 配下として再解釈され、従来の HMR2・GVHMR エンジンが見つからず停止します。元のバンドルは保持されます。旧版を使用するか、元のバンドルを同じ相対名で新しいルートへ明示的に移す必要があります。既定の prepare は i2363 のタグ付きディレクトリを生成しません。",
      "detail": "src/submodules/configuration.py:75-79 は全モデルの相対パス解決を ARTIFACT から CHECKPOINT に変更しています。同じ処理を BodyRuntimeConfig.from_mapping（416-425行）と src/tennis_scene/multiview_scene/configuration.py:77-92 が保存済み設定にも使用します。multiview_scene/README.md:25-42 は元の progress.json に従う契約です。knowledge/runs/run-i3304-fixed-seven-e2e/after/resolved-config.json:279-286,320-335 にルートの相違と旧相対名の実例があります。保存設定の版に基づく明示的な解決か、既存の利用経路を維持する移行処理が必要です。"
    },
    {
      "id": "R2-B5",
      "prs": [
        4328
      ],
      "title": "CPU 専用の既存入口が未使用の人物モデルを含む TensorRT 設定で拒否される",
      "trigger": "Direct annotation の README にある CPU ボール単独指定で実行する。または tests/benchmarks/pipeline_preflight.py を既定の手順で起動する。追加の障害や特定のタイミングは不要です。",
      "failure": "rfdetr_l TensorRT requires CUDA が発生し、注釈や CPU 診断の開始前に停止します。人物観測・人物再構成・GVHMR をすべて無効にしても発生します。入力は保持され、直接指定できる入口では people_runtime=pytorch の追加で復旧できます。固定されたベンチマーク入口にはその指定がありません。",
      "detail": "src/tennis_scene/configuration/pipeline.py:537-540,648-649 は有効機能の判定前に人物ランタイム全体を構築し、src/submodules/configuration.py:73-74,473-489 が CUDA を要求します。pipeline/direct_annotation/README.ja.md:73-74 と英中版は従来の指定のままです。tests/support/tennis_scene/direct_workflow.py:194-200 だけに PyTorch 指定が追加されています。tests/benchmarks/pipeline_preflight.py:29-42,58-64 と ball_detection/detection_evidence.py:104-114 にも同種の影響があります。CPU 専用の入口と公開コマンドを明示的な設定へ移行し、実際のコマンド構成を検査してください。"
    },
    {
      "id": "R2-B6",
      "prs": [
        4328
      ],
      "title": "選手選別の既存単体テストが CLIP-ReID エンジンの欠落で失敗する",
      "trigger": "空の tmp_path で tests/unit/tennis_scene/test_configuration.py の test_standard_selector_uses_doubles_width_for_both_player_counts を実行する。シングルス・ダブルスの両ケースに該当し、追加障害は不要です。",
      "failure": "選手選別の幅を検査する前に、存在しない ckpt/tensorrt/clip/256x128/b1-16/engine.json の読込で FileNotFoundError になります。通常のテスト再試行では解消しません。テスト設定で PyTorch を明示すれば、外部エンジンなしで本来の契約を検査できます。",
      "detail": "静的に確認しました。test_configuration.py:45-65 の fixture は人物対応設定だけを一時ルートへコピーし、286-292行では pose=vitpose-h のみを追加しています。configs/pipeline.yaml:192-196 の CLIP-ReID は TensorRT のままです。pipeline/recipes/assets.py:86-114 が選別モジュールを返す前に appearance_model を構築し、runtime/model_resources.py:232-237 と src/utils/models/tensorrt_artifacts.py:166-169 が engine.json を読みます。提出された183件合格の記載ではこのケースの成功を裏付けられず、既定依存テストの完了条件を満たしません。"
    },
    {
      "id": "R2-B7",
      "prs": [
        4328
      ],
      "title": "標準設定の README に導入されないエンジンの指定と旧精度が残っている",
      "trigger": "scene 導入で標準の5バンドルを生成した後、pipeline README の人物モデル設定例をそのまま使用する。追加の障害は不要です。",
      "failure": "RTMPose-X の例が b1-16 を参照するため、導入済みの b1-8 を使用できず停止します。案内された prepare を再実行しても例の配置先は作成されません。例の上書きを除去すれば復旧できます。HMR2 と GVHMR の既定精度についても同一文書内で説明が矛盾しています。",
      "detail": "src/tennis_scene/pipeline/README.md:324-340 は b1-16、487行は身体2モデルの既定を FP32 と記載しています。実装は configs/pipeline.yaml:162-167,187-201 で b1-8 と TensorRT FP16 です。README の493-498行とも矛盾します。さらに src/tennis_scene/README.md:212-215 は既定と同じ精度を入口で再指定するよう案内しています。関連文書を新しい既定へ合わせる明示の完了条件に反しています。"
    },
    {
      "id": "R2-B8",
      "prs": [
        4328
      ],
      "title": "人物モデルの重みが欠落した場合に復旧手順が表示されない",
      "trigger": "正常な GPU 環境で RF-DETR-L または RTMPose-X の重みがない状態から tensorrt prepare または標準再構成を実行する。ほかの障害や競合は不要です。",
      "failure": "必要なファイルの欠落は通知されますが、取得先や再準備の方法を示さず停止します。既存のバンドルは保持されます。submodules README の取得コマンドで重みを復元してから prepare を実行すれば復旧できますが、この手順はエラーに含まれません。",
      "detail": "#3476 の最新合意では重みの欠落時にも作り直しの方法を示すことを求めています。src/tennis_scene/scripts/tensorrt.py:143-151,293-296 から呼ぶ pipeline/runtime/model_resources.py:42-45,48-58 は file_identity を先に実行します。model_assets.py:44-47 の FileNotFoundError はパスだけを返し、tensorrt_assets.py:51-56 の復旧案内には到達しません。src/submodules/people_model_assets.py:21-25 に取得元付きの検査が既にあります。"
    }
  ],
  "wait_result": {
    "kind": "local",
    "jobs": [
      {
        "job_id": "20261212T165240Z_ac5df61aec3f_i3476-r2-repair-prepush",
        "name": "i3476-r2-repair-prepush",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 443.282,
        "log": "[local path]",
        "log_excerpt": "tests/unit/submodules/test_configuration.py::test_gvhmr_invalid_tensorrt_options_fail_during_composition[changes5-expected int] PASSED [  7%]\ntests/unit/tennis_scene/test_configuration.py::test_invalid_ball_candidate_config_fails_before_inference[ball_detection.candidates.max_candidates=0] PASSED [ 22%]\ntests/unit/tennis_scene/test_configuration.py::test_invalid_ball_candidate_config_fails_before_inference[ball_detection.candidates.nms_kernel=4] PASSED [ 23%]\ntests/unit/tennis_scene/test_configuration.py::test_invalid_ball_candidate_config_fails_before_inference[ball_detection.candidates.patch_size=-1] PASSED [ 23%]\ntests/unit/tennis_scene/test_pipeline_configuration.py::test_missing_model_selection_fails_instead_of_guessing_checkpoint PASSED [ 56%]\ntests/unit/tennis_scene/test_pipeline_configuration.py::test_invalid_inputs_or_dependency_choices_fail_before_models[overrides0] PASSED [ 71%]\ntests/unit/tennis_scene/test_pipeline_configuration.py::test_invalid_inputs_or_dependency_choices_fail_before_models[overrides1] PASSED [ 71%]\ntests/unit/tennis_scene/test_pipeline_configuration.py::test_invalid_inputs_or_dependency_choices_fail_before_models[overrides2] PASSED [ 72%]\ntests/unit/tennis_scene/test_pipeline_configuration.py::test_invalid_inputs_or_dependency_choices_fail_before_models[overrides3] PASSED [ 73%]\ntests/unit/tennis_scene/test_pipeline_configuration.py::test_invalid_inputs_or_dependency_choices_fail_before_models[overrides4] PASSED [ 73%]\ntests/integration/tennis_scene/test_match_pipeline.py::test_cpu_stage_fails_when_it_attempts_a_cuda_allocation PASSED [ 88%]\ntests/integration/tennis_scene/test_match_pipeline.py::test_annotation_sandbox_preflight_fails_without_a_verified_probe PASSED [ 92%]"
      }
    ]
  }
}