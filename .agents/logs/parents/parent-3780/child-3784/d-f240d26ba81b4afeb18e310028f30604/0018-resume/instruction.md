## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 3873}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "37e4e181622669c6ca3cf8730cb44cada7244024",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B1",
      "prs": [
        3873
      ],
      "title": "現行コードで作り直した固定幾何バンドルを取り込めない",
      "trigger": "現行の `ClipStore` で固定幾何の成果物を再生成し、正しいハッシュを指定して、既存の動画注釈ワークフローから `FixedGeometryImporter.publish` に渡す。追加の障害やタイミングは不要。",
      "failure": "現行の記述子が必ずスキーマ不一致になり、`Incomplete or inconsistent fixed geometry artifact` で注釈・再構成が止まる。入力は残るが、同じ版で再生成しても復旧できない。読み手と書き手のスキーマ判定を揃える必要がある。",
      "detail": "`pipeline/storage/clip_store.py:371` は `schema=component_artifact` と `schema_version=1` を書く。`pipeline/imports/fixed_geometry.py:130` は現行のscene indexを要求する一方、154行目は記述子に `component_artifact_v1` を要求する。既存の `test_ball_annotation_imports.py:30` は現行のwriterでfixtureを作り、41行目で実際のimporterを呼ぶため、この不一致を検出できる。提出された最終HEADの38件にはこのテストが含まれていない。"
    },
    {
      "id": "B2",
      "prs": [
        3873
      ],
      "title": "元のシーンへの参照が切れても目録を再生成できる",
      "trigger": "移行した試合のコピーで、`multiview_scene_inputs` の `pins.legacy_scene` だけが参照する元の `scene_assembly` 記述子か、その上流配列を欠いた状態で `match_manifest generate` に続けて `verify` を実行する。旧目録と照合すれば欠落は検出されるが、目録を新規作成する経路に追加の障害やタイミングは不要。",
      "failure": "標準APIは採用済みexportを返し、`generate` と続く `verify` も成功する。その一方で、試合内に保存すると合意した元シーンの依存鎖は切れている。利用者には欠落が伝わらない。欠けた成果物を移行元から復元して目録を作り直す必要がある。",
      "detail": "`migrate_scene.py:280` は元シーンを `pins.legacy_scene` へ保存するが、343–348行目で追加する `dependencies` には含めない。`scene_index.py:64–93` は採用済みexportから `dependencies` だけをたどり、`match_manifest/__init__.py:208,227–246` はその結果と現存ファイルから目録を作る。記録専用の `audit_migrated_store.py:187–205` はネストした参照も追うため、提出済みの69件の照合とは両立する。`test_match_manifest.py:98–144` の改変・追加・旧配置の試験では、この欠落を検出できない。",
      "related_prs": [
        3874
      ]
    },
    {
      "id": "B3",
      "prs": [
        3873
      ],
      "title": "現行パイプラインの再生成結果が移行済みの保存契約と一致しない",
      "trigger": "登録済み試合のクリップを、実チェックポイントを使う標準レシピで新規の試合ストアへ再構成し、試合目録を生成する。通常のモデル入力だけで発生し、追加の障害やタイミングは不要。",
      "failure": "動画参照と展開済み設定の一部は相対化されるが、保存されたcomponent記述にはチェックポイントなどの絶対パスが残る。目録はそれを受理し、移行済みストアで確認した絶対パスなしの状態を現行コードで再現できない。既存データは残るが、同じ入口で再生成しても直らない。",
      "detail": "`pipeline/recipes/standard.py:254–260` がモデルのファイル識別情報を設定に入れ、`pipeline/runtime/model_assets.py:44–49` が絶対パスを含む `path` を返す。`pipeline/runtime/execution_plan.py:297–303` と `pipeline/storage/clip_store.py:371–379` がその設定をそのまま記述子へ書く。設定ファイルの構造も、現行writerの `dataset_publication.py:337–343` は `schema` と `path_roots` を持つ一方、移行側の `migrate_scene.py:691–698` は `source_manifest_sha256` とcomponent別設定を持つ。提出記録の3,407文書の走査は移行済みデータに対するもので、現行writerの出力は検証していない。",
      "related_prs": [
        3874
      ]
    },
    {
      "id": "B4",
      "prs": [
        3873
      ],
      "title": "変換の証跡出力先に指定した注釈・評価ファイルが上書きされる",
      "trigger": "`migrate_scene.py` の `--evidence` に、試合内の既存のAI注釈、人手注釈、評価ファイルのいずれかを指定する。実行前の見積もりでも `--apply` でも発生し、追加の障害やタイミングは不要。",
      "failure": "変換用の証跡JSONが既存入力を置き換え、コマンドは成功として終了しうる。`--apply` では目録生成と入力一致の確認後に上書きするため、確定済み目録とも不整合になる。スクリプト内に復元経路はなく、元の入力を別途保存したコピーから戻す必要がある。",
      "detail": "`migrate_scene.py:571–580` は `--evidence` を任意のパスとして受け付ける。760–765行目の入力照合と切り替えの後、768–773行目で出力先の所属や既存ファイルを検査せず書き込む。呼び先の `src/utils/io.py:179–200` は `os.replace` を使う。提出された145ファイルのバイト一致は、証跡を試合外に置いた実行について成立している。",
      "related_prs": [
        3874
      ]
    },
    {
      "id": "B5",
      "prs": [
        3873
      ],
      "title": "準備スクリプトが照合済みと異なるAuto設定で完了できる",
      "trigger": "`prepare_match_analytics.sh --complete` を正しい設定ハッシュで起動し、冒頭の照合後からAuto取り込みまでの間に、設定ファイルを別の有効な設定へ置き換える。実行中のファイル変更が必要だが、試合取り込みとDB準備を挟むため狭い時間窓への介入は不要。",
      "failure": "Autoの取り込み、統計、QAが置き換え後の設定で作られる一方、`input-pins.json` には起動時に指定したハッシュが残る。スクリプトは食い違いを報告せず、完了時の `outputs.sha256` まで発行できる。元の設定と新しい出力先・コンテナで再実行すれば作り直せるが、完了済み出力だけを参照する利用者には設定違いが伝わらない。",
      "detail": "`scripts/prepare_match_analytics.sh:22` で元ファイルを照合し、122行目で同じパスをハッシュ指定なしで渡し、147–149行目で当初の引数を固定値として記録する。`analytics/ingest/auto.py:54–80` は取り込み時点の内容を読み、その内容のハッシュを計算する。`test_prepare_match_analytics.py:178` は起動前の改変を拒否するが、照合したバイトと取り込みが使うバイトの一致は守っていない。"
    }
  ],
  "wait_result": {
    "kind": "local",
    "jobs": [
      {
        "job_id": "20261208T040812Z_ede076c431b2_scene-store-review-match-and-analytics",
        "name": "scene-store-review-match-and-analytics",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 3120.179,
        "log": "[local path]",
        "log_excerpt": "}\n   1494 annotated_sequence/qa/train.jsonl\n    400 annotated_sequence/qa/val.jsonl\n   1894 total\n{\n  \"mode\": \"auto\",\n  \"clips\": 69,\n  \"cells\": 3304\n}\n    807 auto/qa/train.jsonl\n    224 auto/qa/val.jsonl\n   1031 total"
      },
      {
        "job_id": "20261208T040812Z_b56919d40dc1_scene-store-review-blocker-regressions",
        "name": "scene-store-review-blocker-regressions",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 33.189,
        "log": "[local path]",
        "log_excerpt": "tests/integration/tennis_scene/test_blender_export.py ......             [ 45%]\ntests/unit/tennis_scene/generate_dataset/test_pseudo_annotation.py ..... [ 54%]\n.................                                                        [ 88%]\ntests/integration/tennis_scene/test_annotated_sequence.py .              [ 90%]\ntests/integration/tennis_scene/test_multiview_scene_cli.py .....         [100%]\n\n============================= 51 passed in 21.51s ==============================\n..\n----------------------------------------------------------------------\nRan 2 tests in 0.018s\n\nOK"
      },
      {
        "job_id": "20261208T040812Z_aac9b8e7fbdc_scene-store-review-committed-prepush",
        "name": "scene-store-review-committed-prepush",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 272.372,
        "log": "[local path]",
        "log_excerpt": "..................                                                       [ 77%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 77%]\ntests/e2e/development/test_precommit.py ...                              [ 78%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 84%]\n.......                                                                  [ 85%]\ntests/e2e/development/test_readme_layout.py ............................ [ 92%]\n.....                                                                    [ 93%]\ntests/e2e/development/test_ci_test_lanes.py ............................ [100%]\n\n======================= 425 passed in 266.68s (0:04:26) ========================\nPre-push pytest exited 0 in 272.05s"
      }
    ]
  }
}