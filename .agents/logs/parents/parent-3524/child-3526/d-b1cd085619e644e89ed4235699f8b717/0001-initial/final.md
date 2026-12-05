最初に提示する削除候補は、**Clip Studio の旧OpenCV画面 `app.py`・`render.py` の2ファイル、677行**です。現行CLIはブラウザ版を起動し、旧画面は調査したCLI・運用コード・再現スクリプトのどの入口からも到達しませんでした。一方、2本をソースハッシュの入力から除くと、標準パイプラインのキャッシュ識別は変わります。削除を合意する際は、既存storeの `load` を引き続き保証するか、固定clipを `execute` し直すかも判断が必要です。 [#3526の棚卸しコメント](https://github.com/Motoki0705/tennis-lab/issues/3526#issuecomment-7432426702)

調査対象は `codex/parent-3524-issue-3526-primary` の HEAD `8f0a000cd6501c2bf23d1c41e8c3b03bb2a35676` です。Git追跡分は **575ファイル・135,612行**、うちPythonは488ファイル・124,614行でした。`find` の直下 **19ディレクトリ＋11ファイルと表が30/30で一致**し、11ディレクトリの内訳もファイルの重複・欠落は0件です。#3526へ投稿した113行の表と手元の表の一致を確認しました。追跡ファイルの差分は0件で、コミット・PRはありません。 [調査対象のツリー](https://github.com/Motoki0705/tennis-lab/tree/8f0a000cd6501c2bf23d1c41e8c3b03bb2a35676/src/tennis_scene)

## 入口と到達性

- `python -m src.tennis_scene.scripts.run_pipeline` の既定recipeは `standard` です。設定を一切上書きしない場合、`event_detection.method=null` で入力検証が止まります。表の標準はREADMEの実行例どおり `event_detection.method=rule` を指定した経路です。他の既定はDINO・ViTPose-H、StrongSORT++ pose、ConvNeXt-UNet、`ball_points.method=current`、clip単位の校正、ball根拠のside、GVHMR、横断ID無効です。 [標準設定](https://github.com/Motoki0705/tennis-lab/blob/8f0a000cd6501c2bf23d1c41e8c3b03bb2a35676/src/tennis_scene/configs/pipeline.yaml)
- CPU上で3視点の実行計画を組み立てると、標準は**39ノード・21種類**でした。コート、人物と球の2D観測、side・人物対応・alignment、人物と球の三角測量、身体view選択・HMR2・GVHMR・配置、scene組立、イベントまで到達します。FastHMRはHMR2／GVHMRを差し替えて38、ECPoseは視点別の3ノードを追加して42、球の検出・再構成を無効にしsideをplayer根拠にすると32でした。RF-DETR-L＋RTMPose-X、WASB、tracklet DPは39ノードのまま方式を切り替えます。 [実行計画の宣言](https://github.com/Motoki0705/tennis-lab/blob/8f0a000cd6501c2bf23d1c41e8c3b03bb2a35676/src/tennis_scene/pipeline/recipes/standard.py)
- 明示設定には `pipeline_x3d_dpt`、`ball_detection.method=gpt_annotation`、`event_detection.method=refiner|annotation`、`court_kp.mode=video_shared`、`court_side.mode=video_shared`、人物モデルのPyTorch／TensorRT、コートの採用・補正・支持点方式、身体配置のソルバと向きがあります。`player_identity_linking.enabled=true` は `run_video_batch` 専用です。単眼PLCSはPythonからcomponentを差し替える入口で、`cache.source` と `execution.<stage>` は保存済み成果物の `load` と `execute` を選びます。 [パイプラインの契約](https://github.com/Motoki0705/tennis-lab/blob/8f0a000cd6501c2bf23d1c41e8c3b03bb2a35676/src/tennis_scene/pipeline/README.md)
- 実行入口は `scripts/` の23本、パッケージCLIの18本、Blenderの `--python` スクリプト9本です。パッケージCLIは analytics本体・比較・打者評価・選手観測・ポイント判定・全試合DP・confirmation、ball events、Clip Studioレビュー、身体配置評価、Meiji V6、多視点3段、人物補正、未分割、選手視点、3D人物比較です。LOCO・人物評価などは記録済みrunやbenchmarkからPython APIを呼びます。
- `spin setup` は `.spin/bootstrap.sh` から `scripts.setup_installation`、`spin doctor` は `installation_cli.diagnose`、scene用の資産点検は `installation.py` から `scripts.preflight` へ到達します。`pyproject.toml` にはspin登録と配布資産の指定があります。CIからはPostgreSQL analyticsテストと設定変更時のknowledge検査を確認しました。systemd・opsでscene CLIを直接指定するunitは確認できませんでした。 [spin登録](https://github.com/Motoki0705/tennis-lab/blob/8f0a000cd6501c2bf23d1c41e8c3b03bb2a35676/pyproject.toml#L457) · [CI](https://github.com/Motoki0705/tennis-lab/blob/8f0a000cd6501c2bf23d1c41e8c3b03bb2a35676/.github/workflows/ci.yml#L394)
- 5,358 PythonファイルをAST解析し、構文エラーは0件。標準CLIの静的閉包は**142ファイル**で、関数内importと条件分岐を含みます。CLIの起動時は100ファイル、orchestratorのimport後は132ファイルで、それぞれ実際に読み込まれたPythonファイル集合と一致しました。別入口には外部の直接import元39本、Blenderの同梱スクリプト、Alembicのパス読込を含めています。sceneを指すリテラルHydra `_target_` は0件。通常入口から外れる27本のうち25本はknowledge再現コードかbenchmarkから到達し、残る2本が旧OpenCV画面です。

標準以外の実行記録には、共有校正・video batch・dataset生成の11月18日比較、多視点の11月24日と12月3日の比較、未分割・人物補正の11月30日比較、V6統計の12月3日実行があります。component store review・外部球取込・単眼PLCSは、手順や回帰テストまで確認できました。直近の運用実行は未確認です。 [固定7本の比較](https://github.com/Motoki0705/tennis-lab/blob/8f0a000cd6501c2bf23d1c41e8c3b03bb2a35676/knowledge/nodes/tennis_scene/000196-run-i3304-fixed-seven-e2e.md) · [V6の統計](https://github.com/Motoki0705/tennis-lab/blob/8f0a000cd6501c2bf23d1c41e8c3b03bb2a35676/knowledge/nodes/tennis_scene/000180-run-i3276-meiji-v6-analytics.md)

## 提示する順序と判断事項

1. **旧OpenCV画面2本**。最初に、直接importする外部利用の有無と、固定clipのstoreを再計算できるかを確認します。同じ旧画面とテストに限られる `PreviewSourcePool`・`TimelineGeometry`・`format_timecode` は次の小候補です。ブラウザは `PreviewSource`、書出しは共通の時間軸処理を使います。 [Clip Studioの実装一覧](https://github.com/Motoki0705/tennis-lab/blob/8f0a000cd6501c2bf23d1c41e8c3b03bb2a35676/src/tennis_scene/clip_studio/README.md#モジュール)
2. **完了済み比較のコード**。`visualization/ball3d/` と `player_motion_refinement/` は、それぞれ比較描画とV5人物補正の再現をどこまで現行コードで支えるかを判定できます。WASB・tracklet DP・多視点候補選択は設定と再現記録を添えて別候補にします。WASBとtracklet DPは標準の起動時にもimportされるため、削除には共通の呼び出し元の整理が要ります。
3. **旧形式と別入口**。v2ボール注釈の暫定取込、versionless SceneResult v1、Clip Studioの `projects.json` v1は、残す成果物の実物を確認して1件ずつ判断できます。次に、共有court／side、dataset・video batch、未分割・多視点、編集・レビュー、導入・描画のうち何を「現行」に含めるかを決めます。 [保存観測の取込契約](https://github.com/Motoki0705/tennis-lab/blob/8f0a000cd6501c2bf23d1c41e8c3b03bb2a35676/src/tennis_scene/pipeline/imports/README.md#legacy-v2-import)
4. **進行中の親に利用範囲を確認する単位**。#3491/#3523は全試合DP・統計と固定V6、#3476は人物モデル既定化と固定7本、#2492/#2487は代替recipe、#2750/#2712/#2733はイベント入力・教師・比較、#3097は既存注釈基盤の再利用、#2682は固定V3とSceneResult接続です。#2603はBlender書き出しの再利用を計画しており、個別shotの利用は未確認です。#1370はclosedですが、教師生成・軌道補正接続・デモの #1380/#1384/#1385 はopenです。現行の `event_detection.method=refiner` はイベント段です。 [#3491](https://github.com/Motoki0705/tennis-lab/issues/3491) · [#3476](https://github.com/Motoki0705/tennis-lab/issues/3476) · [#3097](https://github.com/Motoki0705/tennis-lab/issues/3097) · [#2603](https://github.com/Motoki0705/tennis-lab/issues/2603) · [#1384](https://github.com/Motoki0705/tennis-lab/issues/1384)
5. **標準経路の簡潔化**。Hydraの境界検証と `run_pipeline.main` が同じ `PipelineRuntimeConfig` を構築します。検証順・拒否条件を保った構築の共有が候補です。`pipeline/provenance/` の16個の互換JSONと分岐は、既存storeの再利用をどこまで保証するかを確定してから扱えます。模擬検証では旧画面2本を除くだけで標準の識別が `7dae41b3…` から `94b02f2f…` に変わりました。固定clipでは、SceneResultの配列・mask・イベントと、計時値・キャッシュ識別の扱いを明示して比較できます。 [実行キーの照合](https://github.com/Motoki0705/tennis-lab/blob/8f0a000cd6501c2bf23d1c41e8c3b03bb2a35676/src/tennis_scene/pipeline/runtime/execution_plan.py#L299)

## 再現手順

worktreeの未追跡ディレクトリに、入口別の全ファイルと外部参照を含む `scan.json`、設定別のimport・実行計画を含む `probe.json`、表の各行の対象ファイルと履歴を含む `units.json` を残しました。 [scan.py](https://github.com/Motoki0705/tennis-lab/blob/8f0a000cd6501c2bf23d1c41e8c3b03bb2a35676/.tmp-issue-3526-inventory/scan.py) · [probe.py](https://github.com/Motoki0705/tennis-lab/blob/8f0a000cd6501c2bf23d1c41e8c3b03bb2a35676/.tmp-issue-3526-inventory/probe.py) · [cache_probe.py](https://github.com/Motoki0705/tennis-lab/blob/8f0a000cd6501c2bf23d1c41e8c3b03bb2a35676/.tmp-issue-3526-inventory/cache_probe.py) · [table.py](https://github.com/Motoki0705/tennis-lab/blob/8f0a000cd6501c2bf23d1c41e8c3b03bb2a35676/.tmp-issue-3526-inventory/table.py)

```bash
git rev-parse HEAD
find src/tennis_scene -mindepth 1 -maxdepth 1 -printf '%y %f\n' | sort
.venv/bin/python -B .tmp-issue-3526-inventory/scan.py
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python -B .tmp-issue-3526-inventory/probe.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B .tmp-issue-3526-inventory/cache_probe.py
.venv/bin/python -B .tmp-issue-3526-inventory/table.py
jq -r '.scene_cli[], .standard_static_all[]' .tmp-issue-3526-inventory/scan.json
git log -1 --format='%ad %s' -- src/tennis_scene/clip_studio/app.py
git log --first-parent -1 --format='%h %s' -- src/tennis_scene/clip_studio/app.py
gh issue list --state open --label 'module: tennis-scene'
```

`scan.py` は `git ls-files` と `rg --hidden --no-ignore` で `src/`・`scripts/`・`tests/`・`knowledge/`・`docs/`・`.agents/`・`.spin/`・`.github/`・`pyproject.toml` の追跡済み参照を検索します。`apps/` は固定版にありません。CPUの計画確認には既存の合成asset fixtureを使いました。共有venvにRF-DETRがないため、このケースは配布版の検査と重みpinを置換して計画のみを確認しました。注釈・共有court／side・横断ID・イベント別方式・X3Dは設定合成とコード上の経路までの確認です。実データの再構成・GPU推論・既存storeの再利用は未検証です。

## 棚卸し表

**A** は標準の処理と共通の起動・保存契約、**B** は別入口・明示設定・記録済み研究、**C** はリポジトリ内の実行入口からの到達を確認できなかったもの、**D** は進行中の課題で具体的な利用または再利用計画があるものです。条件付き機能のB・Dで標準起動時にも読み込まれる場合は、該当行に記載しています。`—` は該当openを確認できなかった箇所です。

パスは原則 `src/tennis_scene/` 相対です。`components/`・`orchestration/` は `pipeline/` 内、`statistics_inputs.py`・`db/` は `analytics/` 内です。K番号は `knowledge/nodes/tennis_scene/000xxx-*.md` を示します。件数・行数は文書、設定、静的資産も含みます。日付・SHAは対象パスの最新更新、PRはその更新を取り込んだfirst-parent履歴です。

### 直下全項目

| 単位 | 件数／行数 | 分類 | 入口・設定 | 主な参照・実績 | 最終更新[local path] | 関連Issue | 削除の影響 |
|---|---:|:---:|---|---|---|---|---|
| `analytics/` | 129／42,439 | D | analytics・point_outcome・全試合DP | `analytics/README.md`、K180・182・193・198 | 2026-12-05 16c73a5be PR #3502 | #3491/#3523、#2543–2545 | 統計・DP・DBを失う |
| `ball_events/` | 7／1,936 | A | 標準のrule、明示annotation、単独CLI | `components/events/event_detection.py`、K097・108 | 2026-12-03 2f4ebc7ba PR #3371 | #2750/#2712/#2733/#2544 | イベント生成・固定注釈の照合を失う |
| `clip_studio/` | 29／5,759 | B | ブラウザ編集・保存済みレビュー | `scripts/clip_studio.py`、`analytics/ingest/score_adapter.py`、K180 | 2026-12-02 a7d62e302 PR #3123 | #2543、#3491は採点用入力 | 同期・クリップ生成・人手スコアの読込に影響 |
| `configs/` | 16／722 | A | Hydra標準・代替recipe・各CLI | `scripts/run_pipeline.py` の `config_name`、K196 | 2026-12-03 8c7697a6f PR #3404 | #3476/#2492/#3289 | 設定合成と各CLIが壊れる |
| `configuration/` | 7／2,015 | A | 標準の境界検証・各CLI設定 | `scripts/run_pipeline.py`、`src/utils/configuration/inventory.py` | 2026-12-03 9d77c3b36 PR #3404 | #3476/#3289 | 設定検証とパス・モデルの束縛を失う |
| `evaluation/` | 43／11,227 | B | 別評価・比較・白紙注釈の集計 | `evaluation/README.md`、K115・165・193 | 2026-12-04 498ab4cc0 PR #3291 | #2492/#2487/#3097/#3491 | 固定比較・注釈評価・再採点を失う |
| `generate_dataset/` | 4／579 | A | 共通manifestの起動依存、dataset生成 | `pipeline/provenance/video_artifact.py`、`src/tasks/slcs/data/dataset.py`、K074 | 2026-11-30 0999b3ce2 PR #2997 | — | manifest利用と増分疑似注釈が壊れる |
| `ground_truth/` | 5／655 | B | 人手正解reader・ball3d評価 | `evaluation/ball3d/annotations.py`、`evaluation/annotation_acceptance.py`、K033・115 | 2026-11-29 7e0d37dfa PR #2888 | #3097の集計契約に関連 | 正解providerとmask区分を読めなくなる。契約は直結注釈集計でも利用 |
| `meiji_v6/` | 6／3,071 | B | `meiji_v6 check-inputs/prepare/release` | `meiji_v6/__main__.py`、K180・182のV6配布入力 | 2026-12-02 63083db51 PR #3156 | #3491/#3523は固定V6を使用 | 固定V6の再生成・配布手順を失う |
| `motion_alignment/` | 7／1,614 | A | 標準GVHMRの身体配置 | `components/body/body_placement.py`、K113・165・196 | 2026-12-03 9d77c3b36 PR #3404 | #3476の後段比較 | SMPLの位置・向きの最適化を失う |
| `multiview_pose/` | 9／1,480 | B | フレーム別3D候補CLI・未分割、V6は保存候補を利用 | `multiview_tracking/association.py`、`unsegmented/stage2.py`、K100・106・196 | 2026-11-29 52ea0f032 PR #2803 | #3491はV6の利用側 | 固定観測からの多視点骨格候補を失う |
| `multiview_scene/` | 8／1,899 | B | 固定骨格からの身体再構成・V6生成・未分割 | `meiji_v6/reconstruction.py`、K106・196 | 2026-12-03 8c7697a6f PR #3404 | #3491はV6の利用側、#2682はSceneResult接続 | 固定カメラ・ボールから身体とsceneを再構成できない |
| `multiview_tracking/` | 13／3,288 | B | 3D時間追跡CLI・V6生成・未分割 | `multiview_tracking/__main__.py`、`unsegmented/stage2.py`、K106・111・196 | 2026-11-29 b08611899 PR #2846 | #3491はV6の利用側 | T2時間ID・選手選別を再生成できない |
| `pipeline/` | 154／24,320 | A | 標準・代替recipe・バッチ・保存観測取込 | `pipeline/README.md`、`tests/integration/tennis_scene/test_recipe_graphs.py`、K196 | 2026-12-04 e51d79e2f PR #3458 | #3476/#2492/#3097/#3289/#1384 | 標準再構成・出力・キャッシュを失う |
| `player_identity/` | 15／3,385 | B | 動画横断ID連結、T2/V5/V6、統計 | `pipeline/orchestration/identity_publication.py`、`meiji_v6/identity.py`、K179–180 | 2026-12-02 63083db51 PR #3156 | #3491の固定入力 | 匿名IDと同一性sidecarを再生成・照合できない |
| `player_motion_refinement/` | 13／3,239 | B | 保存V5の人物補正・比較CLI | `player_motion_refinement/__main__.py`、`knowledge/runs/run-meiji-player-motion-ablation/`、K166 | 2026-11-29 67bcf572a PR #2867 | — | heading補正・SMPL欠落補完の比較を失う |
| `scripts/` | 24／3,427 | A | 標準を含む23 CLI | `src/utils/configuration/inventory.py`、`.spin/bootstrap.sh`、K196 | 2026-12-02 367e42a15 PR #3139 | #3476/#2492/#3097/#2603/#2733 | 単一・バッチ・準備・出力の入口を失う |
| `unsegmented/` | 9／2,563 | B | 未分割の同期映像からAuto ingest向け公開 | `unsegmented/README.md`、`analytics/ingest/auto.py`、K131・160 | 2026-11-30 6135eb0dd PR #2997 | #2961はclosed | 窓抽出・2段目の3D・Auto向け公開を失う |
| `visualization/` | 66／19,101 | B | 描画・レビュー・Blender・比較動画 | `scripts/visualization.py`、`scripts/visualize_component_store.py`、K027・031・172 | 2026-12-03 2ada3b297 PR #3404 | #2603/#1385/#2712/#2682 | 可視化と一部の評価入力を失う |
| `README.md` | 1／547 | A | 標準・別入口の操作説明 | `AGENTS.md`、`docs/installation/README.ja.md` | 2026-12-02 cee875d06 PR #3156 | #3524 | 標準の実行例・出力契約への案内を失う |
| `__init__.py` | 1／21 | A | パッケージimport | `scripts/run_pipeline.py` ほか配下全入口 | 2026-08-06 d3ea9cd2a PR #709 | — | 通常パッケージの境界と概要を失う |
| `archive.py` | 1／192 | A | 標準の保存・別入口のロード | `scripts/run_pipeline.py`、`src/tasks/ball_refiner_3d/inference/scene.py` | 2026-11-29 430344b07 PR #2879 | #1384/#2682 | NPZとsidecarの読み書きを失う |
| `ball_event_labels.py` | 1／30 | A | 標準イベントの分類・詳細ラベル共有 | `ball_event_schema.py`、`src/tasks/event_vlm/schema.py` | 2026-11-29 a175d094f PR #2762 | #2750/#2712/#2733 | シーン・VLM・評価の分類IDが壊れる |
| `ball_event_schema.py` | 1／212 | A | SceneResultの生成・読込・検証 | `schema.py`、`archive.py`、`components/events/event_detection.py` | 2026-11-29 0088a22c1 PR #2888 | #2750/#2712/#2733 | イベント列の互換・検証を失う |
| `installation.py` | 1／471 | B | `spin setup/doctor` から共用 | `installation_cli.py`、`docs/installation/README.ja.md`、K030 | 2026-11-29 02c721024 PR #2851 | — | 導入の環境判定と案内を失う |
| `installation_assets.py` | 1／341 | B | `spin setup/doctor` の資産準備 | `installation_cli.py`、`scripts/prepare_clean_install.py`、K030 | 2026-11-29 5b3a408f3 PR #2851 | — | 固定資産の取得・配置・検証が壊れる |
| `installation_cli.py` | 1／173 | B | `spin setup/doctor` | `.spin/cmds.py`、`scripts/setup_installation.py`、K030 | 2026-11-29 02c721024 PR #2851 | — | setup/doctorの入口が壊れる |
| `player_identity_schema.py` | 1／252 | A | SceneResult検証・v5同一性列 | `schema.py`、`archive.py`、`player_identity/sidecars.py`、K180 | 2026-11-29 430344b07 PR #2879 | #3491の固定入力 | 標準のschema importとv5検証が壊れる |
| `preflight.py` | 1／317 | B | `scripts.preflight`・`spin doctor` | `installation.py`、`tests/benchmarks/pipeline_preflight.py`、K030 | 2026-11-29 cf6f2f84a PR #2861 | #3476の資産準備に関連 | 推論前の資産診断を失う |
| `schema.py` | 1／337 | A | SceneResult、再構成・保存・統計 | `archive.py`、`pipeline/components/scene/assembly.py`、`src/tasks/slcs/data/annotation.py` | 2026-11-29 430344b07 PR #2879 | #2682/#1384/#2750 | シーンの共有型・mask契約が壊れる |

依頼文に例示された `rendering/`・`chat_annotation/`・`blender_export/` は直下にはなく、該当する機能は `visualization/rendering/`・`pipeline/direct_annotation/`・`visualization/blender/export/` にあります。

### `analytics/` の内訳

| 単位 | 件数／行数 | 分類 | 入口・設定 | 主な参照・実績 | 最終更新[local path] | 関連Issue | 削除の影響 |
|---|---:|:---:|---|---|---|---|---|
| `analytics/直下（statistics群以外）` | 15／5,877 | D | analytics CLI・幾何・イベント・打者・指標 | `statistics_inputs.py`、K180・193 | 2026-12-05 5e2a86b35 PR #3502 | #3491/#3523、#2544/#2545 | 統計の前処理とCLIが壊れる |
| `analytics/statistics*.py` | 11／5,389 | D | C21と全試合DP統計 | `analytics/comparison/__main__.py`、K193 | 2026-12-04 1b0cd1b5b PR #3461 | #3491/#3523 | 主要チームスタッツの再生成を失う |
| `analytics/comparison/` | 11／3,033 | D | 比較CLI・保存DBと観測streamの比較 | `knowledge/runs/run-i3449-sequence-error-propagation/`、K193 | 2026-12-04 49bdb9a98 PR #3461 | #3491/#3523 | 制御条件・観測劣化・採点の比較に影響 |
| `analytics/db/` | 24／8,467 | D | DB upgrade/query/publish | `db/connection.py` のAlembic、`.github/workflows/ci.yml` のPG、K180 | 2026-12-04 3380b83b3 PR #3512 | #3491/#3523/#2545 | DBの新規作成・更新・保存済み統計を失う |
| `analytics/hitter_eval/` | 3／473 | B | 打者採点CLI | `knowledge/runs/run-i2759-v4-hitter-rule-eval/README.md` | 2026-11-30 ef91574ea PR #2998 | #2750の打者headは未決 | 固定v4の打者推定比較を失う |
| `analytics/identity/` | 5／1,385 | B | 監査・選手ID帰属 | `analytics/statistics_attribution.py`、`knowledge/runs/run-meiji-v5-identity-attribution-audit/` | 2026-12-03 3e0dbefb8 PR #3371 | #3491の選手帰属に関連 | 固定版別の選手ID監査・帰属に影響 |
| `analytics/ingest/` | 14／3,975 | D | 手動・hybrid・Auto ingest、観測劣化再生 | `analytics/__main__.py`、K180・193 | 2026-12-05 16c73a5be PR #3502 | #3491/#3523/#2543/#2545 | DB取込・比較用streamを作れなくなる |
| `analytics/outcome_gt/` | 4／623 | D | 得点・終了原因参照 | `analytics/point_outcome/sequence/evaluate_confirmation.py`、K198 | 2026-11-30 0235d47ca PR #3007 | #3491 | 誤確定の採点と人手参照の読込を失う |
| `analytics/player_observations/` | 6／2,082 | D | V6選手観測の抽出・固定 | `analytics/point_outcome/sequence/player_evidence.py`、K179・182 | 2026-12-04 f015c8e26 PR #3461 | #3491 | サーブ・返球・コートエンド観測を失う |
| `analytics/point_outcome/（sequence以外）` | 15／5,170 | D | Autoポイント・スコア台帳・局所判定 | `analytics/point_outcome/README.md`、K124・126・182 | 2026-12-05 16c73a5be PR #3502 | #3491/#3523 | 点境界・得点候補・統計入力を失う |
| `analytics/point_outcome/sequence/` | 21／5,965 | D | 全試合DP・confirmation CLI | `knowledge/runs/run-meiji-v6-annotated-sequence/`、K182・198 | 2026-12-05 16c73a5be PR #3502 | #3491/#3523 | DPと誤確定評価を失う |

### `ball_events/` の内訳

| 単位 | 件数／行数 | 分類 | 入口・設定 | 主な参照・実績 | 最終更新[local path] | 関連Issue | 削除の影響 |
|---|---:|:---:|---|---|---|---|---|
| `ball_events/規則・観測` | 4／678 | A | 標準のrule・単独CLI | `pipeline/components/events/event_detection.py`、K097 | 2026-12-03 2f4ebc7ba PR #3371 | #2712/#2544 | 既存の規則イベントを作れなくなる |
| `ball_events/__main__.py` | 1／294 | B | 保存sceneを使う単独比較CLI | `ball_events/README.md`、K097 | 2026-11-29 7e0d37dfa PR #2888 | #2712 | 単独のルール走査・比較を失う |
| `ball_events/annotation.py` | 1／276 | D | 明示annotation・イベント教師。標準起動でも読込 | `src/tasks/event_vlm/upstream.py`、K108 | 2026-11-29 7e0d37dfa PR #2888 | #2750/#2712/#2733 | 固定manifest照合、注釈入力と教師の生成に影響 |
| `ball_events/meiji_benchmark.py` | 1／688 | D | Meijiベンチマーク生成・VLMのV4 pin | `scripts/build_meiji_event_benchmark.py`、`src/tasks/event_vlm/sources.py`、K108 | 2026-12-02 cee875d06 PR #3156 | #2750/#2733/#2682 | 配布版の再検証とVLMの参照を失う |

### `clip_studio/` の内訳

| 単位 | 件数／行数 | 分類 | 入口・設定 | 主な参照・実績 | 最終更新[local path] | 関連Issue | 削除の影響 |
|---|---:|:---:|---|---|---|---|---|
| `clip_studio/app.py・render.py` | 2／677 | C | 旧OpenCV GUI | `clip_studio/README.md` の旧実装記載、`tests/unit/tennis_scene/clip_studio/test_render.py` | 2026-09-11 6eca99642 PR #868 | — | 旧GUIを直接importする外部利用者がいれば影響 |
| `clip_studio/ブラウザ・共通部` | 25／4,187 | B | 編集・レビュー・同期・書出し・得点 | `scripts/clip_studio.py`、`analytics/ingest/score_adapter.py`、K180 | 2026-12-02 a7d62e302 PR #3123 | #2543、#3491は得点台帳入力 | 新規データ準備と手動記録の利用に影響 |
| `clip_studio/{project,score_chain}.py` | 2／895 | D | ブラウザ、GT/hybrid統計の人手score入力 | `analytics/ingest/score_adapter.py`、K180 | 2026-12-02 a7d62e302 PR #3123 | #3491/#3523/#2543 | 保存済みスコアと手動台帳を読めなくなる |

### `configs/` の内訳

| 単位 | 件数／行数 | 分類 | 入口・設定 | 主な参照・実績 | 最終更新[local path] | 関連Issue | 削除の影響 |
|---|---:|:---:|---|---|---|---|---|
| `configs/標準` | 4／428 | A | 標準Hydra合成 | `scripts/run_pipeline.py`、K196 | 2026-12-03 9d77c3b36 PR #3404 | #3476/#3289 | 標準の設定が展開できない |
| `configs/recipe/{fasthmr,ecpose}.yaml` | 2／7 | D | 明示recipe切替 | `pipeline/{FASTHMR,ECPOSE}.md`、K092、`knowledge/runs/run-meiji-player-model-comparison/` | 2026-12-03 9d77c3b36 PR #3404 | #2492/#2487 | 別recipeを選択できない |
| `configs/{generate_dataset,run_video_batch}.yaml` | 2／49 | B | 登録済みdataset・videoの入口 | `scripts/{generate_dataset,run_video_batch}.py`、K071・074・196 | 2026-12-03 555cf111f PR #3385 | #3289の再現に関連 | 疑似注釈・バッチの設定が展開できない |
| `configs/pipeline_x3d_dpt.yaml` | 1／23 | B | X3D/CSN＋DPT T32設定 | `pipeline/README.md`、K071・074 | 2026-11-16 b445a98ac PR #2155 | #1752はclosed | 固定比較の球モデル条件を再生成できない |
| `configs/Clip Studio・可視化・Blender` | 7／215 | B | 各Hydra CLI | 各 `scripts/` の `config_name`、K027・031・172 | 2026-10-21 ed0811d62 PR #1339 | #2603/#1385 | 編集・描画・書出しの設定が展開できない |

### `configuration/` の内訳

| 単位 | 件数／行数 | 分類 | 入口・設定 | 主な参照・実績 | 最終更新[local path] | 関連Issue | 削除の影響 |
|---|---:|:---:|---|---|---|---|---|
| `configuration/{__init__,common,pipeline}.py` | 3／1,012 | A | 標準と共通検証 | `scripts/run_pipeline.py`、`src/utils/configuration/inventory.py` | 2026-12-03 9d77c3b36 PR #3404 | #3476/#3289 | 既定と明示設定の受付・検証が壊れる |
| `configuration/dataset.py` | 1／96 | B | バッチ・dataset。標準起動でもschemaを読込 | `configuration/pipeline.py` の `_GENERATE_SCHEMA`、K074 | 2026-11-29 9749101c3 PR #2798 | — | 生成設定が壊れ、現状は標準importも失敗する |
| `configuration/{clip_studio,visualization,blender}.py` | 3／907 | B | 編集・描画・Blenderの型と検証 | `src/utils/configuration/inventory.py`、K027・031 | 2026-11-29 9749101c3 PR #2798 | #2603/#1385 | 各別CLIの入力・PATH検証が壊れる |

### `evaluation/` の内訳

| 単位 | 件数／行数 | 分類 | 入口・設定 | 主な参照・実績 | 最終更新[local path] | 関連Issue | 削除の影響 |
|---|---:|:---:|---|---|---|---|---|
| `evaluation/直下README・初期化` | 4／434 | B | 評価の手順と名前空間 | `evaluation/ball3d/README.md`、K115 | 2026-11-29 48a841dbd PR #2837 | — | 評価の使い方と通常パッケージ境界を失う |
| `evaluation/annotation_acceptance.py` | 1／111 | D | `ball_detection.method=gpt_annotation` 時の受理集計 | `pipeline/orchestration/orchestrator.py`、`tests/unit/tennis_scene/evaluation/test_annotation_acceptance.py` | 2026-11-29 7e0d37dfa PR #2888 | #3097の比較基盤 | 直結注釈のcoverage記録を失う |
| `evaluation/ball3d/（retriangulation以外）` | 18／4,831 | B | 固定校正LOCO・球3D評価と再生 | `scripts/build_loco_geometry.py`、`knowledge/runs/run-meiji-ball-selector-comparison/`、K115 | 2026-12-01 a46902d6f PR #3156 | #3097/#1380の比較に関連 | 評価の母集団・注釈・固定比較を失う |
| `evaluation/ball3d/retriangulation.py` | 1／165 | D | C23観測劣化・再三角測量 | `knowledge/runs/run-i3449-sequence-error-propagation/degraded.py`、K193 | 2026-12-03 e900b9400 PR #3371 | #3491 | 入力摂動後の3D再現を失う |
| `evaluation/body_placement/` | 12／4,008 | B | 保存入力での身体配置再生・採点 | `evaluation/body_placement/__main__.py`、K113・165 | 2026-12-03 321db02e9 PR #3404 | #3476は後段品質のみ関連 | ソルバ・headingの比較を失う |
| `evaluation/player_pose/` | 7／1,678 | D | 姿勢・検出の固定疑似GT評価 | `knowledge/runs/run-meiji-player-model-comparison/`、`tests/benchmarks/people_model_parity.py`、K091 | 2026-12-02 e32943fe9 PR #3291 | #2492/#2487 | 人物モデルの比較を再実行できない |

### `generate_dataset/` の内訳

| 単位 | 件数／行数 | 分類 | 入口・設定 | 主な参照・実績 | 最終更新[local path] | 関連Issue | 削除の影響 |
|---|---:|:---:|---|---|---|---|---|
| `generate_dataset/manifest.py・初期化` | 2／453 | A | 標準起動・SLCS・dataset/batch | `pipeline/provenance/video_artifact.py`、`src/tasks/player_association/review/reader.py`、K074 | 2026-11-30 0999b3ce2 PR #2997 | — | 標準のimportとdataset読込を損なう |
| `generate_dataset/pseudo_annotation.py・README` | 2／126 | B | 増分疑似注釈 | `scripts/generate_dataset.py`、K074 | 2026-11-29 7e0d37dfa PR #2888 | — | 学習用注釈の生成を失う |

### `pipeline/` の内訳

| 単位 | 件数／行数 | 分類 | 入口・設定 | 主な参照・実績 | 最終更新[local path] | 関連Issue | 削除の影響 |
|---|---:|:---:|---|---|---|---|---|
| `pipeline/直下（標準契約）` | 5／1,085 | A | 型・フレーム格子・標準手順 | `pipeline/recipes/standard.py`、K196 | 2026-12-03 4fffcdffb PR #3385 | #3476/#3289 | ノードIO・共通フレーム格子が壊れる |
| `pipeline/{ECPOSE,FASTHMR}.md` | 2／99 | D | 代替recipeの操作説明 | `pipeline/README.md`、K092、`knowledge/runs/run-meiji-player-model-comparison/` | 2026-11-26 0fb9845e8 PR #2610 | #2492/#2487 | 代替recipeの入力・資産・操作契約を失う |
| `pipeline/components/ball/（非既定群以外）` | 9／1,107 | A | 既定の検出・点選択・平滑化・三角測量 | `pipeline/recipes/standard.py`、K071・196 | 2026-11-29 900572356 PR #2835 | #3289/#1380/#1384 | 既定ボール3Dとmaskを失う |
| `pipeline/components/ball/{ball_annotations,annotation_triangulation}.py` | 2／218 | D | 白紙／保存観測の注釈取込。標準起動でも読込 | `pipeline/imports/video_ball_annotations.py`、`pipeline/direct_annotation/README.ja.md` | 2026-11-29 043065826 PR #2794 | #3097/#1380 | 注釈を使った固定幾何の再処理を失う |
| `pipeline/components/ball/selection/{wasb,tracklet_dp,multiview}.py` | 3／610 | B | 非既定の2D選択と研究用多視点再選択。前2本は起動時読込 | `components/ball/ball_points.py`、K115・160、`knowledge/runs/run-i3029-ball-acceptance-multiview/` | 2026-12-01 3acd71577 PR #3034 | #3029はclosed | 非既定方式・候補評価の再現を失う |
| `pipeline/components/body/（非既定recipe以外）` | 8／1,953 | A | GVHMR・選択・配置 | `pipeline/recipes/standard.py`、K165・196 | 2026-12-03 2ada3b297 PR #3404 | #3476/#2682 | 既定の身体推定・配置を失う |
| `pipeline/components/body/{ecpose,fasthmr}.py・input_assembly/ecpose.py` | 3／449 | D | 代替recipe。標準起動でも読込 | `pipeline/recipes/{standard,assets}.py`、K092、`knowledge/runs/run-meiji-player-model-comparison/` | 2026-11-29 cf6f2f84a PR #2861 | #2492/#2487 | モデル差替えと保存互換を失い、現状は標準importも失敗する |
| `pipeline/components/court/` | 7／1,020 | A | 固定カメラのコート・side・alignment | `pipeline/recipes/standard.py`、K071・196 | 2026-11-29 7e0d37dfa PR #2888 | #3289/#1380 | 各viewの幾何と座標系が壊れる |
| `pipeline/components/events/` | 2／270 | A | 標準例のruleと明示refiner/annotation | `pipeline/recipes/standard.py`、K097・108 | 2026-11-29 7e0d37dfa PR #2888 | #2712/#2750/#2733 | 最終sceneのイベント段と版選択が壊れる |
| `pipeline/components/people/（横断ID以外）` | 10／1,837 | A | 人物2D・追跡・対応・3D | `pipeline/recipes/standard.py`、K196、`src/tasks/player_detection/evaluation/person_sources.py` | 2026-12-03 1a39507e6 PR #3385 | #3476/#3289 | 標準の人物観測・再構成を失う |
| `pipeline/components/people/{player_identity_features,kpr_identity_features}.py` | 2／456 | B | `player_identity_linking.enabled=true` | `pipeline/recipes/standard.py` の条件付きimport、`pipeline/orchestration/video_batch.py`、K180 | 2026-11-30 790dbf78a PR #2955 | #3491の選手ID入力に関連 | バッチの選手ID特徴抽出とRe-IDを失う |
| `pipeline/components/scene/（monocular_plcs以外）・components/__init__.py` | 4／208 | A | SceneResultの組立 | `pipeline/recipes/standard.py`、K196 | 2026-11-29 a21d8709c PR #2816 | #3476/#1384 | 出力配列・有効性maskを組み立てられない |
| `pipeline/components/scene/monocular_plcs.py` | 1／1,175 | B | Python APIの単眼PLCS component overrides。起動時読込 | `pipeline/README.md`、`tests/unit/tennis_scene/pipeline/components/test_monocular_plcs.py` | 2026-11-29 a21d8709c PR #2816 | — | 単眼骨格の明示経路を失う。最近の実行記録は未確認 |
| `pipeline/direct_annotation/・input_assembly/ball_annotations.py` | 5／685 | D | `ball_detection.method=gpt_annotation`。起動時読込 | `pipeline/orchestration/orchestrator.py`、`pipeline/direct_annotation/README.ja.md` | 2026-11-29 7e0d37dfa PR #2888 | #3097 | 白紙注釈・再開・保存済み証拠の束縛を失う |
| `pipeline/imports/固定幾何・v3観測` | 4／458 | D | 直結注釈と保存幾何、固定観測の公開。起動時読込 | `pipeline/direct_annotation/__init__.py`、`multiview_scene/recipe.py` | 2026-11-29 7e0d37dfa PR #2888 | #3097/#1380 | 固定観測の取込・公開と関連importが壊れる |
| `pipeline/imports/ball_annotations.py` | 1／99 | B | v2注釈のベンチ・保存観測再生 | `tests/benchmarks/component_pipeline.py`、`knowledge/runs/run-multiview-pose-link-recall-20261124/recover_holdout_camera.py` | 2026-11-29 043065826 PR #2794 | #1380のv2入力に関連 | 旧注釈を使う再現と採点を失う |
| `pipeline/imports/外部球・README` | 7／1,748 | B | 外部ballのpublish/restore | `scripts/import_external_ball.py`、`pipeline/imports/README.md` | 2026-11-29 7e0d37dfa PR #2888 | #3097は関連、直接利用未確認 | 外部位置の反映・復旧を失う |
| `pipeline/imports/scene_events.py` | 1／157 | D | 固定イベントの結合・検証 | `ball_events/meiji_benchmark.py`、K108 | 2026-11-29 a21d8709c PR #2816 | #2750/#2733 | 固定イベント版の再生成に影響 |
| `pipeline/input_assembly/（別出し2本以外）` | 7／443 | A | 標準ノード間の入力束縛 | `pipeline/recipes/standard.py`、K196 | 2026-11-29 94208cd1a PR #2835 | #3476/#3289 | 保存観測と各stageの接続が壊れる |
| `pipeline/orchestration/単一・共通` | 6／683 | A | 単一clipのsource→計画→実行 | `scripts/run_pipeline.py`、K196 | 2026-12-03 555cf111f PR #3385 | #3476/#3289 | 再構成の起動・入出力検証を失う |
| `pipeline/orchestration/バッチ・公開` | 5／1,405 | B | video batch・dataset生成・成果物公開 | `scripts/{run_video_batch,generate_dataset}.py`、`src/tasks/slcs/data/annotation.py`、K071・074 | 2026-12-03 4fffcdffb PR #3385 | #2492/#3476/#3289 | 登録clipの共通実行と学習用公開を失う |
| `pipeline/provenance/` | 21／1,430 | A | 全srcハッシュ・互換表・入出力識別 | `orchestration/orchestrator.py`、`tests/integration/tennis_scene/test_fp32_cache_compatibility.py` | 2026-12-04 e51d79e2f PR #3458 | #3476/#3097 | 実行キー・保存ログ・成果物の照合に影響 |
| `pipeline/recipes/` | 4／1,020 | A | 標準および代替のグラフと資産 | `orchestration/orchestrator.py`、`tests/integration/tennis_scene/test_recipe_graphs.py`、K196 | 2026-12-03 74bdb97d1 PR #3404 | #3476/#2492/#3097 | 処理順・設定・モデルの束縛を失う |
| `pipeline/runtime/` | 10／2,644 | A | 実行・worker・モデル管理とロード | `orchestration/orchestrator.py`、`scripts/tensorrt.py`、K196 | 2026-12-03 881790ee2 PR #3385 | #3476/#2492 | 標準実行・batch資源共有が壊れる |
| `pipeline/storage/` | 6／1,110 | A | artifact/scene保存と読込 | `runtime/runner.py`、`src/submodules/visualization/review/store.py`、`src/tasks/slcs/data/annotation.py` | 2026-12-03 555cf111f PR #3385 | #2750/#3097 | scene公開と下流の採用版参照を失う |
| `pipeline/video_court/` | 11／1,108 | B | `court_kp.mode=video_shared` と評価。標準起動でも一部読込 | `orchestration/orchestrator.py`、`scripts/build_loco_geometry.py`、K064・071 | 2026-11-30 0999b3ce2 PR #2997 | #3289の成功条件 | 共通校正・driftの再利用を失う |
| `pipeline/video_court_side/` | 8／843 | B | `court_side.mode=video_shared`。標準起動でも一部読込 | `orchestration/orchestrator.py`、`unsegmented/stage2.py`、K071・131 | 2026-11-29 0088a22c1 PR #2888 | #3289の共有校正周辺 | 動画共有side判定と固定向きの再利用を失う |

### `player_identity/` の内訳

| 単位 | 件数／行数 | 分類 | 入口・設定 | 主な参照・実績 | 最終更新[local path] | 関連Issue | 削除の影響 |
|---|---:|:---:|---|---|---|---|---|
| `player_identity/linking_config.py` | 1／130 | B | バッチ横断ID設定。標準の設定パーサも読込 | `configuration/pipeline.py`、`pipeline/orchestration/video_batch.py` | 2026-11-29 ac08d5cbd PR #2879 | #3491の選手ID入力に関連 | ID連結設定に加え現状の標準起動に影響 |
| `player_identity/連結・sidecar・再現` | 14／3,255 | B | バッチ横断ID・T2/V5/V6ビルダー・統計 | `scripts/build_meiji_tracking_identity.py`、`meiji_v6/identity.py`、`analytics/identity/`、K179・180 | 2026-12-02 63083db51 PR #3156 | #3491の固定入力 | レジストリ再作成・評価・照合を失う |

### `scripts/` の内訳

| 単位 | 件数／行数 | 分類 | 入口・設定 | 主な参照・実績 | 最終更新[local path] | 関連Issue | 削除の影響 |
|---|---:|:---:|---|---|---|---|---|
| `scripts/{__init__,run_pipeline}.py` | 2／88 | A | 標準単一clip | `README.md`、`scripts/prepare_clean_install.py`、K196 | 2026-11-29 9749101c3 PR #2798 | #3476/#3289 | 標準CLIを失う |
| `scripts/{generate_dataset,run_video_batch}.py` | 2／173 | B | dataset・video batch | `README.md`、K071・074・196 | 2026-11-29 773c01737 PR #2888 | #3289の再現に関連 | 疑似注釈生成と動画横断バッチを失う |
| `scripts/build_meiji_event_benchmark.py` | 1／111 | D | Meiji v3–v5の作成 | `README.md`、K108 | 2026-11-29 7b9286590 PR #2786 | #2750/#2733/#2682 | 固定版再生成・検証を失う |
| `scripts/import_external_ball.py` | 1／253 | B | 外部球publish/restore | `pipeline/imports/README.md`、`tests/integration/tennis_scene/` の外部球回帰 | 2026-11-29 2450ab936 PR #2791 | #3097は関連、直接利用未確認 | 外部位置の反映・復旧を失う |
| `scripts/{build_loco_geometry,build_meiji_tracking_identity}.py` | 2／514 | B | LOCO固定幾何、T2 ID追跡・注釈・link | `evaluation/ball3d/README.md`、`player_identity/README.md`、K115・179 | 2026-12-02 a24e531d6 PR #3139 | #3491のV6入力に関連 | 固定幾何と同一性側の準備を失う |
| `scripts/{preflight,setup_installation}.py` | 2／170 | B | preflight・`spin setup` | `.spin/bootstrap.sh`、`docs/installation/README.ja.md`、K030 | 2026-11-29 5e7562933 PR #2851 | — | 導入・モデル資産点検を失う |
| `scripts/tensorrt.py` | 1／291 | D | TRT export/照合 | `pipeline/README.md`、K196、`knowledge/runs/run-meiji-player-model-comparison/` | 2026-11-29 9749101c3 PR #2798 | #3476/#2492 | RF-DETR/RTMPose等のTRT準備・比較を失う |
| `scripts/qualify_gvhmr_tensorrt.py` | 1／188 | B | GVHMRのONNX/TRT比較 | `knowledge/runs/run-i2363-trt-player-video/run.py` | 2026-11-23 71b132ed4 PR #2433 | #3476の固定比較に関連 | GVHMRの単独検証CLIを失う |
| `scripts/clip_studio.py` | 1／50 | B | ブラウザ編集 | `clip_studio/README.md`、`tests/integration/tennis_scene/test_clip_studio_web.py` | 2026-11-29 9749101c3 PR #2798 | #2543 | 同期編集・書き出しの入口を失う |
| `scripts/{visualization,visualize_tasks,visualize_component_store}.py` | 3／955 | B | 描画・タスク観測・gallery | `visualization/review/README.md`、`scripts/prepare_clean_install.py`、K030・031 | 2026-11-29 7e0d37dfa PR #2888 | #1385 | シーン・観測・保存storeの確認を失う |
| `scripts/export_blender*.py` | 4／266 | D | Blender各bundleの生成 | `visualization/blender/export/README.md`、K027 | 2026-11-29 773c01737 PR #2888 | #2603、#1385は別のデモ | 書き出しとショット再現を失う |
| `scripts/*player_view*.py` | 4／368 | B | カメラ出力・Blender準備・安定化・公開 | `visualization/player_view/README.md`、K172 | 2026-11-09 d13399342 PR #1785 | #1723はclosed、#2603は関連 | 選手視点動画の再生成・公開を失う |

### `visualization/` の内訳

| 単位 | 件数／行数 | 分類 | 入口・設定 | 主な参照・実績 | 最終更新[local path] | 関連Issue | 削除の影響 |
|---|---:|:---:|---|---|---|---|---|
| `visualization/{__init__.py,rendering/}` | 5／909 | D | 標準の保存sceneの描画・デモ | `scripts/visualization.py`、`scripts/visualize_tasks.py`、K029・031 | 2026-11-29 7e0d37dfa PR #2888 | #1385/#2682 | 3D描画・同期カメラ比較・公開デモに影響 |
| `visualization/review/` | 11／1,566 | B | 採用artifactのgallery/webとタスク可視化 | `scripts/{visualize_component_store,visualize_tasks}.py`、`visualization/review/README.md` | 2026-11-29 7e0d37dfa PR #2888 | — | 診断・同期表示・storeの検査を失う |
| `visualization/ball3d/` | 4／994 | B | 評価レポート・比較描画 | `knowledge/runs/run-ball3d-integrated-comparison-20261104/`、K041 | 2026-11-29 2450ab936 PR #2791 | #1380の比較に関連 | 評価動画・表の再現を失う |
| `visualization/blender/（shots以外）` | 15／4,348 | D | 保存sceneのBlender書き出し各種 | `scripts/export_blender*.py`、K027・172 | 2026-12-03 2ada3b297 PR #3404 | #2603 | 再構成をBlenderで再生するbundleを失う |
| `visualization/blender/shots/` | 12／6,061 | B | Blender `--python` の描画と検証 | `visualization/blender/export/README.md`、K027・172 | 2026-11-09 d13399342 PR #1785 | #2603は個別ショットの使用状況が未確認 | 光線・復元・選手視点の演出と検証を失う |
| `visualization/player_view/（assets.py以外）` | 12／3,140 | B | 選手視点bundle・Blender | `scripts/publish_player_views.py`、K172 | 2026-12-02 babc9b613 PR #1785 | #1723はclosed、#2603は関連 | 視点動画の再生成を失う |
| `visualization/player_view/assets.py` | 1／55 | D | 選手視点とRefinerの身体kinematics資産 | `src/tasks/ball_refiner_3d/post_training/motion.py`、K172 | 2026-11-08 25b7c9b4a PR #1744 | #2712 | 資産ロードとRefinerの身体特徴生成を失う |
| `visualization/pose_comparison/` | 6／2,028 | B | 保存済み多視点骨格・追跡の比較ページ | `README.md`、K100・106、`pyproject.toml` のHTML同梱 | 2026-11-29 a21d8709c PR #2816 | #2492に関連 | 人物経路の新旧比較を再生成できない |

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}