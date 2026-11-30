# 後段の人物時系列処理の設計案

## 入力と保存契約

`player_motion_refinement` は公開対象のraw sceneと同じclip・人物順・時刻を参照する独立したCPU componentとする。入力は `SceneResult`、`placed_bodies`、`body_parameters`、同じカメラ基準の実測COCO17・support・追跡情報。保存済みmultiview版は各descriptorの依存refを照合する。body artifactが違う版や互換性不明なsegmentの組合せは拒否する。

`RefinedPlayerMotion` は `refined_player_motion` v1として `ClipStore.publish` と `ArtifactCodec` で保存する。比較用CLIも同じ型を読み書きし、入力storeと別の出力storeを要求する。データの主軸は **raw player ID × clipの元frame** とし、参照の改訂を検出できるようrawのartifact ID、descriptor SHA-256、export SHA-256（比較CLIでarchiveを読む場合）、上流ref、実行commit、設定、court基準、source frame/timestamp、FPS、body model・regressor・topology hashを記録する。

| 出力 | 契約 |
|---|---|
| root | court metreのjoint0位置、独立valid mask、出所 |
| heading | 正面（モデル+Z）の水平角と有効性、正規化したcourt回転、独立valid maskと出所。描画互換の左軸yawと補償回転は同じ (R\) から導出 |
| pose | ネイティブ局所回転とjoint名／順序、source segment、独立valid maskと出所。betasとscaleは追跡ID／互換segment内で固定 |
| mesh / joints | 一つの身体状態から同時生成したgeometry。保存済み外形を再利用できるyaw-only条件ではjoint0を中心に同じ世界回転を両方へ適用。補完区間はネイティブposeから生成。raw実測COCO17は別配列 |
| 根拠 | field別の支持視点、左右source frame、欠落長、元confidence、補正量、手法、棄却コード、IDの曖昧性、不確実性の有無、実際に参照した最新source frame。rawの観測／有効／棄却maskは参照の照合で保全 |

出所は `observed_supported`（保存済みで観測支持あり）、`corrected`（根拠のある補正）、`recovered`（追加の実測支持から回収）、`interpolated`（両端から推定）、`predicted`（片側予測、初期比較では生成不可）、`unavailable`（根拠不足）。rootに支持があってもheadingまたはposeは別に欠落し得る。mesh validは三つの有効な身体状態と整合したgeometryから決める。

## 比較と実運用

- 比較用CLIはsplitと構成 E0〜E6 を明示し、固定manifestに照合したCPU処理を各条件1回実行する。validationで採否閾値・強い幾何支持の定義・人工破損配置／seed・固定採点点を確定しIssueへ記録してからtestを開く。スコアは共通maskとcoverageを併記し、clip単位で差分を取る。
- A1/A2はcourt +Z回りの補正をrootに左から掛ける。既存の左軸yaw `atan2(R[1,0],R[0,0])` を求め直し、補償axis-angleは `R.T @ Rz(archive_yaw) @ A` で再符号化する。yawだけ更新すると、解剖学的正面と傾きの関係が揃わない。±π、軸投影退化、短い欠落、実際のsource frame差を処理する。
- C1はroot線形補間とroot／各局所関節のSLERP。C2は欠落rootだけを局所GPに変える。出力前に同一ID・時間連続性・body model・segment・betas/scaleを照合し、変更対象fieldのみ補完する。現行trackingの接続や既存Blenderの頂点補間を補完の確証に使わない。
- mesh棄却でarchiveの姿勢が空でも、ネイティブのGVHMRパラメータが同時刻に残ることがある。Cの比較では姿勢の元位置・出所を確認し、rawにrootとheadingが残るframeではそれらを固定する。補完した後も元の棄却理由を保持し、固定採点点で、観測との不整合や床・足の破綻が増えた区間を特定する。
- `standard_definition()` で `standard_scene_node()`（`scene_assembly` または `event_detection`）と配置／body／観測artifactに依存する後段nodeを登録する。`ClipExecution.scene_node` と `PlanExecutor.finalize_clip()` はraw型の公開に使用し、完了条件に後段refの検証を加える。 `multiview_scene/recipe.py::make_clip_execution()` の保存済み経路は同じcomponentへ異なる入力adapterで接続できる。
- `scripts/visualization.py` の入口、`MultiviewSceneRenderer.__init__()/render()` と `TennisSceneRenderer._render_players_v2()` に必須の `raw|refined` 選択と型付き人物入力を通す。refined選択時はroot／heading／pose由来の描画maskを使用し、補完frameを表示で識別する。 `player_view/bundle.py::export_player_view_bundle()` も同じ選択を伝搬する。
- `scripts/export_blender.py` と `visualization/blender/export/bundle.py::export_blender_bundle()` の `BlenderBundleConfig` に必須選択を加える。raw選択時は保存済みmeshと `player_smpl_valid` を用い、頂点補間の上限を0 frameとする。refined選択時は後段で生成したmeshを別成果物のmask・出所と共にPC2へ保存する。 `export/placement.py` の配置診断bundleは独自のtrace入口なので、共有の表示選択が必要な場合に限りadapterを置く。 [#2743の表示方針](https://github.com/Motoki0705/tennis-lab/issues/2743#依存関係進め方)

## #2742に求めるtrace

| 単位 | 必要な情報 |
|---|---|
| run / clip | raw scene・配置・GVHMR・観測・カメラartifact ID／SHA、実行commitと解決設定、fps、元時間軸、camera順、court基底と回転方向、body modelとネイティブ関節順・topology |
| player-frameキー | clip ID、raw track ID、固定のplayer軸index、カメラID、body segment ID、元clip frame・各カメラの元frame・timestamp、GVHMRの実sample／補間maskと直近の左右sample |
| stage値 | incam root (R_{incam}\)、camera extrinsic (R_{cam}\)、court (R_{source}\)、補正角 (\psi\)、(R_{final}\)、左軸yawと正面heading、root位置、scale、betas参照。段階ごとのvalidity、wrap基準・投影ノルム、物理dtによるSO(3)の角速度／角加速度のcourt Zと水平成分 |
| 観測とゲート | rawの観測／3D/root/heading/mesh mask、関節ごとのview支持・confidence・再投影・fit残差、重み、失敗コード、solver区間ID、trackの接戦、断片／選択境界 |
| 候補選択 | 元の仮説と採用候補、候補ごとの観測コスト・時間コスト・有効性と棄却理由、候補間margin、入力／出力maskと参照未来量。曖昧区間と判定不能を保存 |

結合キーは `clip_id / raw_player_id / original_clip_frame` とraw・配置・観測のハッシュ。調査用traceは必須の本番入力にせず、B1の評価用にあれば明示して読む。両issueで共通化するのは保存形式と固定採点点、正面軸、円周誤差、SO(3)距離、候補前後の支持・coverage集計。生のkptやmaskが同一なら同じキーで集計し、上流が変わる対照では点を固定してmask差を保存する。

draft #2823 HEAD `3f81fda3a8c7055cfe440226a5e155e47cf00cda` の `evaluation/body_placement/stages.py::StageRecorder.finish()` は `source_root_body_to_court`、`yaw_correction_rad`、`final_root_body_to_court` と物理角速度・角加速度を出す。v5保存値との照合用には、同PRのREADMEが示す追加列 `saved_*_valid` と `exported_root_body_to_court` を使う。CPU solver比較はfitとfinalの固有maskで採点する。次に足したい結合情報はv5のglobal ID／frame対応、カメラ別収録元frame、GVHMRの左右sample index、複数仮説の選択根拠。 [#2742 draft PR](https://github.com/Motoki0705/tennis-lab/pull/2823)

両issueで使う幾何参照と採点の基準maskは、固定した実測COCO17と関節有効maskに #2823 同HEADの `face_signed_heading(xyz, measured, torso_direction(xyz, measured))` を適用して得る。参照が有効なplayer-frameキーを先に固定し、方式間の誤差差分は、比較するすべての正面方位が有効な共通点で求める。参照が有効な全点を分母に、各方式の出力有効率も併記する。D0の両眼や強い支持を含む条件は診断と支持率の感度分析に使う。 [参照の実装](https://github.com/Motoki0705/tennis-lab/blob/3f81fda3a8c7055cfe440226a5e155e47cf00cda/src/tennis_scene/evaluation/body_placement/stages.py)

D0表の `observed_xyz_court_m` と `observed_joint_mask` を使うと、36,380行のうち #2823 の参照は33,376行、D0の参照は31,995行、共通は31,742行。共通点の参照角差はP95で約0.000001°。採点規則の差は主にmaskに現れた。 [D0表のハッシュ](metrics.json)

## 並行変更の境界

- #2742は `motion_alignment/temporal.py`、`mesh_placement.py`、`pipeline.yaml` の配置設定と内部solver、replay、stage trace、向き候補選択を所有。#2743の責務はscene公開後のmotion。E0はv5の固定基準を保存し、#2742採用版で後段の上積みを別に照合する。上流効果を先に照合し、残る用例でB1を独立比較する。 [#2742](https://github.com/Motoki0705/tennis-lab/issues/2742)
- #2803は `PlayerSkeleton`、`PlayerTriangulationInput` と人物三角測量を `pipeline/components/people/triangulation.py` に集約する。`multiview_scene/inputs.py`、`recipe.py`、`pipeline/components/player_reconstruction.py`、`visualization/blender/export/placement.py` の型・importを同時に変える。採用後のadapterで新しい定義元を使い、保存済みD0の入力はdescriptorのschemaと依存refで照合する。 [#2756 / #2803](https://github.com/Motoki0705/tennis-lab/pull/2803)
- #2798は設定定義を `configuration/{pipeline,visualization,blender}.py` と `motion_alignment/configuration.py` に分割し、`temporal.py` の参照も変える。後段と表示の設定はそれぞれの定義元に置く。 [#2756 / #2798](https://github.com/Motoki0705/tennis-lab/pull/2798)
