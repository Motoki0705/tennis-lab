# tennis_scene

同期済みの固定カメラ動画から、camera-local CourtV2観測、人物・球の2D観測、三角測量、
GVHMRの身体復元を組み合わせてSceneResultを作ります。根拠不足は欠測または理由付き失敗として保存します。

## 標準経路

1. 各cameraのframe 0だけをKP＋LINE共同推定し、固定コートの初期校正を作る。
2. 全画面の人物検出にpose・外観特徴を付けて追跡し、コート座標で選手を選別する。各camera/frameの検出点と観測maskを保存する。
3. court side（`court_side`）を多視点の幾何で決め、そのsideで人物trackをcamera間で対応付ける（`player_association`）。証拠はballが既定で、`court_side.evidence=player` で選手の足元観測を使える。
4. 決まったsideを人物・ballで幾何検証し、近似カメラ校正をreference座標へ変換。
5. ボールの動きの外れ値を除去し、頑健な2次LOESSで平滑化。人物の同一ID観測と、各カメラの採用した実ボール観測を三角測量。
6. GVHMRの関節姿勢を保ち、三角測量COCO17へ位置・yawを時系列で配置。
7. 元動画の時間軸でSceneResult、品質mask、診断を保存。

既定の通常モデル経路はCourt・人物・球の手動入力を要求しません。
`ball_detection.method=gpt_annotation`では白紙注釈・自動継続・保存済みv3の再読込・固定幾何の
三角測量・任意dataset公開を一連で実行できます。[利用と復旧](pipeline/direct_annotation/README.ja.md)を参照してください。

対応範囲は同期・同FPS・同解像度の3〜5 view、各camera選別後`person_observations.max_tracks_per_camera` group、
シングルスまたはダブルス（`player_association.players_per_side`）、球は各camera/frame高々1検出です。
camera alignmentと身体viewの選択は、clip全体を約30fpsの格子で1回処理し、格子が
`frame_sampling.max_frames`を超えるclipは切り詰めずに拒否します。
reference未指定時は校正可能camera IDの辞書順先頭を選びます。IDはclip内でのみ有効です。

設定の正本は[configs/pipeline.yaml](configs/pipeline.yaml)、人物経路の既定と契約は[pipeline README](pipeline/README.md)を参照してください。
既定の配布名は配置規約であり、重みを自動取得・自動選定する処理はありません。
有効な機能が参照するcheckpointが欠けていれば、実行前のdefinition構築時に停止します。

DINO binaryの選択は[導入案内](../../docs/installation/README.ja.md#dino-cuda-extension)に従います。

```bash
# GPU実行は、このコマンドを共有training queueへ登録する。
.venv/bin/python -m src.tennis_scene.scripts.run_pipeline \
  'video_paths=[match/cam0.mp4,match/cam1.mp4,match/cam2.mp4]' \
  event_detection.method=rule \
  'camera_ids=[cam0,cam1,cam2]'
```

動画はDATA、checkpointはCHECKPOINT、外部モデルはEXTERNAL_ASSET、sceneはOUTPUT、
component storeはARTIFACTのrootから解決します。[タスク出力パス](../tasks/OUTPUTS.md)を参照。
dataset生成は実clipから入力を束縛し、設定中のサンプル動画名には依存しません。

## モジュールと成果物

| 場所 | 責務 |
|---|---|
| [scripts/](scripts/) | 単一clip・video batch・dataset生成、モデル資産の [preflight](scripts/preflight.py)、アプリ操作のCLI |
| [configuration/](configuration/) | 用途別の設定検証と実行設定。再構成とvideo batchは [`pipeline`](configuration/pipeline.py)、dataset生成は [`dataset`](configuration/dataset.py)、Clip Studioは [`clip_studio`](configuration/clip_studio.py)、可視化とBlenderは [`visualization`](configuration/visualization.py)・[`blender`](configuration/blender.py) を直接importする。共通の解析関数は [`common`](configuration/common.py) にある |
| [pipeline/](pipeline/README.md) | `standard`、`fasthmr`、`ecpose` のrecipe、componentのIO宣言と入力組立、runner、clip store、execute/load |
| [schema.py](schema.py)・[archive.py](archive.py) | `SceneResult` の定義と保存・読み込み。`load_scene_result` は archive、`scene.json`、clip storeを受け付ける |
| [player_identity/](player_identity/)・[player_identity_schema.py](player_identity_schema.py) | v5の選手同一性サイドカー、明治4カメラ派生版の生成・検証、SceneResultの同一性フィールドの検証 |

保存済み観測から出発する多視点経路は [候補生成](multiview_pose/README.md) →
[時間追跡・選手選別](multiview_tracking/README.md) → [身体とSceneResultの生成](multiview_scene/README.md) の順に実行します。
候補生成と追跡はCPUで動き、最終段は検証済みのカメラとボールを固定して身体を再構成します。

storeの採用済みartifactは読み取り専用のHTML galleryで確認できます。

```bash
.venv/bin/python -m src.tennis_scene.scripts.visualize_component_store --store <clip>/annotations/tennis_scene --output <dir> [--videos]
```

source・採用artifactの依存・欠損区間・同frameのRGB/2D/3Dを確認する画面と、
`--serve --port 8903`での起動方法は[visualization/review/README.md](visualization/review/README.md)を参照してください。

## 登録済みvideoの一括再構成

`run_video_batch`は`dataset.json`に登録された同じ`video_id`の全clipを1つの
`ExecutionPlan`へまとめます。モデルを段階ごとに共有し、各推論はclip・cameraごとの
既存windowとbatch設定を使うのが既定です。`batching.enabled=true`で互換なframe・検出crop・
時間窓を複数clip/cameraから集めます。各上限と比較条件は
[横断バッチの設定](pipeline/README.md#横断バッチの設定)を参照してください。
既定のpipelineは`pipeline`です。
構成は単一入口と同じ[設定](../tasks/court_side/README.md#プレーヤーから判定する)を
`pipeline_overrides`で明示します。

| 用途 | `court_side.evidence` | `ball_detection.enabled` | `ball_reconstruction.enabled` |
|---|---|---|---|
| プレーヤーのみの本番 | `player` | `false` | `false` |
| ボール推論・再構成も含むbenchmark | `player` | `true` | `true` |

ボールありでX3D/CSN＋DPT T32を使う場合は`pipeline_config=pipeline_x3d_dpt`も指定します。
プレーヤーのみではball検出・2D点・三角測量のnodeとモデル読込を省き、sceneのballは無効maskになります。
省いた段への個別`execution.<段>=load`は共通設定検証で拒否します。
人物対応での保存CLIP再利用は共通の`player_association.reuse_clip_embeddings`を
同じoverridesで指定できます。既定は`false`で、benchmarkの比較時に明示して切り替えます。

meiji_4camの例です。
この動画はダブルスなので、`player_association.players_per_side=2`も明示します。
人物数の既定値は各side 1人です。
`court_kp.mode=clip`を選ぶ例です。

```bash
# GPU実行はこのコマンドを共有training queueへ登録する。
.venv/bin/python -m src.tennis_scene.scripts.run_video_batch \
  dataset_directory=tennis_multiview/processed/meiji_4cam/dataset \
  video_id=video_000 \
  batching.enabled=true \
  pipeline_config=pipeline \
  'pipeline_overrides=["event_detection.method=rule","court_kp.mode=clip","court_side.mode=clip","court_side.evidence=player","ball_detection.enabled=false","ball_reconstruction.enabled=false","player_association.players_per_side=2"]'
```

`court_kp.mode=video_shared`では、計画を組む前に`prepare_video_court`でvideo全体の
共有コートをbuildまたはloadし、同じ成果物を全clipへ束縛します。次は準備済みbundleを
ARTIFACT rootの`tennis_scene/court_shared/meiji_4cam`からloadする例です。
`VIDEO_COURT_ARTIFACT_DIGEST`へ準備APIが返したdigestを設定して実行します。

```bash
.venv/bin/python -m src.tennis_scene.scripts.run_video_batch \
  dataset_directory=tennis_multiview/processed/meiji_4cam/dataset \
  video_id=video_000 batching.enabled=true pipeline_config=pipeline \
  "pipeline_overrides=[\"event_detection.method=rule\",\"court_kp.mode=video_shared\",\"court_kp.video_shared.action=load\",\"court_kp.video_shared.directory=tennis_scene/court_shared/meiji_4cam\",\"court_kp.video_shared.dataset_id=meiji_4cam\",\"court_kp.video_shared.video_id=video_000\",\"court_kp.video_shared.artifact_digest=$VIDEO_COURT_ARTIFACT_DIGEST\",\"court_side.mode=clip\",\"court_side.evidence=player\",\"ball_detection.enabled=false\",\"ball_reconstruction.enabled=false\",\"player_association.players_per_side=2\"]"
```

dataset/videoのscopeと各clipのmediaを共有成果物へ照合します。build用request、診断成果物の
選択と検査不能時の方針は、共有コートの設定を使います。取得の規則は
[共有コートのREADME](pipeline/video_court/README.ja.md)を参照してください。

`court_side.mode=video_shared`では、その後に`prepare_video_court_side`で共有の
コート向きを1回buildまたはloadしてから、全clipの計画を作ります。
`court_side.video_shared.action`と`directory`、load時の`artifact_digest`を同じ
`pipeline_overrides`へ追加します。個別clipのmargin不足などは進捗の
`video_court_side.clips`へ残し、共有判定との矛盾はclip固有の失敗になります。
進捗には共有判定の証拠種別も記録します。player証拠のbuild/loadにはplayerの成果物を指定し、
ball証拠の成果物は流用しません。全clipのplayer観測が未準備の場合は`court_side.mode=clip`で
各clipの選別後に判定します。
設定とpinの契約は[共有court_sideのREADME](pipeline/video_court_side/README.ja.md)を参照してください。

meiji_4camでは、同じoverridesへ`people_models.runtime.dino_detector.precision=fp16`と
`people_models.runtime.vitpose.precision=fp16`も明示します。両方の既定値は`fp32`です。
精度を変更すると対応するcomponentと下流のcacheが更新されます。

`clip_ids=[video_000/clip_000,video_000/clip_001]`で明示subsetを指定できます。
別video・未知・重複・空の指定、manifestと実mediaのcamera対応・FPS・解像度・frame数の
不一致は、推論の開始前に拒否します。対象と展開済み設定は開始時に固定します。
実行中に登録されたclipは次回の対象になります。

clipの全nodeが完成すると、共通のexportとdataset publisherがそのclipの
`annotation.json`を[人物モデルの組合せに対応するstore](pipeline/README.md#成果物)に公開します。`continue_on_error=true`では、
`clip_too_long`などの入力・再構成失敗を記録し、そのclipの未完了nodeをblockedにして
他のclipを続けます。共有モデルの読込・解放失敗、CUDA/deviceエラー、中断は実行を停止します。
失敗が残ると終了コードは非0です。`continue_on_error=false`で最初の失敗時に停止できます。

同じコマンドの再実行では、同じ設定・入力の完成markerをskipし、markerがないclipでも
完成済みのcomponentをcacheから再利用します。古い設定のmarkerは`overwrite=true`を要求します。
componentの強制再計算には`pipeline_overrides=["cache.overwrite=true"]`を指定します。
壊れたartifactとexportは理由付きで拒否します。復旧時は破損箇所を確認し、対応する
再生成・新しいstoreを明示してください。

OUTPUT配下の`progress_directory/<実行ID>/progress.json`へ対象・設定・node状態・clipの
成功／skip／失敗／blocked、モデルload/unload、実batch shapeごとの件数を保存します。
隣の`recording.json`には[推論計測](../utils/inference_recording.md)がCPU時間、資源サンプル、
stage・node・モデル別の集計、横断バッチの充填率、モデルload・動画open回数を記録します。
`record_cuda=true`で同期付きCUDA計時、NVMLのGPU使用率、VRAMピークを取得します。
`record_cuda_synchronize=false`でCUDA計時用の同期を省き、同じ資源サンプルを取得できます。
`record_sample_interval`はサンプル間隔の秒数で、既定は0.5秒です。
間隔を短くするとCPU・NVML照会の負荷が増えます。サンプルごとの取得時間も記録します。
再開時は新しい進捗記録を作り、component storeから状態を照合します。
datasetの完成判定にはclipごとの`annotation.json`と採用中scene exportを使います。

### 動画内の匿名選手ID連結

`run_video_batch` の `pipeline_overrides` に `player_identity_linking.enabled=true` を足すと、
全クリップの再構成と特徴が揃った後に、動画内で一貫した匿名 ID を CPU で割り当てます。
連結の既定は無効です。v3 の `rule`・`refiner` 予測イベントと v4 の詳細注釈イベントを
それぞれ元の形式のまま SceneResult v5 に引き継ぎます。meiji_4cam では、
`event_detection.method=rule` と `player_association.players_per_side=2` を指定する上の例の
`pipeline_overrides` に以下の設定を追加します。

```text
player_identity_linking.enabled=true
player_identity_linking.preset=match_default
```

| プリセット | 特徴と照合 | ギャラリー | 最小スコア / 最小マージン |
| --- | --- | --- | --- |
| `match_default` | `clip_reid_cached`、閉集合 | 高確信の照合で因果更新 | 0.70 / 0.00 |
| `match_high_occlusion` | `kpr_2d_prompted`、閉集合 | 固定 | −0.20 / 0.02 |
| `open_set_safe` | `clip_reid_cached`、厳格開集合 | 固定 | 0.84 / 0.02 |

各プリセットは `swap_margin`、`auto_warmup_quality`、`clip_hungarian` から始まります。
以下の各キーに値を指定すると、その軸のプリセット選択を上書きします。

| `player_identity_linking` 配下のキー | 選択肢 |
| --- | --- |
| `appearance.encoder` | `clip_reid_cached`、`kpr_2d_prompted` |
| `matching.regime` | `closed_set`、`open_set_strict`。厳格ゲートは CLIP コサインスコア専用 |
| `matching.margin_mode` | `swap_margin` は選んだ辺を禁じたときの割当全体の得点差。`row_margin` は同じ選手の候補間の得点差 |
| `gallery.update_mode` | `causal_high_confidence` は照合後にギャラリーへ追加し、登録時のサンプルを含めて ID・カメラごとに最大8件。`fixed_anchor` は登録時の特徴を使い続ける |
| `gallery.init_mode` | `auto_warmup_quality` は時系列先頭5本から、選手・カメラの観測と品質でアンカーを選ぶ。`explicit_clip` は `gallery.clip_id=<video_id>/<clip_name>` を指定する。`external_registry` は保存済みギャラリーを読み込む |
| `solver.scope_mode` | `clip_hungarian` は未割当枠を持つクリップ内1対1照合。`window_clustering_greedy` は6クリップ、重複1クリップの窓で同時出現を排除し、アンカーを含むクラスタで ID を決める。固定 CLIP 閉集合専用。窓は登録選手を含めて最大32ノード。重複では確定済みの ID を保持し、後の窓で未確定行を照合する |

窓の照合スコアは、#2746 の dev で採用した中心値 0.8166 の対数尤度比に基づきます。
`matching.margin_mode` と最小スコア・マージンはクリップ内の Hungarian 照合に適用し、
窓では `margin_kind=none` を記録します。

CLIP は `person_appearance_features` の1280次元特徴を使います。上流の選手対応・選手選別を通じて
シーンの各 P 行を検出行に照合し、各カメラの実観測から最大4フレームを等間隔で抽出します。
検出箱の高さ、画面端、他の検出との IoU、COCO17 の可視関節数の割合で重み付けします。
保存済み特徴は検出箱から生成されるため、キーポイント由来の枠とぼけ量を使った
[#2746 の実験用 CLIP キャッシュ](../../knowledge/runs/run-i2746-cross-clip-player-id-ablation/README.md)とは抽出条件が異なります。
この連結段は動画のデコードや GPU 推論を追加しません。KPR は専用 component がフレームを読み、
キーポイント由来の crop と対象・他者の COCO17 プロンプトでパート特徴を抽出します。
負プロンプトは同じフレームで実観測された選別済みの他選手から、選手トラック ID 順に最大3人を採ります。
`ckpt/player_association/kpr/kpr_market_SOLIDER_93.25_96.59_41453430.pth.tar` を使用します。

連結や、公開済みの連結を無効に戻すときは対象動画の全登録クリップを要求します。
連結は `clip.json` の `global_start_sec` 順に照合します。
入力が欠けた場合は理由を `progress.json` に記録して、動画の連結結果の公開を止めます。
完了時は各クリップで [SceneResult v5](#sceneresult-v5) を採用し、`source=auto_link` を記録します。
動画の `annotations/tennis_scene/player_identity/<links SHA-256>/` に
`player_identity_links.json`、`identity_registry.json`、`identity_gallery.json` を置きます。
recipe や人物モデルを選んだ場合は対応するサブディレクトリ内に保存します。
`progress.json` の `player_identity_linking` には出力パス、ハッシュ、各クリップの結果が入ります。
閾値を通過した行は `accepted`、照合を保留した行は `unresolved` です。
公開の切替が中断された場合は、同じ動画の全クリップを指定して `run_video_batch` を再実行します。
[動画の公開と復旧](pipeline/README.md#動画の選手-id-連結の公開と復旧)を参照してください。

`identity_gallery.json` のスキーマは `tennis_scene.player_identity_gallery.v1` です。
`identity_scope`、`registry_version`、順序付き `registry_ids`、`encoder`、`feature_identity`、
`shape`（part 数、特徴次元）、`samples`（ID 順のカメラ別サンプル列）を持ちます。
各サンプルは単位ベクトルの `values` と `visible` を保存し、不可視パートはゼロです。
`external_registry` では ARTIFACT root からのパスを `gallery.external_registry`、
SHA-256 を `gallery.external_registry_sha256` に指定します。動画スコープと特徴の互換性を検証します。

## 座標・対応

観測の正本はpixel座標、sceneの2D座標はpixel/(width,height)です。
Court・ball検出器のpixel格子正規化（W-1/H-1）は`src.utils.geometry.keypoints`で境界変換します。
CourtKP14のcamera-local順は変えず、半回転は推論後の幾何だけへ適用します。

補間boxは実検出と区別し、observed_maskとjoint confidenceをvisibilityへ反映します。
無観測の人物にIDは割り当てません。通常モデルの球は、検出器の実観測から外れ値を除いたmaskで三角測量します。
診断用の補間点は観測に数えません。GPT方式の観測・推定の利用は[注釈import契約](pipeline/imports/README.ja.md)に従います。
両方式とも2view未満の時刻は3Dでも欠損です。

sideはball観測だけで決め、最低evidence、referenceとの接続性、絶対的な幾何品質、次点とのmarginを要求します。
決まらないclipは理由付きで停止します。`camera_alignment`は人物観測も加えて絶対的な幾何品質を再検証します。校正はframe 0で採用されたHomographyの投影点に対する
単一平面pinhole・無歪みの近似です。

## SceneResult v2

[schema.py](schema.py)と[archive.py](archive.py)がスキーマ・I/Oを所有します。

`metadata.scene_schema_version` が2以上のsceneは、再構成の有効性を次のmaskで明示します。
versionのない旧archiveはv1で、maskを持ちません（v1にmaskがあれば拒否します）。
maskや理由コードが欠けた・矛盾したarchiveは保存・読込とも拒否します。

| mask | shape | 意味 | 理由コード |
|---|---|---|---|
| player_observed | P,T | 確定IDの実2D観測 | — |
| player_valid | P,T | SMPL joint0のcourt配置 | player_rejection_code |
| player_heading_valid | P,T | yaw | — |
| player_kp_3d_vis | P,T,17 | 三角測量したCOCO17 | player_kp_3d_rejection_code |
| player_smpl_valid | P,T | 配置した身体mesh | — |
| ball_3d_valid | T | 球の三角測量 | ball_rejection_code |

無効な座標は0で保存し、座標値0から有効性を推定しません。理由コード0は有効を意味します。
heading・meshは有効なrootを、3Dの人物は実2D観測を、球の3Dは方式の方針で利用可能な2 view以上の2D位置を必要とします。
有効な3Dを持つsceneは `metadata.court_reference` を必須とします。検証の正本は
`schema.validate_scene_result_arrays` です。v2では `gvhmr_aligned_*` を使いません。
rendererはmaskに従い、mesh不足frameでは有効COCO17を描画し、軌跡・速度・bounceは欠測を跨ぎません。
SLCSの教師maskは `player_valid AND player_heading_valid` と `ball_3d_valid` を必ずANDし、
2D可視性で無効な3Dのweightを復活させません。

## SceneResult v3

v2の配列に、元フレーム軸の疎なイベント表を加えます。Eはイベント数、Tは元フレーム数です。

| 配列 | shape / dtype | 対象 |
|---|---|---|
| `ball_event_frame` | E / int32 | 全方式。0始まり |
| `ball_event_kind` | E / uint8 | 全方式。0 打球、1 バウンド、2 ネット接触 |
| `ball_event_coverage` | T / bool | 全方式。イベントの有無を判定できたフレーム |
| `ball_event_score` | E / float32 | rule・refiner。0〜1 |
| `ball_event_status` | E / uint8 | annotation。certain、probable、uncertain の順 |
| `ball_event_frame_uncertainty` | E / uint8 | annotation。中心フレームからの±幅 |
| `ball_event_in_point` | E / bool | annotation。ポイント内の接触 |
| `ball_event_subtype` | E / uint8 | annotation。serve、groundstroke、volley、smash、let_cord、net_fault、other、未確定の順 |
| `ball_event_side` | E / int8 | annotation。打者のコート側。−1 は y<0、+1 は y>0、0 は不明または打球以外 |

`metadata.ball_events` にイベント項目の版、`source`、列挙順、出どころ別の来歴と実行commitを保存します。
各方式の配列列は表の対象に従います。行はフレーム順に並べ、同じフレームと種別の重複を拒否します。
判定不能フレームにも既知の注釈イベントがあり得ます。既知イベントとcoverageの両方を保存します。
方式の設定と実行入口は[パイプライン](pipeline/README.md#ボールイベントの設定)を参照してください。

## SceneResult v4

v3の疎なイベント配列を詳細イベント検出向けに拡張し、ポイント中の検出対象イベント（終了原因接触およびサービスレット直後の初回バウンドを含む）のみを保持します。ポイント外の球扱いは配列から除外し、`event_detection` コンポーネントの根拠 (`excluded_events`) へ理由付きで保全します。

| 配列 | shape / dtype | 内容 |
|---|---|---|
| `ball_event_frame` | E / int32 | 0始まりの元フレーム番号 |
| `ball_event_kind` | E / uint8 | 0 `shot`、1 `bounce`、2 `net`、3 `unknown`（大分類自体が判別不能な場合のみ） |
| `ball_event_coverage` | T / bool | イベントの有無を判定できたフレーム |
| `ball_event_status` | E / uint8 | `certain`、`probable`、`uncertain` の順 |
| `ball_event_frame_uncertainty` | E / uint8 | 中心フレームからの±幅 |
| `ball_event_subtype` | E / uint8 | 13クラス（`serve_overhead`, `serve_underhand`, `groundstroke_forehand`, `groundstroke_backhand`, `volley_forehand`, `volley_backhand`, `volley_center`, `smash`, `service_let`, `net_in`, `net_fault`, `bounce`, `unknown`） |
| `ball_event_side` | E / int8 | 打者のコート側（`shot` は -1/+1/0、それ以外は 0） |

v4 では `ball_event_in_point` および `ball_event_score` を持ちません（`source="annotation"`、`metadata.ball_events.version=2`）。`rule`・`refiner` 経路および既存 `multiview-v3` は引き続き SceneResult v3（`metadata.ball_events.version=1`）を使います。利用側は `metadata.ball_events.classes`・`metadata.ball_events.subtypes` に記録された版ごとの列挙順で読み出せます。

### 明治4カメラのイベント注釈版

[注釈版ごとの固定manifest](pipeline/README.md#ボールイベントの設定)と69クリップの注釈からCPUで派生版を作ります。
動画、既存のコンポーネント、既存のexportはhard linkで共有し、クリップごとのscene indexで新しいexportを採用します。

```bash
# multiview-v3（SceneResult v3）の生成・再検証
.venv/bin/python -m src.tennis_scene.scripts.build_meiji_event_benchmark --version v3

# multiview-v4（SceneResult v4・13クラス詳細ラベル）の生成・再検証
.venv/bin/python -m src.tennis_scene.scripts.build_meiji_event_benchmark --version v4
```

`data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v3`（および `multiview-v4`）に、注釈・基準入力・
ハッシュ・集計・train/val/testのclip IDを記したmanifestと `SHA256SUMS` を保存します。
同じcommitと入力で既存の派生版を再検証できます。`--output` で新しい同一ファイルシステム上の出力先を指定できます。

## SceneResult v5

`metadata.scene_schema_version=5` は再構成・有効性 mask・ボールイベントに、動画スコープでの匿名選手 ID を加えます。
P 軸は既存の行順で、`player_track_ids[p]` はその行のクリップ内トラック ID です。
`load_scene_result` は v1〜v5 の全版を扱います。v1〜v4 では同一性の配列と予約キー `metadata.player_identities` を拒否します。

イベントの形式は `metadata.ball_events` の `version` と `source` で決まります。
選手同一性の出所は別の `metadata.player_identities.source` に記録します。

| `ball_events.version` | `ball_events.source` | イベント形式 |
| --- | --- | --- |
| 1 | `rule`、`refiner` | v3 の予測イベント。列挙順は `shot`、`bounce`、`net`。`ball_event_frame`、`ball_event_kind`、`ball_event_coverage`、`ball_event_score` を持つ |
| 2 | `annotation` | v4 の詳細注釈。13 クラスのサブタイプと注釈列を持つ |

各形式の列、dtype、列挙順を検証します。利用側は `ball_events.classes` と `ball_events.subtypes` の順で読み出します。

| 配列 | shape / dtype | 内容 |
|---|---|---|
| `player_global_id_index` | P / int32 | `metadata.player_identities.registry_ids` への0始まりインデックス。確定トラック以外は `-1` |
| `player_identity_status` | P / uint8 | 0 `accepted`、1 `unresolved`、2 `new_identity`、3 `mixed_track` |
| `player_identity_score` | P / float32 | 有限のスコア。未解決の注釈は `0.0` |
| `player_identity_margin` | P / float32 | 有限のマージン。確定トラック以外と `margin_kind="none"` は `0.0` |
| `player_frame_global_id_index` | P,T / int32 | 元フレームごとの同じレジストリへのインデックス。未確定は `-1` |

`metadata.player_identities` には `version=1`、`identity_scope`、`source`（`annotation` または `auto_link`）、
`registry_version`、順序付きの `registry_ids`、`statuses`、`method`、`margin_kind`（`none`、`swap_margin`、`row_margin`）、
`links_manifest_sha256`、P 軸順の `per_player` を保存します。各行には `local_player_index`、`player_track_id`、
`status`、`global_player_id`（確定以外は JSON の `null`）、`purity`、`frame_intervals`、`reason` が入ります。
`purity` は確定トラックが `pure`、混合トラックが `mixed`、その他が `pure` または `unknown` です。

`local_player_index` は 0 始まりの P 軸の行番号です。`player_track_id` は `player_track_ids[local_player_index]` の値で、
クリップ内の全行で一意です。#2748 の `HitterScene` から推定した打者の `local_player_id` は `player_track_id` に対応します。

`accepted` のトラックは全フレームで同じ ID を持ち、同一クリップの `accepted` 行同士で ID は一意です。
`mixed_track` の `frame_intervals` は `start_frame`、`end_frame`、`global_player_id` を持つ
重複しない半開区間で、少なくとも2つの異なる ID を含みます。区間外は `-1` で、
混合行と他のトラックは同一フレームに同じ ID を持てます。その他の行の `frame_intervals` は空です。
打球を選手へ帰属する際は、打者のローカルインデックスと元フレームで `player_frame_global_id_index[p, t]` を引き、
`-1` の場合は集計を保留します。グローバル ID を照合する範囲は `identity_scope` です。

### 明治4カメラの選手同一性注釈版

リポジトリのルートで実行します。凍結した `multiview-v4` と
[独立4視点 GT](../../knowledge/runs/run-i2746-cross-clip-player-id-ablation/gt_cross_clip.json) を
[コードで固定した SHA-256](player_identity/meiji_benchmark.py) に照合してから CPU で生成します。

```bash
.venv/bin/python -m src.tennis_scene.scripts.build_meiji_event_benchmark --version v5
```

既定の出力は `data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v5` です。
既存の動画・コンポーネント・export を v4 とハードリンク共有し、各クリップの `scene/scene.json` で v5 を採用します。
全69クリップで元の NPY メンバーがバイト単位で一致し、v4 の train/val/test 47/11/11 割当を引き継ぎます。
同じコマンドを再実行すると全ファイルのチェックサム・リンク・シーン内容を検証し、`status="verified"` を返します。
`--output` で v4 と同一ファイルシステム上の別ディレクトリにも生成できます。

`manifest.json` の `player_identities` に件数とサイドカーのパス・SHA-256 を記録します。
公開サイドカーは `schema` と `schema_version=1` で識別します。#2746 の実験用
[`contract.py`](../../knowledge/runs/run-i2746-cross-clip-player-id-ablation/contract.py) の版とは独立に管理します。

### 明治4カメラの T2 再構成版

`python -m src.tennis_scene.meiji_v6` は、v5 が固定した映像と観測から T2 追跡を作り、身体経路を再実行します。
保存済み i2363 の dataset の `videos` ディレクトリと `progress.json`、i2444 の候補 store を指定します。
記述子と配列は v5 の参照で照合します。外観特徴の参照は、v5 がハッシュで固定した採用前の i2363 索引から取得します。

```bash
inputs=(
  --dataset "$I2363_DATASET/videos"
  --progress "$I2363_PROGRESS"
  --candidates "$I2444_CANDIDATES"
)
pilot=(
  --work outputs/meiji-v6-pilot --placement-profile s1-b0
  --clip video_000/clip_013 --clip video_000/clip_014 --clip video_000/clip_062
)
.venv/bin/python -m src.tennis_scene.meiji_v6 check-inputs "${inputs[@]}" --work outputs/meiji-v6-input-check
.venv/bin/python -m src.tennis_scene.meiji_v6 prepare "${inputs[@]}" "${pilot[@]}"
```

`check-inputs` は全69クリップを照合します。`prepare` は CPU で T2 と代表視点を作成します。
共有 training queue に同じ引数で `run` を登録すると HMR2、GVHMR、身体配置、SceneResult 組立まで進みます。
GPU 段の先行計算には `precompute` を使います。`place` は `precompute.json` または `run.json` に記録された
GPU 成果物を照合して読み込み、CPU で配置と組立を実行します。
段階ごとの記録に処理時間・メモリと、対象クリップ、設定、成果物の SHA-256 を保存します。
HMR2 は映像を使う直前と処理を終えた直後に固定 SHA-256 を照合します。この二回の照合の間だけ映像が
入れ替わり元に戻った場合は、検出できません。
`release` は現在のコードと固定入力から身体各段の実行キーを検証します。実行キーが変わった段から
再計算してください。manifest は身体成果物の生成時の commit と公開物を組み立てた commit を記録します。

```bash
.venv/bin/python -m src.tennis_scene.meiji_v6 release "${inputs[@]}" "${pilot[@]}"
```

`release` は同じ v4 注釈を新しい SceneResult に適用し、v5 のボール NPY、イベントのラベル・元フレーム・
`source_event_id` と split を照合します。映像と `clip.json` をハードリンクして staging に組み立て、
`manifest.json`、`SHA256SUMS` と凍結 v4/v5 を検証してから原子的に採用します。同じコマンドの再実行で
`status="verified"` を返します。パイロットの採用先は作業 store の `release/` で、manifest に暫定配置と GT 未結合を明記します。

全69クリップを組み立てるときは、確定済みの配置プロファイルと、独立目視判定を取り込んだ GT 文書を指定します。
`GT_SHA` と `VISUAL_REVIEW_SHA` には、それぞれ GT 文書と独立目視判定の確定時に記録した SHA-256 を使います。
確定済みの `s1-b0` は保存済み設定に `max_nfev=800`、`orientation_mode=correction_yaw`、`solver_method=whole` を適用します。 [#2882 の採否記録](https://github.com/Motoki0705/tennis-lab/issues/2882#issuecomment-7316832767)

```bash
.venv/bin/python -m src.tennis_scene.meiji_v6 release "${inputs[@]}" \
  --work "$WORK" --placement-profile s1-b0 \
  --identity-gt "$GT" --identity-gt-sha256 "$GT_SHA" \
  --identity-visual-review-sha256 "$VISUAL_REVIEW_SHA"
```

このコマンドは作業 store の `release/` に組み立てます。`--publish` を追加すると、公開先
`data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6` を使います。
版2の GT 文書の追跡 artifact ID と記述子 SHA-256 を全クリップで照合します。SceneResult v5 は
GT を `source=annotation` として保持し、manifest と各 scene が同じ標準リンク文書の SHA-256 を参照します。
[GT 文書と標準サイドカーの仕様](player_identity/README.md)

各クリップの `scene/components/multiview_tracking/` には T2 の記述子と全トラックの配列を含めます。
manifest の `tracking.path` は公開ルートからの相対パスです。`SHA256SUMS` と標準リンクが参照する
`player_identities.tracking_annotation` の GT 文書から、公開物の追跡と選手 ID の対応を照合できます。
上流の観測、骨格候補、校正・時刻合わせは SHA-256 参照で記録します。

公開物から CPU で place 段を再生するときは、manifest 内の `scene.path` と `scene.sha256` を
[`open_placement_clip`](evaluation/body_placement/README.md) に渡します。保存済みの身体入力・代表視点・GVHMR を読み、
ハッシュが一致する SMPL 幾何資産を `cpu_geometry` に渡すと `replay_placement` で再生できます。

公開 manifest に結び付けた `match_default` には `meiji_v6.identity.publish_auto_sidecars` を使います。
公開版のルート、生成済みの Auto 文書のディレクトリ、公開 manifest の SHA-256 を渡します。リンク文書が固定した
`auto_link_inputs.json` にある追跡参照と GT の SHA-256 を公開 manifest に照合し、
`benchmarks/multiview-v6-identity/<manifest-sha256>/match_default/` に保存します。

| `videos/video_000/` のファイル | `schema` | フィールド |
|---|---|---|
| `identity_registry.json` | `tennis_scene.identity_registry.v1` | `identity_scope`、`registry_version`、番号順の `registry_ids` |
| `player_identity_links.json` | `tennis_scene.player_identity_links.v1` | 同じレジストリの3フィールド、`identity_registry_sha256`、`base_manifest_sha256`、`annotation_sha256`、`source`、`method`、`margin_kind`、`statuses`、`links` |

`links` の各行は `clip_id` と、上記 `per_player` と同じフィールドを持ちます。
クリップごとに `local_player_index` の順に並び、打者推定の `local_player_id` は `player_track_id` で照合します。
[`load_player_identity_sidecars`](player_identity/sidecars.py) に manifest の2つの SHA-256 を渡すと、
ファイルとレジストリ参照、各クリップのリンク行を検証できます。`validate_scene(clip_id, scene)` はシーンの
レジストリ、リンクファイルのハッシュ、P 軸順の行を照合します。

275 件が `accepted` で、`clip_062` の P=0 が `mixed_track`（`[0,271)` は `player_04`、
`[271,430)` は `player_02`）です。各シーンの `links_manifest_sha256` はこのリンクファイルを指します。

## 未分割の同期映像から Auto 統計を作る

[未分割映像の再構成](unsegmented/README.md) は、同じ試合の同期済みカメラ映像から
検出器のボールで窓を切り、窓内のボール・選手の3Dと匿名選手IDを作ります。
出力は [Auto ingest](analytics/README.md#build-the-auto-graph) に渡して観測から
ポイント境界を推定します。

## 同期入力と3Dの並列表示

[`MultiviewSceneRenderer`](visualization/rendering/multiview.py)は、3〜5台の同期済み入力を左、
既存rendererの3D表示を右に並べ、全パネルを同じ元frame番号で描画します。
camera IDと動画を明示的に対応付け、sceneと動画の解像度・FPS・frame数が異なる場合は拒否します。
保存済みSceneResultの有効性maskを既存rendererへそのまま渡します。
README用GIFのCPU生成コマンド・入力hash・目視確認結果は
[LOESS導入後の再生成・比較記録](../../knowledge/nodes/tennis_scene/000031-run-scene-ball-loess-20261026.md)を参照してください。

## 3D人物比較ページ

`pose_comparison` は、meiji_4cam の採用中の `SceneResult` を左に、対応する新経路を右に表示します。
どちらも同じ元フレームの4視点への投影とコート上面図です。段階1は
[`frame_pose_candidates` v1](multiview_pose/README.md) の骨格と観測割当、段階2は
[`multiview_pose_tracks` v1](multiview_tracking/README.md) の時間IDと選手選別を表示します。
選定は i2363 の初回 `progress.json` を使います。停止14本と、成功55本をID順に並べて seed 42 で抽出した
`clip_009`・`clip_052` が対象です。候補は割当改善後に再計測した `refine/timing/meiji4` を使います。
[再計測と成果物の版](../../knowledge/runs/run-multiview-pose-link-recall-20261124/README.md#meiji_4cam全69-clip)

リポジトリのrootで、保存済みの入力を指定して実行します。CPUで描画・圧縮します。

```bash
.venv/bin/python -m src.tennis_scene.visualization.pose_comparison \
  --dataset "$I2363_RUN/inputs/dataset" \
  --progress "$I2363_RUN/all/progress/d1df39596d4f47f1896cb535191e7040/progress.json" \
  --candidates "$POSE_OUTPUT/refine/timing/meiji4" \
  --pose-record knowledge/runs/run-multiview-pose-link-recall-20261124/meiji4.json \
  --tracks "$TRACK_OUTPUT/meiji4" \
  --tracking-record knowledge/runs/run-i2445-multiview-tracking/meiji4.json \
  --output outputs/pose-comparison
```

`I2363_RUN` は保存済みの `i2363-all-v1`、`POSE_OUTPUT` は #2444 の `outputs/i2444`、`TRACK_OUTPUT` は #2445 の `outputs/i2445` です。
`--tracks` と `--tracking-record` を指定すると両段階を描画します。両方を省略すると段階1だけを描画します。
`index.html` を開くと、同じディレクトリ内のMP4とポスターを閲覧できます。段階の切替時はclipと再生位置を引き継ぎます。
`manifest.json` にclipの選定、表示した `scene_assembly`、候補と追跡のartifact IDと版、動画SHA-256、元フレームでの指標を保存します。
`--clip clip_012` などを指定すると、選定済みのclipだけを描画できます。複数指定も可能です。

旧経路は各clipの `annotations/tennis_scene/scene.json` で採用したSceneResult v2〜v4の系譜をたどり、
exportと描画に使う `scene_assembly`・カメラの版を照合します。
3D関節がなければ残存する2Dトラックと初回の停止理由を表示します。
採用中のシーンに有効なボール3Dがある場合は、カメラ行列を照合して同じ球を両側に表示します。
固定3D IDの経路を採用したデータセットでは、`--legacy-generation before-multiview` で採用直前の旧世代を指定します。
採用時の記録、旧index、exportの一致を確認して読みます。既定の `active` は現在の旧世代を読みます。
`--output` に新しいディレクトリを指定するとページを作り直せます。

動画は1888×488のH.264、CRF 21、元の3フレームごと（約19.98 fps）で、clipの時間軸全体を表示します。
容量は1動画15 MB、ページ全体200 MBが上限です。上限を超える入力では `--crf` と `--frame-step` で調整できます。
段階2ではclip内でIDの色を固定し、選手を `P`、選外の人物を `T` で表示します。
観測による3Dを実線、補間を破線と上面図の中空の点で示します。生成 `+`、再出現 `R`、消失 `X` と、
観測割当 `A?`・時間ID `ID?` の接戦は0.4秒間表示します。消失は上面図内の最後の位置に記します。
段階2の新経路の3D被覆と人数分布は、観測による有効な3D関節を持つ選手を元フレームごとに数えます。
コート上面の点は追跡が保存した胴体中心を使います。旧経路と段階1では腰、肩、残存関節の順に中心を求めます。
未使用視点への再投影は、採用した人物IDに対応する実2D関節があり、正深度に投影できる有効3D関節のうち、
その視点が復元のinlierに含まれなかった組を集計します。#2470 の `multiview_scene report` と同じ定義です。
旧経路は採用シーンの2D観測と骨格のinlier mask、新経路は候補の `reprojection_valid` と `inlier_mask` を使います。
元解像度での残差の中央値・P95と、分母になる関節・視点の組数を表示します。採点対象が0件の場合は理由を表示します。段階2の追跡側では残差の保存値がある場合に表示します。

## Blenderアニメーション

有効性maskを持つ保存済みSceneResultと元動画から、入力映像がコート・選手・ボールの3Dシーンへ
切り替わるアニメーションを生成できます。書き出し・Blenderでの撮影・動画化は
[visualization/blender/export](visualization/blender/export/README.md)を参照してください。

## 他の入口

- PostgreSQL の分析用スキーマ、指標辞書、照会・エクスポート CLI は [analytics](analytics/README.md) を参照してください。
- [player_view](visualization/player_view/README.ja.md): 保存済みsceneの人物・球・時刻・mask・頭部姿勢用資産を共通bundleへ書き出す。
- [evaluation](evaluation/README.md): 固定入力でのball 3D CPU replay・LOVO採点・比較可視化。
- [ball_events](ball_events/README.md): 保存済みsceneから打球・バウンド・ネット接触を規則で検出。
- [player pose evaluation](evaluation/player_pose/README.md): 固定SMPL再射影データによる人物検出・2D pose採点。
- [ground_truth](ground_truth/README.md): 人間提供の評価用正解の厳格な reader（再構成入力への接続なし）。
- [generate_dataset](generate_dataset/README.md): 構造化clipへの増分疑似アノテーション。
- [clip_studio](clip_studio/README.md): 同期・ラリーclip切り出し。
- [motion_alignment](motion_alignment/README.md): COCO17への身体配置。
- [synthetic_data_generation](../synthetic_data_generation/README.md): 合成データ生成。
