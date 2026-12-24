# `src/tasks/base`

出力先と実験ごとの設定方針は [タスク出力規約](../OUTPUTS.md) を参照。

各 task パッケージ (`plcs`, `blcs` 等) が再利用する学習・データ入出力・推論・可視化の共通基盤です。抽象クラスは共通のライフサイクル/検証ロジックを持ち、task 固有の部分だけをサブクラスの override ポイントへ委譲する設計です。

## Modules

### annotation/
- [注釈・公開のアーキテクチャ](annotation/README.md): ball/playerの予測、ローカルCodexによる修正、増分snapshot公開と関連する共通契約。責務・状態・保存先・移設範囲とサブIssueの依存関係を示す。実装状況はリンク先の各Issueで管理する。

### Top-level
- **`__init__.py`**: data/training/inferenceの共有APIを再export。

### model_io/
- **`contracts.py`**: task-local adapterが実装するtyped `ModelIOAdapter`、immutableな`ModelCall`、model/adapterをcomposition時に一度だけ検証する`bind_model_io()`/`BoundModelIO`。tensor keyやshapeの意味は各taskが所有する。
- **`tensors.py`**: `TensorSpec`/`require_tensor()`。dtype/rank/fixed dimensionを`forward`前のadapter boundaryで検証する。

### data/
- **`scene_dataset.py`**: `SceneDatasetBase`。シーンディレクトリ読込・window/camera選択・`build_sample()`拡張点を持つDataset基底。`meta.num_frames` は正の整数、`num_cameras` は非負の整数として必須で、欠損・不正値やpayload長との矛盾は `SceneDataContractError` によりindex作成前に失敗する。使うsceneの最短frame数は `SceneDatasetConfig.min_num_frames` だけで決まり、除いたsceneは件数と名前を警告に出して `excluded_scene_headers` に残す。
- **`datamodule.py`**: `SceneDirectoryDataModule`。固定 `scene_dir`+split txt を扱うDataModule基底。trainは端数batchを捨てるので、1 batchに満たないsplitは学習前に拒否する。
- **`loader_state.py`**: `LoaderRNGDataModule`。train/val/testのloader・shuffle乱数をモデル乱数から分離してcheckpointへ保存する。task固有のdataset乱数は各DataModuleで別に保存する。
- **`chunked_datamodule.py`**: `BaseChunkedDataModule`。trainはバックグラウンドで生成したchunkだけを読む。使うchunkはepoch番号だけで決まり（`epoch // epochs_per_chunk`）、checkpointから再開しても中断前と同じsceneを使う。chunkはepochごとのloader作成時に選ぶので、`data.backend=chunked` では `training.trainer.reload_dataloaders_every_n_epochs` を1に限る（他の値では古いデータを読み続けるため、学習前に拒否する）。
- **`chunk_manager.py`**: `ChunkManager`。chunkの先行生成・待機・削除。chunkの番号とsceneの対応は実行によらず一定で、生成をやり直しても他のchunkのsceneは変わらない。生成器を作れないか、1つのchunkの生成が3回失敗すると生成をやめ、そのchunkを使う時点で学習を例外で止める。
- **`rng.py`**: runのseedから用途別の乱数seedを作る。学習中に作るsceneのseed（`derive_training_scene_seed()`）は、保存済みデータセットのsceneと同じ乱数列にならない範囲から取る。
- **`dataset_writer.py`**: `BaseDatasetWriter`。npy+jsonシーン書き出しの共通実装。
- **`augmentation.py`**: `BaseObservationAugmentation`。augmentation config解析・dispatchガードの共通部分。

### training/
- **`lightning_module.py`**: `BaseLightningModule`。optimizer/scheduler構築、明示的なcompile target契約、qualitative/test予測保存の拡張点。
- **`random_state.py`**: Python・NumPy・Torch・初期化済みCUDAのプロセス乱数を保存し、resumeの構築処理後、学習開始直前に戻す。taskがcheckpoint/train-start hookをoverrideするときはsuperを呼ぶ。
- **`compilation.py`**: `compile_modules()`。primary modelやGAN discriminatorなど、名前付きtargetへidentity/state_dictを保つ`nn.Module.compile()`を適用する。重複参照はobject identityで一度だけ処理し、失敗時にeagerへfallbackしない。
- **`runner.py`**: `BaseTrainingRunner`。configをsingle source of truthとする学習実行の共通フロー。`init_weights`読込後・`Trainer`構築前に全compile targetを処理し、local outputへ別責務の`ArtifactStore`をcompositionする。
- **`artifact_store/`**: LightningModuleから保存責務を分離した永続化adapter。checkpoint直後のatomic publish、非checkpoint成果物の周期同期、Trainer plugin/callback組み立てを所有する。Drive配置規約は [Drive管理方針](../../../.agents/skills/tennis-drive/references/storage-policy.md) が正本。
- **`gan_training.py` / `gan_loss.py` / `gan_transition_callback.py`**: 手動最適化ベースのGAN学習共通実装(`LSGANLoss`含む)。
- **`qualitative_callback.py` / `qualitative_saving.py`**: validationサンプルの可視化描画・GIF/画像保存。
- **`losses.py`**: `FocalBCEWithLogitsLoss`。複数taskで重複していた実装を統合。
- **`metric_logging.py`**: train/val/testのheadline allowlist、必須key検証、scalar metricのnumerator/denominatorによるepoch集計を持つstrict contract。

#### Qualitative logging

`training.qualitative_logging.every_n_epochs` は **学習epoch数** を1始まりで数える。
`N, 2N, 3N, ...` epochに到達した後、最初に実行されるvalidationでGIF/画像を保存する。
例えばvalidationが5 epochごと・保存が10 epochごとなら10, 20, 30, ...、
validationが3 epochごと・保存が5 epochごとなら6, 12, 15, 21, ... epochに保存する。
複数の保存期限をまたいだ場合は1回にまとめ、同じ区間での追加validationでは上書きしない。
validationがないepochやsanity checkでは収集・保存せず、最後に描画したepochをcallbackの
checkpoint状態に保持する。resume後も元の周期を維持し、状態を持たない旧checkpointでは
再開後の最初のvalidationで到達済みの期限を1回にまとめて保存する。
成果物ディレクトリの`epoch_XXXX`とrendererに渡すepochはLightningに合わせて0始まりのまま。

有効化にはtaskの`render_qualitative_samples()`実装が必要で、未実装のmoduleは構築時に拒否する。
Ball Refiner 3Dはtask設定の検証時に有効化を拒否する。
Court Detectionはposeの有無にかかわらずdense headだけをPNG保存する。
Player Detectionは選択したvalidation batchの先頭sampleに対応する元動画へbboxを描く。
動画の解決・間引き・保存範囲は[Player Detection](../player_detection/README.md#学習中の定性保存)を参照。

#### Metric visibility and test artifacts

通常logger/progress barにはtaskごとの少数のheadlineと`stage/loss`だけを出し、metric実装が計算するaxis/lifecycle/reference index/loss component等は診断値として分離する。trackingのval/test metricはbatch scalarを平均せず、metricごとの加算可能なnumerator/denominator（frame、segment、有効sequence、reference stratum等）をepoch全体で合算してから比率を求めるため、batch分割とpaddingに依存しない。分母がない診断値は出力せず、必須headlineの分母がないepochは失敗する。test成果物の`metrics.json`はknowledge-control向けheadlineのみ、`diagnostic_metrics.json`はheadlineと重複しない詳細値、`pred_test.npz`は再評価用predictionを保持する。headline欠落や未知stageはfallbackせず失敗する。

| task / model | train headline | val / test headline |
|---|---|---|
| BLCS standard | `loss`と下記の軌道指標（rolloutを除く） | `loss`と下記の軌道指標すべて |
| PLCS standard | `loss`, `position_error_m`, `angular_error_deg`, `position_accuracy_0.5m`, `angle_accuracy_15deg` | trainと同じ |
| BLCS tracking | `loss` | `loss`, `position_error_m`, `presence_f1`, `id_switches` |
| PLCS tracking | `loss` | `loss`, `position_error_m`, `angular_error_deg`, `presence_f1`, `id_switches` |

BLCS standardの軌道指標は `trajectory_rmse_m`, `trajectory_mean_m`, `trajectory_p95_m`, `velocity_head_rmse_mps`, `position_difference_velocity_rmse_mps`, `position_difference_acceleration_rmse_mps2`, `reprojection_rmse_px`, `below_ground_rate`, `reprojection_evaluable_rate`, `clip_trajectory_rmse_mean_m`。val/testには `rollout_position_rmse_m` と `rollout_velocity_rmse_mps` を追加する。trainはrollout指標を計算・ログしない。BLCSのframe母集団指標は上記のtracking契約とは異なり、支持数0を未定義としてloggerではNaN、保存JSONではnullと支持数を記録し、0には置換しない。checkpoint選択の主指標は `val/trajectory_rmse_m`。

PLCS standardの位置・向きの指標は、混合精度の実行中もfloat64で計算する（bfloat16は10 m先の座標を約6 cm刻みに丸める）。testの診断値には、評価したframe数`evaluated_frame_count`と、カメラが選手を観測していないため評価から外したframe数`excluded_unobserved_frame_count`を保存する。外すのは単眼モデルだけで、多視点モデルはpadding以外の全frameを評価する。評価する区間もモデルの入力設定ごとに抽選が違うので、2つのモデルを比べるときは、件数と`pred_test.npz`の`target_position`が一致するかを確認する。単眼モデルの`pred_test.npz`には、同じ母集団で再計算できるように`frame_observed`も保存する。速度・加速度の指標の再計算には`frame_rate_hz`を使う。

PLCS standardでcanonical pose headが有効かつ有効なcanonical pose教師がある場合に限り、全stageの上記headlineへ`canonical_mpjpe_m`（関節距離の平均、低いほど良い）と`canonical_pck_0.1m`（誤差0.1 m以内の関節割合、高いほど良い）を追加する。pose教師がないbatch/epochへ0を補完しない。testの診断値には`canonical_joint_error_median_m`と、17関節それぞれの`canonical_joint_error_<name>_m`を保存する。tracking modelはpose headを持たないため対象外である。PA-MPJPEはProcrustes整列がcanonical poseの回転・scale誤差を消して世界座標再構成の品質を過大評価し得るため、headline/診断値のどちらにも出さない。旧`canonical_mpjpe`はknowledge artifactの読み込み互換だけに使い、新規出力は`canonical_mpjpe_m`へ統一する。

学習後の自動testは、学習を終えた重みをそのまま使う（`test_after_fit`を上書きするBall Refiner 3DとPlayer Detectionを除く）。validationで選んだcheckpointの値と取り違えないように、測った重みを`metrics.json`と同じ場所の`test_weights.json`に残す。

## Training checkpoint state

学習checkpointは`training_random_state`にプロセス乱数、DataModuleのstateにloader/窓抽選の乱数を保存する。
完了epoch境界から再開する場合、optimizer/schedulerの構築後に乱数を復元する。
`training_random_state`のない旧checkpointは推論・`run.init_weights`での初期化用とし、full-state resumeは明示的に拒否する。
手動GANのphase・更新数も保存し、GAN移行済みのresumeでLR scheduleを初期化し直さない。

基底のstep scheduleで`training.steps_per_epoch`を明示した場合、loader setup後の
`on_train_start`で、明示値×設定epoch数とTrainerの総optimizer更新数を照合する。
蓄積・`limit_train_batches`・`max_steps`・端数batchなどによる不一致は、初回更新前に
`ValueError`となる。optimizer構築中にloaderを先読みしない。
module属性`steps_per_epoch`やtaskがoverrideした総step予算はtask側の契約を維持する。

## Training model compilation

全taskのtraining configは次の共有契約を明示し、標準ではcompileを有効にする。

```yaml
compile:
  enabled: true
  backend: inductor
  mode: default
  fullgraph: false
  dynamic: false
```

`BaseLightningModule.compilation_targets()`は`self.model`をprimary targetとして返す。primary model内で呼ばれる子moduleは個別登録しない。GAN有効時は`ManualGANSupportMixin`が独立して呼ばれる`discriminator`を追加する。将来teacher/studentなどを追加するtaskは`additional_compilation_targets()`で名前付き`nn.Module`を明示する。loss/metricを含む全childの自動探索は禁止する。

標準modeはCUDA Graphsを暗黙に有効化しない`default`とする。`reduce-overhead`と`max-autotune`は明示選択でき、共有Lightning lifecycleがouter batch境界をCUDA Graphsへ通知する。ただしmodel forward内部のgraph breakをまたぐtensor lifetimeはmodel依存であるため、CUDA Graphs modeの互換性は選択したtask/modelで検証する。

`run.dry_run=true`はCPUで1 stepだけ学習し、compile・validation・checkpoint保存をしない（player detectionはbatchの読込だけ）。`run.dry_run`と`run.fast_dev_run`の学習率は、本番のwarmupの最初のstepと同じ値になる。`run.fast_dev_run=true`は通常どおりcompileする。`run.resume`はin-place compile後も元のstate-dict keyで復元し、`run.init_weights`はweight読込後にcompileする。staged ball detectionのOOM calibrationも同じ設定でprobe modelをcompileする。設定不正、target契約不正、compile失敗は例外として伝播し、暗黙のeager fallbackは行わない。

### inference/
- **`predictor.py`**: genericな`BasePredictor[PredictionT]`。checkpoint/device解決を共有し、predictのdecoded型は選択済みtask adapterが所有する（decoded result内のtensorはCPU）。明示CUDA指定はfallbackせず、availability選択は`auto`だけが行う。

### generate_dataset/
- **`parallel_runner.py`**: `run_parallel_scene_generation()`。`src/utils/processes.py`のプールによる並列シーン生成fan-out。
- **`dataset_samples.py`**: PLCS/BLCS共通の3×3層化選択、時間間引き、GIF検証、`samples/manifest.json`契約。

### visualization/
- **`preview.py`**: dataset previewスクリプト共通helper(`resolve_sample_indices`等)のcanonical owner。
- **`frames.py`**: 画像ソース読込(`load_rgb_frames`等)。
- **`gif.py`**: `save_gif()`。共通GIF writer。
- **`io.py`**: `BaseSceneBundle`/`resolve_cameras()`。カメラ選択解決の共通ロジック。
- **`layout.py`**: マルチパネル合成ジオメトリ(`compose_row`/`compose_grid`等)。
- **`orchestrator.py`**: `BaseVisualizationRuntimeConfig`/`build_scene_runtime_config()`。可視化オーケストレータ共通スキャフォールド。
- **`style.py`**: `SceneStyleConfig`/`parse_scene_style()`/`parse_view_3d()`。BLCS/PLCS共通の `visualization.style`(theme/影/トレイル/HUD/ミニマップ)と `visualization.view_3d`(共有3D視点)のtyped parse。未知キー・未知テーマはエラー。
