# `src/utils` — shared utilities

`src/utils` は、複数タスクから再利用する実装の置き場です。AI が実装を始めるときは、まずここに既存の共通化先がないかを見ると探索が速くなります。

判断基準は単純で、特定タスクの設定や型に強く依存しない処理はここ、依存する処理は各タスク側です。

## Modules

### Top-level
- **[`inference_benchmark.py`](inference_benchmark.md)**: 固定入力のPT32/PT16/TRT16比較。CUDA eventと同期済みwall time、batch掃引、VRAM、出力parityを条件ごとに記録する。
- **[`inference_recording.py`](inference_recording.md)**: opt-inな推論実行provenance。モデルload/unload、段階別span、実batch、RAM/VRAM・一時diskをJSONへ記録し、成果物とcache identityから分離する。
- **`paths.py`**: `PROJECT_ROOT` と `resolve_project_path()`。repo ルート基準のパス解決が必要なときに見る。
- **`device.py`**: strictな `resolve_device()` と `select_accelerator()`。availabilityに応じた選択は`"auto"`だけが行い、明示CUDA/GPU要求を満たせない場合は`DeviceSelectionError`でmodel/Trainer構築前に失敗する。
- **`seeding.py`**: `seed_everything()` と `make_sample_rng()`。軽量な RNG 初期化や dataloader worker-aware なサンプル単位 RNG を扱う。
- **[`sampling_metrics.py`](sampling_metrics.py)**: 反復生成の pass@k、Cover@τ、回答分布エントロピー、報酬群の分類。
- **`io.py`**: ディレクトリ作成、JSON/JSONL の読み書き、atomic write、相対パス化、UTC timestamp 生成、拡張子フォールバック付きファイル探索 `find_existing_file()`。スクリプトやメタデータ保存まわりで最初に見る。
- **`checksum.py`**: 独立した2実装とfileのstat・読取長を照合する `dual_sha256()`。不一致は `FileIntegrityError` で停止し、単独実装への切替や自動再試行を行わない。契約と限界は同関数のdocstringを参照。
- **`data/verification.py`**: 固定ファイル集合の検証成功をfork/spawn worker間で共有する。hashはfileごとに一度、以後はctimeを含むstatを照合し、変更時に停止する。runを跨ぐ永続cacheは作らない。
- **`resource_guard.py`**: sampled MemAvailableの継続低下/緊急停止判定と10秒bucketのRAM記録。起動条件は呼出し側が検査する。
- **`commands.py`**: `subprocess.run(..., check=True)` の薄い共通ラッパー `run_command()`。
- **`training_queue.py`**: queueの新旧IDの登録順・名前と終了記録を読む共有API。保持・移行・状態ファイルの契約は [training-queue skill](../../.agents/skills/training-queue/SKILL.md) を参照する。
- **`hydra.py`**: 型付き `hydra_main()`。CLI エントリポイントで `hydra.main` の型回避を再実装しないための共通化先。
- **`tensor_utils.py`**: `clone_tensor_dict()`、`to_numpy()`、`masked_mean()`、`normalize_padding_mask()`、`flatten_time_to_batch()`/`restore_time_from_batch()`。テンソル辞書の複製、NumPy 変換、mask 付き集約、(B,C,T,H,W)↔(B·T,C,H,W) の変形。
- **[`artifact_store/`](artifact_store/README.md)**: taskやLightningに依存しないlocal artifact treeの永続化契約。`RcloneSnapshotStore`は世代を上書きせずサイズ・hashを照合し、receiptで固定した世代を復元する。credentialは呼び出し側が安全なfileとして渡し、失敗時のbackend fallbackは行わない。

### Tennis match rules

Use `ScoringRules` in [tennis_rules.py](tennis_rules.py) to select a pinned
competition profile and scoring format. Each profile lists the source and
clause for game, match, service, let and change-of-ends rules.

| Profile | Scoring formats |
| --- | --- |
| `jsta-2021.v1` | Three-, five-, seven- or nine-game matches, or best of three or five sets using one of those game counts per set. Games use advantage scoring and a seven-point final game at the last equal game count. [JSTA competition rules](https://saga-sta.com/wp-content/uploads/2022/04/%EF%BD%BF%EF%BE%8C%EF%BE%84%EF%BE%83%EF%BE%86%EF%BD%BD%EF%BE%8A%EF%BE%9D%EF%BE%84%EF%BE%9E%EF%BE%8C%EF%BE%9E%EF%BD%AF%EF%BD%B821%E6%94%B9%E8%A8%8222%E4%BF%AE%E6%AD%A3%E4%BD%90%E8%B3%80%E7%9C%8C%E7%89%88.pdf#page=10) |
| `itf-2026.v1` | Best of three or five six-game sets with advantage or no-ad games. Choose how the final set ends, including a seven- or ten-point tie-break replacing that set. A one-tie-break game match is available for the Appendix VIII format. ITF options include the Appendix VI change of ends and no-let service. [ITF Rules of Tennis, 2026](https://www.itftennis.com/media/7221/2026-rules-of-tennis-english.pdf) |

Human Annotation and analytics accept an optional `version` in stored scoring
rules. An explicit version must be registered for the recorded sport. Records
without a version use the fixed legacy mapping in `standard_rule_profile`
(`soft_tennis` to `jsta-2021.v1`, `tennis` to `itf-2026.v1`). Saving an
existing Human Annotation project preserves whether the version was recorded.
Unknown fields in a rules record are invalid.

[tennis_match.py](tennis_match.py) adds singles or doubles and initial
conditions through `MatchSetup`. For example, Meiji 4cam uses
`ScoringRules.soft_tennis(9)`, doubles, the opening team A, and team A on
the positive court end.

```python
from src.utils.tennis_match import (
    InitialCondition, MatchSetup, PointWon, initial_states, point_context, transition,
)
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import ScoreCount

setup = MatchSetup(
    ScoringRules.soft_tennis(9), "doubles", (InitialCondition(ScoreCount(), "A", 1),)
)
for before in initial_states(setup):
    context = point_context(setup, before)
    result = transition(setup, before, PointWon("A"), observed_end=context.court_end)
```

- `InitialCondition` describes one possible score. Supply several entries when
  the score is uncertain, including any correlated choices for each entry. A
  missing opening team, team A end or applicable player slot expands to the
  available alternatives. The opening team is for the current set or game
  match. The court end is for the first point being reconstructed. Player slots
  0 and 1 identify the two teammates. In a regular JSTA doubles game only the
  serving team's slot applies. Use zero or omit the slot of the receiving team.
  If the opening team is unknown, a known player slot keeps only the service
  orders in which that slot is valid.
- `MatchState` carries the canonical A/B point, game and set counts, opening
  service order, team A's end, and the service attempt and replay index.
  `point_context` derives the individual server, serving end, service court
  and game kind. Its point phase preserves the information removed by deuce
  normalization. A mid-game initial count can admit several phases. Supply
  `point_phase` only when the phase is known.
- `transition` accepts a point winner, an adjudicated service call, or a
  whole-point let. Use `Serve("net_in")` for an otherwise legal serve that
  touched the net. A service let repeats the same attempt. A point let during
  live play starts the point again on first serve. An exhausted service loses
  the point. Observed individual server, end and service court are optional
  constraints and conflicting values raise `ValueError`.
- A transition reports whether the point, game, set or match ended. It returns a
  state for each legal next choice, including a new doubles service order or
  the court selected for a no-ad deciding point. The last score is terminal.
  The contract models scheduled play, so umpire corrections to service order,
  retirement and mixed-doubles receiving eligibility require additional inputs.
- The JSTA clauses establish the score of a long match. The service and end
  assignment across a nonterminal set boundary requires confirmation.
  `advance_point` computes the score there, and the full transition raises
  `UnverifiedRule`. A new set may start from independently supplied hypotheses.

Human Annotation and analytics decode their stored scoring fields to the same pinned
profiles. They use the score, team service and end-change projections in
[tennis_scoring.py](tennis_scoring.py). Use `MatchSetup` for individual service
order, initial-state candidates and the documented competition options.

### `configuration/`
- **`cli.py`**: 明示されたselectorで操作を選ぶ。literalな委譲先mapを`discovery.py`が再帰的に追跡し、全ての終端のschema/path validatorをcatalogと監査へ結び付ける。未知・動的・循環する経路は検証済みとして扱わない。
- **`paths.py` / `schema.py` / `contracts.py`**: `PathRole`・`PathResolver`・`RuntimePathRoots`、strict schema、typed adapter inspection の正本。設定値や path role の暗黙補完は行わない。
- **`local_storage.py`**: E:だけにある入力の取得案内と、明示された未管理DATA参照の検証。[配置・参照・dry-run契約](../../.agents/ops/storage_tier/README.md)の設定を読み、参照名を二重管理しない。
- **`discovery.py`**: runtime boundary を source-only に列挙する下位 discovery の唯一の実装。`catalog.py` と `audit.py` はこの module を一方向に参照する。
- **`catalog.py`**: source declaration と runtime boundary を結び付けた inspectable contract catalog の唯一の import path。
- **`audit.py` / `inventory.py`**: 現在の repository-owned source から configuration/path の禁止パターンを直接検査し、明示的な runtime boundary 契約と照合する library API。行番号依存の migration/exemption snapshot は保持しない。運用 entrypoint は root の `scripts/audit_configuration.py` のみ。

repoをimportできない外部runtime（Blender同梱Pythonのshot、隔離workerのstdlib client）は、
`inventory.EXTERNAL_RUNTIME_MODULES` に完全なmodule名と理由を登録し、repoのruntime boundary列挙
（discovery・catalog）から外します。directory名や`bpy`のimportだけでは除外しません。
未登録の隣接moduleとrepo側exporterは通常どおり
設定境界を検査し、登録済みの外部runtimeにも設定値・パスの禁止パターンのsource監査は適用します。

### `data/`
- **`file_ranges.py`**: 検証済みfileの範囲を`preadv`で1つのbufferへ直接読む。descriptor数を制限し、fork/spawn・短いread・path差替え・読込中の変更を扱う。
- **`image_record_store.py`**: JPEG byte shardとDEFLATE圧縮した疎なJSONレコードindex。offset/length、checksum、worker-local mmap、必要画像だけのdecodeを共有する。dataset schemaと公開トランザクションは呼び出し側が所有する。
- **`float32_store.py`**: 明示されたNPY/byte-plane NPZの読み込みとfloat32の可逆圧縮。header検査と完全復元を分離し、未知codec・破損・shape不一致を拒否する。
- **`heatmaps.py`**: Gaussian heatmap 生成と、argmax / soft-argmax / peaks / pixel coordinates への復号、`resize_heatmap_sequence()` による (B,T,H,W) の bilinear リサイズ。
- **`augmentation.py`**: keypoint 系 augmentation、visibility dropout、false positive 注入、ImageNet 正規化/逆正規化、`tensor_images_to_uint8_rgb()`、設定値レンジの parse を実装。
- **`scene_io.py`**: scene ディレクトリの `*.npy`、`scalars.json`、`meta.json` をまとめて読む `load_scene_payload()`。
- **`camera_sampling.py`**: カメラ候補index集合の共通検証。生成・data loaderで順序、重複、容量を検証する。
- **`splits.py`**: `GroupSplitConfig` と `make_group_split_map()`。group 単位の deterministic な split を作る。

### `geometry/`
- **`affine.py`**: 画像・点の augmentation で共有する source→destination affine 行列生成、OpenCV / PIL 用変換、点座標変換。
- **`angles.py`**: torch ベースの角度差、角度誤差、軸周り signed angle、ベクトル正規化。
- **`skeleton.py`**: COCO-17 に対する joint angle、torsion、torso twist、bone length 計算。
- **`court_pose.py`**: 正規化コート座標と world pose の相互変換、コート上位置からの平行移動生成。
- **`matrices.py`**: NumPy ベースの回転行列と `apply_plcs_transform[_batch]()`。
- **`rotation_conversions.py`**: torch ベースの axis-angle / quaternion / matrix / 6D 相互変換（PyTorch3D 互換 API、pytorch3d 依存の置き換え先）。
- **`keypoints.py`**: pixel 座標と正規化座標の相互変換、画素座標 clamp。
- **`bbox.py`**: bbox の最大辺比率 `bbox_max_side_ratio()`。bbox の縦横スケール比較が必要なときに見る。
- **`image_size.py`**: `resize_short_side_aligned()`。short side 指定 + 8 の倍数 align の画像サイズ計算。
- **`triangulation.py`**: CPUのconfidence重み付きDLTと画素再投影誤差最小化。対応済み2D観測と同じ座標系のカメラ行列から3D点・valid maskを返す。
- **`pair_triangulation.py`**: 校正済み2視点の対応候補を一括でDLTにかけ、視線角や深度の条件を満たす3D仮説を返す。
- **`body_angles.py`**: NumPy の3D点列から、鉛直からの傾き `inclination_from_vertical_deg()` と関節の屈曲角 `joint_flexion_deg()` を返す。区間が指定長未満・非有限なら NaN。
- **`reprojection_support.py`**: `supporting_views()`。3D点を各カメラへ投影し、confidence・画像内・カメラ前方・再投影残差の条件を満たす視点を `(V, ...)` の bool で返す。
- **`temporal_smoothing.py`**: FPSと画像対角長に合わせた局所運動consensus、confidence重み付きの頑健な2次LOESS。実観測・除外・短い内側補間・平滑化のmaskを分離し、長い欠損と両端を埋めない。幾何には`accepted`の実観測だけを使う。
- **[`probabilistic_triangulation/`](geometry/probabilistic_triangulation/README.md)**: source画素のGMMとamodal存在確率から、camera集合の周辺化とLaplace近似で3D混合分布を返すCPU API。空間prior・列挙予算を必須とする。

#### Skeleton geometry contract

`skeleton.py` の `compute_joint_angles` / `compute_torsion_angles` /
`compute_torso_twist` / `compute_bone_lengths` は、COCO17の座標[m]から
`SkeletonValues(values, valid)` を返します。`valid` は値と同shapeのboolです。
joint/torsion/lengthは `(..., feature)`、twistは `(...)` です。
無効値の0は格納用で、有効な角度0や測定された長さ0として使いません。
paddingは呼び出し側で**計算前**に除外し、非有限座標は未使用jointも含めて入口で拒否します。

有効domainのしきい値はこのmoduleの2定数だけで定義します。
`MIN_BONE_LENGTH_M = 1e-6` [m]、`MIN_PLANE_SINE = 1e-6` [無次元] は、
採用値です（#1539でユーザーが決定）。実データの退化頻度にもとづく調整はしていません。
変更するときは、`analyze_skeleton_validity` で教師と学習済み予測の頻度を測ってから決めます。
長さ、または単位ベクトルのcrossの大きさが対応するしきい値以下なら無効です。
jointは両骨、torsionは3骨と2面、twistはhip/shoulder/torsoの3軸と
hip・shoulderそれぞれのtorsoに垂直な投影を定める2面、lengthは当該骨を検査します。
非zero骨の直線内角0/π、面・軸が有効なsigned angleの±π近傍は有効です。
直線内角の端点で一意な微分は保証しません。

無効特徴はnorm・正規化・atan2の前に安全な非退化ベクトルへ置換するため、
その特徴による入力勾配は0です。有効特徴の値・勾配は無効なsampleとの混在で変わりません。
長さによるdomainは物理scaleに依存し、面の判定は正scaleに不変です。
`SkeletonValues.require_valid(context)` は退化した予測を特徴index付き例外として拒否できます。
`skeleton_domain_metrics` は同じ幾何から骨長・面のsine・torso軸の生の診断量を返します。
PLCSでの欠測集約と頻度測定は [PLCS README](../tasks/plcs/README.md#骨格損失と退化頻度)を参照してください。

### `matching/`
- **`multiview_clustering.py`**: `cluster_multiview()`。任意の対称 score 行列から、view 排他（同じ view の item は同一 identity にしない）と推移律を満たす最大 score の分割を MILP で厳密に解く。`with_margins=True` で各 pair の決定を反転したときの目的関数の低下（反転マージン）を返し、`ambiguous_pairs()` で次点と僅差の決定を列挙する。`decision_margins()` は解いた後で、指定した item に触れる pair だけのマージンを計算する（それ以外は `nan` で、`ambiguous_pairs()` は判定を拒む）。最適性が証明できなければ停止する。

### `physics/`
- **`ball/`**: テニスボール物理の唯一の実装。`dynamics.py` の `BallField`（重力・k_drag・k_magnus・風）と、重力＋風相対の二次抵抗＋マグナスの加速度、半陰的Euler step。`bounce.py` はスピンに依存する滑り／グリップの地面バウンド（Cross）で、バウンド後の速度とスピンを返す。`surfaces.py` はボール定数とhard／clay／grassの固定係数の正本で、値の出典もここに書く。`integrate.py` は出力frame単位の自由飛行積分。すべて先頭次元でbatch化され、torchで微分可能。データ生成シミュレータ・軌道モデル・物理評価は同じ関数を使い、記録した状態の積分が記録軌道を再現する。
  `record.py` は1軌道の物理GT（`ball_physics.v1`）。フィールドパラメータ、出力frameごとのsim速度、全イベント（sim step・前後の速度とスピン）だけを保存し、frameごとのスピン・飛行区間・イベントframeは導出する。区間は「イベントのsim step以後で最初の出力frame」から始まり、その状態の積分で区間の全frameが再現される（生成時に検証）。
  物理評価の部品: `kinematics.py` は飛行区間内に閉じた有限差分（衝突を跨ぐstencilは無効）による速度・加速度誤差・jerk比・非物理加速度率、`fitting.py` は重力固定の力モデルをラリー共通の場（k_drag・k_magnus・水平風）と区間ごとの初期状態でLM法により当てはめ、説明できない残差を返す（局所解を避けるため複数の場の初期値から、場を固定した区間のみの反復を経て解き、ラリーごとに最良を採る。GTは数値精度で0。飛行中に同定できるのは `k_magnus·ω` のみ）、`events.py` はイベント確率のピーク抽出と許容frame内の1対1照合、`parameters.py` はモデルが出力する場・区間パラメータの誤差。

### `projection/`
- **`camera_projector.py`**: `Camera`、`CameraConfig`、`CameraView`、`CameraProjector`、`make_look_at_camera()`、`project_points()`。ピンホール投影の共通実装。
- **`differentiable_projection.py`**: `DifferentiablePinholeProjection`。任意のworld point shape `(B,...,3)`を固定camera群へ微分可能に投影し、normalized UVと正depth maskを返す。court座標のdenormalizeやtask固有maskは呼び出し側が担当する。

### `rendering/`

タスクの Scene 型・Hydra 設定・ラベル・モデル出力に依存しない描画プリミティブの置き場。tennis_scene / BLCS / PLCS の 3D 可視化はすべてここを直接 import する（task 固有の変換・イベント解釈・HUD 行の選択は各 task 側に残す）。

- **`court_renderer.py`**: コート線・スタイル定義と `CourtRenderer`。3D はランオフ（apron）二色サーフェス・網目ネット・ポスト・センターストラップ対応。ネットサグは `schema.court.net_height_at_x()` に一本化（`net_top_curve()`）。
- **`skeleton_renderer.py`**: COCO / SMPL 系 skeleton 描画用の `SkeletonRenderer` と関連 enum / style。
- **`ball_renderer.py`**: ボール軌跡・イベント描画用の `BallRenderer`、`BallEvent`、`BallStyle`。
- **`mesh_renderer.py`**: 三角メッシュ（SMPL 等）の `MeshRenderer`。カメラ視点オーバーレイ（cv2 painter's algorithm、K 行列投影）と matplotlib 3D 描画。
- **`effects.py`**: 3D 描画エフェクト。フェード付きポリライン（軌跡）、地面の擬似影、バウンスリング（経年で拡大・フェードする `render_impact_ring()` 含む）。
- **`trajectory_analysis.py`**: 軌道からの物理量抽出（純 NumPy）。`compute_speeds()`（フレーム毎速度）と `detect_bounces()`（接地バウンス検出）。
- **`camera_view.py`**: 3D 視点の単一共有 API。`CameraView3D`・視点プリセット・`CameraController`（static / orbit / keyframes、Hydra mapping からの `from_config()`）と、`ax.clear()` 後に毎フレーム呼ぶ `apply_scene_camera()`（view_init + コート固定 framing + zoom）。#630 の `look_at` / `scene_camera` モードはこのモジュールを拡張して実装する（並行実装を作らない）。
- **`camera_geometry.py`**: PINHOLE OpenCV（`+x` right / `+y` down / `+z` forward）の純 NumPy 幾何。明示された intrinsics・画像サイズ・camera-to-world/scene SE(3) から、順序固定の frustum corner/segment、camera trajectory、view-direction、複数 camera coverage primitive を生成する。座標変換・単位変換・camera の並べ替えは呼び出し側の責務。
- **`theme.py`**: `SceneTheme`（light / dark）。figure / axes 背景、テキスト色、axes chrome 非表示、full-bleed レイアウト、テーマに合わせた `CourtStyle`。`resolve_theme()`、`apply_figure_theme()` / `apply_axes_layout_3d()`（figure レベル、作成時のみ）、`apply_axes_theme_3d()`（`ax.clear()` 後に毎フレーム）。
- **`layers.py`**: 共有 z-order 規約 `SceneLayer`（surface < ground < net < structure < player < ring < trail < marker < ball < overlay）と、mplot3d の深度ソートを無効化する `enable_explicit_layering()`。
- **`hud.py`**: 汎用 HUD。呼び出し側が組んだテキスト行を `text2D` で描く `render_hud_text()` と、`format_frame_clock()` / `format_speed_kmh()`。Scene 型や「球速」「バウンス」の意味は知らない。
- **`minimap.py`**: plain NumPy 配列（現在位置 dots・トレイル・イベント位置）を受け取るトップダウンミニマップ `MinimapRenderer` / `MinimapStyle`。配列の切り出し・色の意味付けは呼び出し側。

### `schema/`
- **`court.py`**: 物理コート寸法、唯一の固定 `COURT_COORD_SCALE_*`、`CourtConfig`、20 点 court keypoints、court skeleton、`net_height_at_x()`。
- **`court_normalization.py`**: 固定scaleを使うshape-safeなposition / velocity変換とcontract identity。
- **`player.py`**: COCO-17 / SMPL / SMPL-H の keypoint 名、index、skeleton、角度計算用 group、SMPLH-to-COCO 対応。

#### Court coordinate normalization contract

`court.py` の `COURT_COORD_SCALE_X/Y/Z/XYZ` が唯一の数値正本です。
`S = HALF_LENGTH = 11.885 m`、`scale_xyz = (S, S, S)` とし、
`court_normalization.py` のhelperがこの値だけを使用します。position は
`position_norm = position_m / scale_xyz`、velocity は
`velocity_norm = velocity_mps / scale_xyz` で表現します。
逆変換は同じ `scale_xyz` を掛けます。物理コート寸法、軸、原点、metre単位の
world座標、およびPLCSのroot-relative `canonical_pose_3d`は変更しません。

normalized BLCS/PLCS sceneとcheckpointは
`court_coordinate_normalization` metadataを必須とします。この変更より前のartifact、
metadata欠落、不明なidentity、scale/単位不一致はload/resume/evaluation/inference前に
明示的なerrorとなります。自動推測・自動変換は行わないため、normalized datasetは
再生成し、checkpointは新契約で再学習してください。

### `video/`
- **`metadata.py`**: コンテナの `creation_time` をUTCへ正規化する `read_creation_time()`。欠落・不正・取得失敗は `CreationTimeError` で明示する。
- **`reader.py`**: OpenCV ベースの `probe_video_info()`、単フレーム読み出し、`OpenCVVideoFrameReader`、一括 RGB 読み出し `read_video_rgb()`、smart-seek 付きランダムアクセス `RandomAccessVideoReader`。
- **`audio.py`**: PyAV ベースの音声トラック読み出し `read_audio_mono()` と RMS `audio_envelope()`。音声ベースのカメラ同期が主な用途。
- **`writer.py`**: PyAV ベースの H.264 `VideoWriter`（fps / CRF 指定）と `save_video_rgb()`。
- **`windows.py` / `batching.py`**: 時系列 window / batch iterator、`build_window_starts()`（末尾 anchor 付き sliding-window 開始位置）、`chunked()`。
- **`prefetch.py`**: イテレータの先読み `PrefetchIterator`。
- **`video/transforms.py`**: `BgrToTensorTransform` と tensor の ImageNet 正規化。
- **`encoding.py`**: JPEG エンコードと、選択フレームの JPEG 列挙。
- **`jpeg_source.py`**: 不変動画から指定PTSの最大32枚を読み、固定codec環境でJPEGへ再生成する。publication時のframe別hashと照合し、画像入力を保持したまま動画を保存元に使う。
- **`sampling.py`**: 秒指定の parse、time range ベース sampling、uniform sampling。
- **`types.py`**: `VideoInfo`、`FramePacket`、`TemporalWindow`、`TemporalBatch`。
- **`youtube.py`**: YouTube ダウンロード済み動画の探索、ダウンロード、H.264 向け encoder args、transcode。

### `models/`
- **`state.py`**: dense CPU state_dictの名前・dtype・shape・tensor値からSHA-256を計算する。pickleやstorage IDに依存せず、全重み初期化の一致を検証する。
- **`__init__.py`**: `__all__`に列挙した高頻度model primitiveのcanonical public API。列挙外の専門APIは責務別sub-packageが公開元となる。
- **`components/`**: Transformer の基本部品。attention、RoPE、FFN、norm、`TransformerBlock`、`CrossAttnBlock` に加え、fixed-query multi-view modelで共有する`FixedQueryTrackStage`がここにある。このstageはobject streamをviewごとに1 tokenへ圧縮し、`Q+V` spatial attention、query-temporal attention、stage末尾の共有FFNを実行してから、mHC updateをlayer末尾で一度だけwritebackする。3つのattention blockはFFNを持たず、spatial後の追加query FFNも持たない。attention forwardはboundaryで検証済みのsame-device `(B,Q,K)` maskと、`RotaryFrequencyComputer`がconstructor時に固定した`(...,T,1,D/2)` complex RoPEだけを受け取り、rank/dtype/device補完や実装選択を行わない。
- **`components/ops/`**: compressed time-local attention の CUDA / reference 実装、autograd bridge、extension loader/build。backendはCSWAの構築時に固定する。
- **`embeddings/`**: court / player / ball の埋め込みとgroup token系の構成要素。`CourtBallGroupEmbedding` / `CourtPlayerGroupEmbedding`はcourtとobject観測を1 element = 1 tokenへ写像し、呼び出し側が与えたleading-axis順を変えずにtoken軸へ保持する。入力はadapterで検証済みの構造化shape（court/playerは末尾`(K,2)`、ballは末尾`2`、visibilityはleading shape）に統一し、flattened旧variantやrank補完は受け付けない。
- **`loading/`**: DINOv3 backbone 読み込み、LoRA 適用、trainability 切り替え。dynamic `forward_features` responseはmodel forward内で検査せず、外部model-I/O boundaryの`require_dinov3_patch_tokens()`が型・key・shapeを検証する。
- **`multiview_padding.py`**: `padding_mask[B,V,T]`（`True=padding`、viewごとに異なる非矩形padding可）からfixed-Q model用のcontext/frame/state validityとdense attention keep-mask（`True=keep`）を一意に構築する。delayed mHC writeback用の`build_compressed_spatial_attention_keep_mask()`も同じpadding-only validityとtoken-0 repairで`Q+V` maskを構築する。
- **`architectures/`**: 現状は `TransformerSequenceDiscriminator` を配置。公開forwardは`sequence[B,T,F]`と`padding_mask[B,T]`（`True=padding`）だけを受け、invalid-token置換、CLS validity、dense attention keep-maskを内部で構築する。
- **`blocks.py`**: `DepthwiseSeparableConv2d` と `Conv2dWiseWiseBlock`。CNN 系の共通ブロック。
- **`heads.py`**: `MLPHead`。
- **`lora.py`**: 汎用 LoRA 実装と trainable parameter 制御。
- **`kimi_delta_attention.py`**: Kimi Linear の中核である Kimi Delta Attention (KDA) の pure PyTorch CPU reference。通常の softmax attention とは別の、stateful な linear attention recurrence。
- **`transformer_utils.py`**: self-attention mask 構築、RoPE base 解決、RoPE 次元検証。
- **`attention_extraction.py`**: attention module 検索と map 抽出の補助。
- **`axial_multiview_mixin.py`**: multi-view 系モデル向けの mixin。

#### Kimi Delta Attention の利用例

公開 API は `from src.utils.models import kimi_delta_attention`。shape は
`query,key,log_decay=[B,T,H,K]`、`value=[B,T,H,V]`、`beta=[B,T,H]`、
state は `[B,H,K,V]`。`valid_mask=[B,T]` は boolean かつ `True=有効` で、
無効 token は state を変更せず zero を出力する。recurrence と返却 state は
float32、sequence output だけが `value.dtype` に戻る。

```python
import torch

from src.utils.models import kimi_delta_attention

B, T, H, K, V = 2, 8, 4, 16, 32
query = torch.randn(B, T, H, K)
key = torch.randn_like(query)
value = torch.randn(B, T, H, V)
log_decay = torch.full_like(query, -0.1)
beta = torch.full((B, T, H), 0.5)
valid_mask = torch.ones(B, T, dtype=torch.bool)

output, final_state = kimi_delta_attention(
    query,
    key,
    value,
    log_decay,
    beta,
    valid_mask=valid_mask,
)

# returned state を次 chunk に渡す呼び出しは、上の full sequence 実行と同値
split = 4
first_output, first_state = kimi_delta_attention(
    query[:, :split],
    key[:, :split],
    value[:, :split],
    log_decay[:, :split],
    beta[:, :split],
    valid_mask=valid_mask[:, :split],
)
second_output, split_final_state = kimi_delta_attention(
    query[:, split:],
    key[:, split:],
    value[:, split:],
    log_decay[:, split:],
    beta[:, split:],
    valid_mask=valid_mask[:, split:],
    initial_state=first_state,
)
torch.testing.assert_close(
    torch.cat((first_output, second_output), dim=1),
    output,
)
torch.testing.assert_close(split_final_state, final_state)
```

current token の state update 後にその token の output を読む inclusive causal
semantics で、future token は参照しない。`log_decay` と `beta` は活性化済みの値を
直接渡し、この関数内で query scaling、sigmoid、softmax、SDPA、別 algorithm への
fallback は行わない。式と dtype/device/state の完全な契約は
`kimi_delta_attention()` の docstring を正本とする。

## Published detector weights

[`model_weights/`](model_weights/)は[Hugging Faceの公開重み](https://huggingface.co/Motoki098/tennis-lab-models)を
checkpoint rootに取得し、公開版のSHA-256を検査します。ファイル名と公開先は
[公開重みの識別情報](../../LICENSES.ja.md#published-artifacts-hosting)を参照してください。
ライセンスは[公開物の条件](../../LICENSES.ja.md#published-artifacts)と
配布先の`LICENSE`を確認してください。第三者のモデル重みは取得しません。

repo rootで実行します。`--checkpoint-root`は絶対パスで明示します。

```bash
# コート・ボールの両方を取得し、SHA-256照合後に所定の相対パスへ配置
.venv/bin/python -m src.utils.model_weights --checkpoint-root "$PWD/ckpt"

# ネットワークを使わずに両ファイルの存在とSHA-256を再検査
.venv/bin/python -m src.utils.model_weights --checkpoint-root "$PWD/ckpt" --verify-only
```

`--model court` / `--model ball`で1つだけ選べます。`--revision <Hub commit>`で配布版を固定できます。
期待SHA-256とパスの正本は`PUBLISHED_WEIGHTS`です。既存ファイルが一致すれば再取得せず、
不一致なら全選択の取得前に停止します。競合ファイルは利用者が明示的に退避してから再実行してください。
欠損ファイルの取得には`force_download=True`を使い、Hubキャッシュがある場合やcommit固定時も
Hubから本体を再取得します。通信失敗はキャッシュで補わずエラーにします。
欠損（`--verify-only`時）、取得物・コピーの不一致もエラーです。検証済みの一時コピーだけを
原子的に配置し、既存ファイルを上書きしません。

公開版は学習状態を除去したLightning checkpointです。推論ローダーと標準pipelineのファイル名は変更していません。
コートはbackboneを同梱しますが、現行ローダーは構築時に別途`third_party/dinov3`のコードと
`ckpt/dinov3/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`を必要とします。
これらの上流資産の取得はこのCLIの対象外です。

公開ファイルの再現は`src`外の[exportスクリプト](../../scripts/export_detector_weights.py)で行います。
元checkpointのSHA-256を検査し、モデル全tensor・metadataを保持して学習状態を除去します。
固定の内部archive名で出力するため、配置先に依存せず同じSHA-256になります。
CPUで元版・推論版をstrict loadし、コート全dense head＋pose、ボールのheatmap・座標・confidenceの
完全一致（`rtol=atol=0`）を検査します。GPU・学習は使用しません。

```bash
# 3つのパスは実際の絶対パスに置き換える。bundle内の既存重みは上書きしない
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/export_detector_weights.py \
  --source-root /absolute/path/to/original/ckpt \
  --output-root /absolute/path/to/new/bundle \
  --external-asset-root /absolute/path/to/third_party

# 既存bundleやHubからの再取得版をCPUで比較するときは同じ引数に--verify-onlyを追加
```

## Published multiview sample

[`sample_dataset/`](sample_dataset/)は[公開サンプルdataset](https://huggingface.co/datasets/Motoki098/tennis-lab-multiview-sample)の
動画3本、公開用`clip.json`、`LICENSE`をDATA rootの`samples/`に取得します。
既定pipelineの`video_paths=[samples/cam0.mp4,samples/cam1.mp4,samples/cam2.mp4]`をそのまま使えます。
利用条件は[LICENSES.ja.md](../../LICENSES.ja.md#sample-dataset-terms)、撮影・同期・letterbox・SHA-256は
配布先のdataset cardを参照してください。raw動画・注釈・推論結果は取得しません。

repo rootで、絶対パスの`--data-root`を明示します。

```bash
.venv/bin/python -m src.utils.sample_dataset --data-root "$PWD/data"
.venv/bin/python -m src.utils.sample_dataset --data-root "$PWD/data" --verify-only
```

`--revision <Hub commit>`で配布版を固定できます。期待するファイル名とSHA-256の正本は
`PUBLISHED_FILES`です。既存ファイルが一致すれば再取得せず、不一致なら全ファイルの取得前に
停止します。競合ファイルは利用者が明示的に退避してください。欠損ファイルはHubから
`force_download=True`で再取得し、通信失敗時にキャッシュへ戻りません。
ダウンロードと一時コピーのSHA-256を検査し、既存ファイルを上書きせず原子的に配置します。
途中で失敗した場合、先に配置した検証済みファイルは残り、再実行時に再検査して使います。
`--verify-only`はネットワークも書き込みも行わず、欠損・不一致をエラーにします。

## Adding a utility

1. まず近い既存モジュールを探す。新規ファイル追加より、既存モジュールへの寄せ先があることが多い。
2. task 非依存の核だけを `src/utils` に置く。task 依存部分は呼び出し側に薄く残す。
3. 公開して再利用させたいものは `__all__` と必要な `__init__.py` に反映する。
4. 共通化したらローカル実装を残して分岐させず、 import に置き換える。
