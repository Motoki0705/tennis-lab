# Court Detection

DINOv3 + Transformer + multiscale DPTの単一モデルで、コートの
`kp / seg / line / semantic_line / pose`を推定します。
出力先は[タスク出力規約](../OUTPUTS.md)、UIの起動方法は
[Web UI利用ガイド](visualization/README.md)を参照してください。

## 学習データ

学習入力は次の2種類です。画像と疎なラベルを読み、dense教師は学習解像度で
オンザフライ生成します。保存済みのdenseマスクへのfallbackはありません。

| 入力 | 保存先（data rootからの相対パス） | 教師 |
|---|---|---|
| TennisCourtDetector実画像 | `court_detection/tennis_court_detector-v1` | ordered KP14 |
| Synthetic Court V3 | `synthetic_data_generation/scenes/<scene>/datasets/court` | camera-view KP14、対象コート、camera poseと内部パラメータ |

TennisCourtDetectorは`dataset.json`、`index.npz`、JPEG shardを必須とします。
旧JSON＋個別画像の読み込み・移行機能は提供しません。`train / val`だけを持ち、
validationをtestとして代用しません。退化した注釈`QszoUKyCOHo_600`はsource設定で
明示的に除外し、除外IDがちょうど1件に一致しなければ停止します。

Synthetic consumerは`schema: v3`、`court_scope: target_court`専用です。
投影に複数コートがあっても、target bindingが指定する1面だけを全教師で共有します。
V1/V2、all-courtsは拒否します。splitは`train / validation / test`を
`train / val / test`へ対応付け、空splitとtrajectory group leakageを拒否します。
生成・保存形式・camera-view KP14の意味と座標契約の正本は
[Synthetic Court](../../synthetic_data_generation/dataset/court/README.md)です。

## モデルと教師

標準モデルと共通部品は`models/dinov3_dpt.py`にあります。
DINOv3の4段の特徴を`transformer_encoder.dim`へ揃え、最深段をTransformerで処理し、DPTが4段を融合します。
backbone幅と異なる場合は、各段に独立した学習可能な1×1射影を置きます。
同じ幅ならIdentityです。射影は凍結backboneの外で学習し、4段とも同じdownstream幅になります。
backbone構築と射影初期化の乱数消費を分離し、同じseedなら共通後段の初期重みも一致させます。
Transformerのpose queryをpose headへ、DPT特徴を4つのresidual dense headへ渡します。
DINOv3のロード・LoRA・共通Transformer部品は`src/utils/models`を利用します。
CNN encoder、FPN、U-Net、Transformerなし、linear headの選択肢はありません。

| 出力 | 内容 | 実画像 | 合成V3 |
|---|---|---|---|
| KP | 14 channel、各channel 1点のGaussian heatmap | 学習 | 学習 |
| SEG | backgroundを含む7クラスのコート領域 | 学習 | 学習 |
| LINE | binary line 1 channel | 学習 | 学習 |
| semantic LINE | backgroundを含む12種類の線 | 学習 | 学習 |
| pose | カメラ位置・回転・焦点距離（raw pose10d） | 教師なし | 学習 |

4つの画像教師は同じ幾何変換を共有します。SEG・LINE・semantic LINEはKP14から
推定したhomographyと物理線幅を使って生成し、元画像外やpaddingには外挿しません。
境界と細線は8倍の格子で描画し、画素内の被覆率を近似します。投影頂点を整数画素へ
丸めて細いポリゴンを捨てる処理や、KP位置への円による線の補修は新教師では使いません。
SEGは`float32 [7,H,W]`、semantic LINEは`float32 [12,H,W]`のクラス分布、
LINEは`float32 [1,H,W]`の0〜1の被覆率です。各画素のクラス分布は合計1で、
元画像外・paddingは背景1（LINEは0）です。クラスIDを補間せず、各クラスの被覆率を求めます。

categorical CE/Diceには分布をそのまま、LINEのBCE/Diceには被覆率を渡します。
IoU/Diceは既存のargmax・閾値による予測に対し、GT側を被覆率で重み付けします。境界の小数値をGT側で閾値化しません。
旧ハード教師とはschemaを区別し、そのスコアと新スコアを同一条件の結果として扱いません。
教師schemaの正本は`target_schemas.py`です。既定のKP sigmaは画像対角長の0.01、
LINE幅は通常線7.5 cm・baseline 15 cmです。各schemaの末尾の版番号は
データsourceのV3とは独立です。

モデル設定は`configs/model/dinov3_dpt.yaml`に集約しています。
既定はViT-B/16、1024次元・16 heads・8層のMHA + 2-D RoPE + SwiGLU、DPT large（512 channels）、
各dense headはhidden 256・residual depth 2です。数値設定を変更でき、
checkpointの読み込みでは保存された値を使用します。
FFNは2752（共通`default_ffn_dim(1024)`の8/3比を64の倍数へ丸めた値）です。
旧checkpointの保存dimとbackbone幅が一致する場合、射影のparameter keyは増えずstrict loadできます。

DINOv3の外部sourceは `paths.external_asset_root`、学習済み重みは `paths.checkpoint_root` から読む。
相対パスの正本は `configs/model/dinov3_dpt.yaml`。旧source配下の重みへのfallbackは行わない。
checkpoint内に保存された旧 `dinov3/checkpoints/<filename>` は、推論境界で同名の
`dinov3/<filename>` へ明示変換し、警告と `backbone_asset_migration` に記録する。
呼び出し側のresolverを優先し、省略時の旧layoutはprojectの `ckpt/` を使う。
checkpoint本体・保存architectureは変更しない。新配置の資産が無ければ停止する。

学習でも `paths.checkpoint_root=ckpt` を使う。既存の学習出力から再開・初期化するときは
`run.resume={role:artifact,path:court_detection/.../last.ckpt}` または
`run.init_weights={role:artifact,path:court_detection/.../model.ckpt}` を明示する。
これらは `paths.artifact_root=outputs` を参照し、DINOv3の初期weightは引き続きckptから読む。
文字列だけの指定はcheckpoint root相対で、resumeとinit_weightsは同時に指定しない。

## 反復推論の実験（#5052）

`--config-name train_flow` はKP14とLINEだけを対象にし、凍結したDINOv3の元画像特徴を全ステップで保持します。
`model.flow.feedback` を明示します。初回には描画せず、以降は直前に推定したノイズ除去後の結果を
毎回元画像に重ねます。描画画像と元画像の4段の特徴差を1×1 Convで融合して元画像特徴に加え、
最深段では元画像から特徴差へのCross Attentionも行います。

| feedback | 元画像に重ねる情報 |
|---|---|
| `kp` | 各KPの色付きリング（中心はsoft-argmax、濃さはピーク確率） |
| `line` | LINEの予測確率を使った半透明の線 |
| `dual` | 上記2画像を独立したバッチ要素としてエンコードしてから融合 |
| `none` | 再描画なし。元画像特徴、時刻、現在の座標とLINE状態で更新 |
| `calibration` | Transformerで推定したPose10Dでコートを投影した線。`loss=flow_pose` が必要 |

`models/flow.py` は正規化した14点のXYとLINE被覆率に対し、独立な標準正規ノイズから教師への
直線経路でFlow Matchingを行います。Transformerには点ID・XY・時刻のトークンとLINE状態のパッチ特徴を渡し、
DPTのKP・LINE出力から終点を推定します。学習時は更新ごとに時刻を巡回し、前時刻の描画には勾配を止めた
予備推論を使います。速度誤差に既存の密な教師の損失を加えます。検証・推論では教師を使わず
`model.flow.seed` で初期化し、`model.flow.steps` 回のEuler更新を行います。
⑤だけが毎回校正も返します。直接の姿勢教師は合成画像のみ、可視KPの再投影損失は両データ源で使います。
主点はpadding前の画像中心と仮定し、両端の奥行きが0.1 mを超える線分を描きます。全線が投影不能でも
LINE headの出力で代用しません。

共有キューに渡すコマンド例です。`run.fast_dev_run=true` を加えると1更新で勾配と検証を確認できます。

```bash
.venv/bin/python -m src.tasks.court_detection.scripts.train --config-name train_flow \
  model.flow.feedback=dual run.output_dir=court_detection/train/flow/dual
```

## 学習

入口は`src.tasks.court_detection.scripts.train`だけです。
既定は合成4枚＋実画像4枚の固定比率バッチ、4つのdense lossとpose lossです。
`data.source`が合成sourceを所有し、`mixed.sources.synthetic_court`がこれを参照します。
実画像sourceは`mixed.sources.tennis_court_detector`で指定します。
混合数の合計は`data.batch_size`と一致させます。

```bash
# このコマンドを共有training queueへ登録する。ローカルGPUへ直接起動しない。
.venv/bin/python -m src.tasks.court_detection.scripts.train \
  'data.source.scene_ids=[B00,B01,B02,B03]' \
  run.output_dir=court_detection/train/dinov3_dpt/s42-001
```

GPU実行手順は[training-queue skill](../../../.agents/skills/training-queue/SKILL.md)に従います。
worktreeも元repoのqueueを共有します。上記のscene集合・run出力先は実験ごとに明示します。
DINOv3の学習方法は`training=lora`や`model.encoder.train_mode`で設定できます。

`pose_supervision_mask`によりpose loss・pose metric・任意のKP–pose consistencyは
合成サンプルだけを対象にします。実画像にposeのゼロ教師を補いません。
評価対象が1件もない指標は、0ではなく出力なしにします。例えば実画像だけのvalidationでは、
pose誤差を記録せず`pose_sample_count=0`を残します。KP距離の対象点数は`kp_visible_point_count`です。
pose教師が必要な合成サンプルで欠落していたら、モデル・worker構築前に失敗します。
pose学習では`data/augmentation=pose_safe`を使用します。
`preserve_fx_fy=true`ではpose教師の有無によらず、実画像・合成のtrain/evalすべてを
クロップなしの等方的な長辺resizeにします。歴史的なキー名`val_short_side`も、この方針では長辺です。
Kは画像と同じ変換`K'=A K`を受け、外部poseは変更しません。右・下だけの最小patch paddingと
batch最大寸法へのpaddingを区別し、content maskを後続Transformerと座標復元へ渡します。
DINO自体にpadding attention maskはないため、比較時の評価順序・batch sizeも固定します。
推論も保存configの`preserve_fx_fy`を参照し、pose lossの有効・無効でresizeを切り替えません。
この共通化より前に学習したdense-only＋`preserve_fx_fy=true`のcheckpointは、短辺resizeを
使用した可能性があるため、記録された学習時のGit版で再現します。過去のconfigや実験証跡を
現行契約へ書き換えません。今回の4条件はすべてpose有効で、保存済みの入力寸法は変わりません。
`run.test_after_fit=true`は合成の明示的test splitだけを評価します。

DINOv3サイズの対照実験は`--config-name train_dinov3_size_ablation_s` / `train_dinov3_size_ablation_splus` /
`train_dinov3_size_ablation_b` / `train_dinov3_size_ablation_l`を使用します。backboneを完全凍結し、後続Transformer・DPT・headを
同じ容量に揃えます。共通条件は`configs/train_dinov3_size_ablation.yaml`、backboneと初期重み・中間層は各variantが正本です。
長辺512での本学習前にL4でViT-Lのメモリ・速度・pose座標整合を確認します。
`scripts.profile_ablation --output outputs/court_detection/profile/dinov3-size-ablation-l512/attempt-01`を
Colab skillの`--persist`付きで実行すると、コンパイルを含む初回と後続stepの時間、
GPUメモリ、loss/勾配、実際のbatch shape・画像ID・Kを保存します。短い容量確認は本学習結果と区別します。

学習後は各runの同じcheckpoint選択規則（保存configのvalidation monitor最良値）を使い、
`scripts.evaluate_ablation`で合成testと実画像valを別集計します。
20epochを終えてから`val/loss`最小のcheckpointを選び、testの値を選択に使いません。
`test_after_fit`の自動testは終端モデルを使うため、この最良checkpointの評価とは区別します。
保存config・target schema・strict state dictを復元し、入力manifest・画像ID順序・checkpointのhashと
backbone／射影／後続のparameter数を残します。実画像のposeを0点として集計しません。

```bash
.venv/bin/python -m src.tasks.court_detection.scripts.evaluate_ablation \
  --checkpoint /path/to/selected.ckpt \
  --output outputs/court_detection/evaluate/dinov3-size-ablation-s-shared1024/s42
.venv/bin/python -m src.tasks.court_detection.scripts.compare_ablation \
  --evaluations /path/to/s/evaluation.json /path/to/splus/evaluation.json \
                /path/to/b/evaluation.json /path/to/l/evaluation.json \
  --output outputs/court_detection/report/dinov3-size-ablation-shared1024/comparison
```

比較入口はデータ版・画像順序・前処理・学習条件・後続容量が異なる結果を拒否します。
固定IDの定性画像はbatch 1で再推論し、4モデルの同じheadを横に並べます。
pose図は緑がGT KP14、赤が予測poseからの再投影で、正のdepthかつ画像内の点を表示します。
Colab上ではevaluation/reportの出力をColab skillの`--persist`でDriveへ保存します。

`data/processing`はpreviewや教師検査にも使うtarget選択です。学習の既定は`all`で、
`loss=default`はpose lossを無効にする明示的なdense-only実験に使用できます。

## 合成データ規模の比較

`--config-name train_data_scaling` は合成のみ（batch 8）・ViT-B＋幅768・更新数基準の専用設定です。
明示した `*.dataset.json` を生成器の validator で照合し、採択済みの合成画像だけをtrainにします。
データ版・生成seed・hashをmanifestから記録し、実画像全体を動画単位で固定したval/testで評価します。
固定分割の生成、必須設定、checkpointの保持と指定更新数での評価、対数軸の比較表・曲線は
[データ規模比較](scaling/README.md)を参照してください。

## 学習前の確認

`review_dataset.py`は両sourceのGTを表示し、checkpoint・GPUは不要です。
`preview_augmentation.py`は実際の学習tensor、可視KP、各クラスの画素数を確認します。
heatmap previewもこの入口へ統合しています。各drawをoverlayとtarget-onlyの2行で表示し、
LINEの濃度・categoricalの色とalphaに被覆率を反映します。JSONにはfractional pixel数と
クラス別pixel massも保存します。

```bash
.venv/bin/python -m src.tasks.court_detection.scripts.preview_augmentation \
  data/source=synthetic_court data/processing=all data/augmentation=pose_safe \
  preview.require_pose=true preview.split=val preview.max_samples=4

.venv/bin/python -m src.tasks.court_detection.scripts.preview_augmentation \
  data/source=tennis_court_detector data/processing=all \
  preview.split=train preview.max_samples=4
```

YouTubeの取得・20点注釈・専用previewは、このタスクの提供範囲に含めません。

## 推論・checkpoint

公開推論重みは[Hugging Face](https://huggingface.co/Motoki098/tennis-lab-models)から取得できます。
repo rootで実行してください。

```bash
.venv/bin/python -m src.utils.model_weights --checkpoint-root "$PWD/ckpt" --model court
```

SHA検査・既存ファイルの扱い・再現手順は[重み取得CLI](../../utils/README.md#published-detector-weights)、
利用条件は[LICENSES.ja.md](../../../LICENSES.ja.md#published-artifacts)を参照してください。
backboneは同梱していますが、現行ローダーの構築にはDINOv3コードと初期weightも必要です。

既定checkpointは`ckpt/court_detection/multiscale_depth3/b863df1f01f0.ckpt`です。
4つのdense headとpose headを持ち、residual depthは3です。
`CourtPredictor.load_from_checkpoint`は保存モデル構成・target bundle・解像度を読み、
全モデル重みを`strict=True`でロードします。過去の別アーキテクチャへのfallbackはありません。
学習専用のsource/run設定は推論のために補完しません。
`outputs/`内のモデルは`visualization.checkpoint={role:artifact,path:court_detection/.../model.ckpt}`で指定します。
Python APIでは同じresolverと`checkpoint_role=PathRole.ARTIFACT`を渡し、
事前学習backboneは`paths.checkpoint_root`から読みます。

`CourtPredictor.predict(rgb, postprocess="hybrid")`はraw headとhomographyを分けて返します。
ordered KP14とLINEでHを推定し、失敗理由を返します。別Hへの代替はありません。
当てはめを別のプロセスで行う場合は、`postprocess="none"`の結果を`hybrid_fit`に渡し、返る`HybridFit`の`run()`を呼びます。値は同じです。
KPだけのPROSACは、USACの向き判定に対応して元のテンプレートとx軸を反転した
テンプレートの両方を評価します。反転側のHは元の座標系へ合成して戻し、同じpixel閾値で
打ち切った再投影誤差の二乗和が小さい側のinlierを選びます（同点は元の向き）。
最終の最小二乗再当てはめは元のテンプレートで行い、両方が不成立なら`prosac_failed`です。
`ConfidenceHomographyResult.prosac_orientation`は採用したPROSAC入力の向きを
`ProsacOrientation.IDENTITY`（`identity`）または`X_REFLECTED`（`x_reflected`）で返します。
再当てはめ以降を含むすべての失敗では`None`です。最終Hは常に元テンプレートから画像への写像です。
`CourtPrediction.geometry_diagnostics()`にも`kp_only_status`と
`kp_only_prosac_orientation`（同じ文字列、失敗時はJSONの`null`）を記録し、
監査JSON・tennis_sceneのcourt_kp診断へ引き継ぎます。
下流の採用点数`max_kp`は4〜8です。`downstream_keypoints()`は再投影14点と
画像内validityを返し、失敗時はゼロ座標・全不可視です。
raw KPは原画像pixel、raw LINEはnative gridで、結果は両サイズと、native gridの画素を
原画像へ戻す対応`source_from_model`を保持します。点も密なmapもこの対応で戻します。
両サイズの比だけでは戻せません。画像の端どうしを合わせる縮小と、左上の画素の中心を
合わせる縮小では、同じ倍率`s`でも位置が`0.5 * (1 / s - 1)` pixelずれるためです
（1280→512で0.75 pixel）。

`CourtLinePredictor`などのhead別APIは同じforward経路へ委譲します。
LINEだけの利用は`predict(rgb, heads=("line",), postprocess="none")`と明示します。
固定カメラ向け領域探索は`inference/regions.py`に残し、`tennis_scene`が利用します。
合成データ生成のalignmentも`CourtLinePredictor`を利用します。

clip単位の既定は旧処理です。`postprocess.support_method=legacy`はconfidence順の
支持点選択と元の反復fitを使い、境界打切り・相関群による選別は行いません。
`region_search.acceptance_method=legacy`は全14点の画像・content内投影、凸性、
面積`min_area_ratio`以上、`min_inliers=8`以上を要求します。
inlier距離は元画像の対角長×`inlier_distance_ratio=0.005`です。
合格候補をinlier数、confidence和の順で選び、同点では提案順を保ちます。
`enabled=false`なら領域gateを実行せず、元のhybrid結果と画像内validityを返します。
この経路は新しい品質計算やRGB精密化を起動しません。
`quality.schema=court_legacy_geometry_v1`はgeometryの成立だけを表し、`scope=geometry_only`、
`score=null`です。領域採否は`region_selection.candidates`に分けて残します。

新方式は再利用用の明示profileであり、clip既定には採用していません。
支持点方式、採否方式、RGBの使用はそれぞれ設定します。
`region_search.acceptance_method=quality`では、画像内に見える線の一致、
独立した支持の分布と投影の安定性を判定し、画像との交差面積が十分な凸な候補のうち
品質costが最小の領域を選びます。`enabled=false`でもこの明示profileは品質を判定します。
合格候補がなければ`CourtRegionUnavailable`と候補ごとの理由を返します。

`postprocess.support_method=candidate_subsets`は、各初期Hに対して空間分布とconfidenceの
支持集合を明示的に作り、各集合を固定して最大8点で解きます。最適化後に支持集合が変われば、
別候補として親candidate IDとともに登録します。1 seedで同じ集合は再実行せず、
`max_support_candidates`で候補数を制限します。採用するHと、そのHを実際に解いた集合は一致します。
集合の循環による暗黙のH切替はありません。`fixed_subsets`は初期集合だけを解く前方式です。境界から
`boundary_margin_cells`未満の座標は外側への移動を拘束しない片側制約です。
`duplicate_distance_cells`以内のピークの連結成分から、1候補には最大1点を使います。
rawは変更せず、`keypoint_observations`に打切方向と相関群、`support_solves`に
実際の集合・H・残差・optimizer終了理由を残します。これらの固定集合方式では、
最適化開始時に可視だったLINEを画面外へ移しても残差から消えません。
中間実験の`adaptive`は削除し、旧処理は`legacy`だけで明示します。

診断`quality.schema=court_quality_v1`の`score`は小さいほどよい順位用costで、
正解確率や参照とのpx誤差ではありません。forward/reverse線残差のRMSを許容距離で割った和、
全14点の最大投影標準偏差と1本の線を除いたときの最大変位をそれぞれの制限で割った値、
`2-forward_support-reverse_support`を加算します。計算できないときは`null`です。
距離は入力cropのpixel、比率の分母は領域比較に共通な元画像の対角長です。
`line.segment_support`、`line.visible_segment_mask`、`line_coverage`、
`supported_keypoints`、`normalized_condition`、`max_projection_std_px`、
`max_leave_line_out_px`と`reasons`を保持します。安定性は各線を1群とし、実際のKP制約と合わせた
局所線形化で測ります。LINE自体の誤検出・semanticな取り違えを証明する指標ではありません。
同じモデル・品質設定の推定間で比較し、camera別の推定を使う側も`accepted`を必ず確認してください。

`acceptance_method=quality`と`region_search.refinement_method=model`は上記のモデル内部品質を採否に使います。
`refinement_method=rgb_paint`は元RGBの1frameとモデルHから塗線中心へ精密化します。
この指定には`acceptance_method=quality`が必要で、legacy採否との組合せはエラーです。
RGB精密化はregion APIとscene componentの段階で行い、`CourtPredictor.predict`単独はモデルHまでを返します。
`region_search.paint`に探索幅・edge対の条件・支持・残差・安定性の全設定があります。
camera固有のmaskや参照は使いません。`paint.version=semantic_consensus_v2`は両側の明るさ
勾配の中心からstripe候補を測り、両方向2本ずつのprojective gridを独立した残りの線で検証します。
モデル近傍のstripeとcoarse候補を比較し、幾何で確認できた近傍対応を優先します。
coarseで直線が見つかっただけでは必須にせず、モデル投影・コート全体・代替stripeの検査を
通った線だけを初期支持とします。未確認stripeの喪失は診断に残し、確認済みの線の喪失や
別のstripeへの移動は拒否します。全coarse stripeを必須にした中間実験の`paired_edges_v1`は
productionから削除し、当時のコードと結果はknowledgeのcommit付き再現記録に保持します。

線残差、未解決の意味対応、各物理線を独立群とする投影標準偏差と線除去の影響を確認します。
線の除去後にrankが不足する場合は、変位を捏造せず`essential_lines`に記録します。
その線が意味確認済みであることと、全線での外挿不確かさの合格を必要とします。
計算できる線除去変位は従来どおり判定に使い、fit成功だけでは採用しません。

RGB方式の`quality.schema=court_quality_v2`は、`model_consistency`（従来v1）と
`rgb_paint`（`court_rgb_quality_v1`）を分離します。RGB側の`lines`は固定した物理線名、
支持位置数・coverage・元画像pxの中央値/p95残差・曖昧性を持ちます。
`initial_stripe_lines`、`initial_supported_lines`、`lost_unconfirmed_stripes`で測定候補と必須支持を区別します。
`confirmed_initial_residual_px`は確認済み対応の保持、`shifted_confirmed_lines`は別stripeへの移動を表します。
`stability`は全14点の標準偏差と可視点の最大値、計算可能な線別除去の最大変位、
除去するとrankが不足する`essential_lines`です。
順位用`score`は線別p95残差の平均、可視点の最大標準偏差、線除去の最大変位を
各設定上限で割った和（`dimensionless_paint_cost`、小さいほど良い）です。
旧Hは`model_homography`、精密化を試したHは`rgb_fitted_homography`に残ります。
`fit_source=rgb_paint_lines`の最終HはKP等式を使わず、`selected_keypoints`は空です。
初期モデルHの支持集合・残差・solver履歴は`model_geometry`へ分離し、最終Hのraw KPに対する
再投影誤差を`residuals_px`へ記録します（不合格時はnull）。全領域が不合格の場合も
`CourtRegionUnavailable.candidates[*].geometry`に両段階の診断を保持します。
RGB不合格時に旧Hを採用Hへ戻すことはありません。品質を利用する側はschemaとmethodを
確認し、異なる方式のscoreを混ぜず、`accepted`を満たす推定だけを選んでください。

`tennis_scene`の診断schemaは`court_kp_quality_v2`です。品質不合格は`quality_rejected`とし、
採用Hは`null`、下流点はゼロ・全無効にします。調査用のHは`rejected_homography`に分けます。
`keypoint_observations`には境界・重複で除外したindexを残します。
`min_inliers` / `inlier_distance_ratio`はlegacy採否だけに使い、品質profileには使いません。
品質・後処理の全設定はcomponentのcache identityに入ります。

KPのcamera-view順序を複数cameraの物理point identityへ自動変換しません。
向きの設定は[tennis_scene](../../tennis_scene/README.md)を参照してください。

## Dataset review / inference UI

保存KP・派生targetと予測を原画像へ重ね、KP・SEG・LINE・semantic LINEを比較します。
dataset体系表、点名・座標・可視性の検品、raw注釈の閲覧は
[Web UI利用ガイド](visualization/README.md#データセット閲覧)を参照してください。
poseの画面表示は提供しません。dataset catalogは実画像と合成V3だけを受理し、
旧合成sceneや壊れたstoreは理由を表示して無効化します。
checkpointは本文の保存構成・target bundleを検証し、対応しない構成は理由付きで拒否します。
採点対象は教師schemaとchannel意味が一致するlayerだけです。直前のハード教師を持つ
既定b863などは予測を表示できますが、schemaの異なるdense headは警告付きで採点から除外します。
新教師を使う学習は新しいrunとして開始し、旧target bundleからの同一条件resumeとして扱いません。

検証入口は`.venv/bin/python -m pytest tests/unit/tasks/court_detection tests/integration/tasks/court_detection`です。
`local_data`テストは実データ・既定checkpointがある環境で明示的に実行します。
