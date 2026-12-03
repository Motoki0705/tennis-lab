#2707 の連続入力は、**6 clip × 4 camera の24系列、計13,656画像**で実装できます。採点は既存の6,844画像・26,276疑似BBoxを使います。採点フレームはほぼ2元フレーム間隔なので、**元フレーム単位の欠測・復帰は評価できる区間がごく少なく、条件間の時間比較には採点点列上の指標が必要**です。 [#2707](https://github.com/Motoki0705/tennis-lab/issues/2707) · [合意記録](https://github.com/Motoki0705/tennis-lab/issues/3176#issuecomment-7317763035)

## 1. 連続入力の範囲

| Clip | 採点元フレーム、両端含む | 採点点[local path] | 実入力[local path]、stride 1 | 4 camera の実入力 |
|---|---|---:|---:|---:|
| 003 | 0–368、2刻み | 185 | 0–368 | 1,476 |
| 004 | 0–500、501–585、それぞれ2刻み | 294 | 0–585 | 2,344 |
| 013 | 0–468、2刻み | 235 | 0–468 | 1,876 |
| 028 | 0–500、501–1287、それぞれ2刻み | 645 | 0–1287 | 5,152 |
| 040 | 0–416、2刻み | 209 | 0–416 | 1,668 |
| 057 | 0–284、2刻み | 143 | 0–284 | 1,140 |
| 合計 |  | 1,711 | 3,414元フレーム | 13,656 |

全 clip の最初と最後が採点点です。実映像による前置き warm-up は全24系列で **0 frame** です。冷始動を含めて採点し、公式構成に padding や出力待ちがある場合は系列ごとに記録します。最長系列は `028` の1,288 frame、約21.49秒です。

CPU で `load_manifest()`、`load_reference_frames()`、`np.diff(clip["evaluation_frames"])` を実行し、採点点・欠け・分母を確認しました。`multiview-v1` の manifest SHA-256 `b9a33f87ac980c55ebc285c9a5a6f5edd657687be920aea2e14857c1ee845a45` から `clip.json` と `source_videos` を照合し、24 MP4 のファイル SHA-256 が一致しました。`ffprobe -select_streams v:0 -show_packets -show_streams` で全24本が **1920×1080、H.264 High、yuv420p、60000/1001 fps**、表示順の PTS が `source_frame × 1001` tick、time base が `1/60000` と確認しました。`003/cam0` と `004/cam1` の13点では、連続デコードと既存のランダムアクセスの BGR が画素単位で一致しました。 [採点 manifest](https://github.com/Motoki0705/tennis-lab/blob/45cae67a4cb37680463e123d14fa5aef82141927/data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-player-evaluation-v1/manifest.json) · [bundle loader](https://github.com/Motoki0705/tennis-lab/blob/45cae67a4cb37680463e123d14fa5aef82141927/src/tennis_scene/evaluation/player_pose/bundle.py#L86) · [動画 reader](https://github.com/Motoki0705/tennis-lab/blob/45cae67a4cb37680463e123d14fa5aef82141927/src/utils/video/reader.py#L162)

## 2. 入出力と receipt

- `(clip_id, camera_id)` ごとに query・memory・ID allocator を初期化し、表示順に全元フレームを渡します。receipt に媒体と両 manifest の SHA-256、実入力の開始・終了・件数・順序、FPS と stride、reset、実履歴と要求履歴、前後 padding、lookahead、初出力を保存します。各出力に対象 `FrameKey` と、出力時点で最後に消費した元フレームを持たせます。これで未来参照や出力のずれを検査できます。
- 検出条件は native decoder の人物 BBox と score を、track 採否や補間の前に取得できる場合に作ります。元画像の xyxy に戻し、採点キーに限定して `player_model_predictions_v1` の6,844行を書きます。推論済みの空出力には空配列を使います。公式仕様による境界の出力不能は理由付きで記録し、固定分母の運用 Recall では欠測に数えます。途中停止・NaN・キー欠落は条件失敗として記録します。
- Native track 条件の sidecar は `FrameKey` と行番号で結び、camera-local ID、現在画像の参照有無、同フレームの検出との対応、状態更新、BBox の由来、score の意味を保存します。予測・補間・保持だけの行には観測の証拠を要求する集計で使えるよう、その由来を明示します。観測の根拠が取れない行は `unknown` とします。公式閾値と共通 `score ≥ 0.50` はそれぞれ再マッチし、人物 score を取得できない条件の共通閾値は N/A とします。 [予測の読み書き契約](https://github.com/Motoki0705/tennis-lab/blob/45cae67a4cb37680463e123d14fa5aef82141927/knowledge/runs/run-meiji-player-model-comparison/prediction_rows.py#L20) · [既存採点器](https://github.com/Motoki0705/tennis-lab/blob/45cae67a4cb37680463e123d14fa5aef82141927/src/tennis_scene/evaluation/player_pose/scoring.py#L267)

## 3–4. 時間診断と難例

**確認した制約。** 採点外の1,703元フレームは全選手・全視点で `no_gvhmr` です。同一選手・視点で適格な隣接元フレームは、`004` と `028` の500→501に計32組あり、3連続は0組です。したがって、元フレーム単位で両端を確認できる欠測 run の分位点は N/A です。採点点列上では、元フレーム差が2以下で両端が適格な26,153組を使えます。集計は各 `pseudo_gt.npz` の `box_reasons` と `evaluation_frames` を突き合わせて行いました。 [参照と品質マスクの定義](https://github.com/Motoki0705/tennis-lab/blob/45cae67a4cb37680463e123d14fa5aef82141927/knowledge/runs/run-meiji-multiview-player-evaluation/README.md)

| 指標 | 定義案 |
|---|---|
| 欠測 run・検出復帰 | clip・camera・選手ごとに、適格な採点点の hit/miss を並べます。参照欠測、画面外、予定した採点点の穴、系列境界で区間を切ります。採点点列では連続 miss の点数と、最初の miss 点から次の hit 点までの秒を中央値・P95・最大で報告します。両端を確認できた run と打切り件数を併記します。点の間のフレームは未知です。 |
| 再出現からの遅延 | 理由を同定できる状態から最初の適格点に戻った時刻を起点に、最初の hit までを測ります。同じ点で hit なら0秒、途中で参照が失われれば打切りです。完全画角外からの復帰は0例、`insufficient_in_image` からの適格復帰は3点、適格なまま局部遮蔽フラグが解消した点は60点でした。後二者は、その状態名と件数を付けて報告できます。 |
| 交差・独立 box・重複／統合 | 両選手が適格で疑似BBox同士の IoU `> 0.10` が続く区間で、中心 x の左右順が反転するものを交差候補とします。中心差が平均BBox高の10%以内の点は順序判定から外します。試算で24区間・521選手ペア点です。分母はこのペア点で、両者に異なる box が割り当たった割合を出します。重複候補は割当済み選手だけに IoU ≥0.50 を持つ未割当 box、統合候補は両疑似BBoxの各70%以上を覆い、2人の外接矩形と IoU ≥0.50 で、独立2箱が成立しない場合とする案です。 |
| 位置・サイズの時間残差 | 同じ選手の連続した適格点で両方 hit したとき、`予測中心の変位 − 参照中心の変位` を平均参照BBox高で割ります。サイズは `log(予測幅／参照幅)` と高さの比の差分です。比較に使えた組数と、全条件で hit した共通組の値を添えます。 |
| 追跡 ID | 同じ適格区間内の連続した実観測 match で ID switch、hit→miss→hit で断片化、選手ごとの有効 match に占める最多 ID の割合で一貫性を出します。再捕捉時の ID 変更も数えられます。分母は対応を確認できた点・遷移です。Precision、AP、標準 HOTA・IDF1 はこの参照では N/A です。 |

マッチングは閾値ごとに全適格選手を一対一割当してから層別します。既存の身長区分は `<80`[local path]`[80,160)`[local path]`≥160 px` で **13,330／8,482／4,464件**。既存 `prepare_difficulty()` を実データで実行し、疑似BBox近接 **2,138件**、局部遮蔽 **370件**、画像端から10 px以内 **275件**、速い手首 **2,609件**を再現しました。clip・camera・選手別も既存キーを使えます。全身の画像上の動きには、参照BBox中心の移動距離を平均BBox高と経過秒で割る案です。適格な26,153組の P50/P90 は **0.296／1.179 BBox高/秒**。この閾値を予測を見る前に固定すれば全条件で分母が揃います。 [既存の難例集計](https://github.com/Motoki0705/tennis-lab/blob/45cae67a4cb37680463e123d14fa5aef82141927/knowledge/runs/run-meiji-topdown-pose-comparison/pose_difficulty.py#L89)

単フレーム対照8条件は `comparison-evidence.json` から予測と精度 receipt の SHA-256 を照合し、`read_predictions(..., expected_frames=...)` で各6,844行を読み直しました。点列診断には保存予測を再利用できます。元フレームの追加推論は速度と必要な overlay 区間に絞る案です。DINO TRT16 は #2363 に全元フレームの検出と追跡があり、24視点の媒体・descriptor・検出への依存を確認しました。最初の同期 overlay 候補は #2636 の **`004/cam3 f282`** と **`028/cam3 f641`** です。どちらも既存 cohort 内で、独立 box の消失と ID 変化を追えます。 [保存予測の証拠](https://github.com/Motoki0705/tennis-lab/blob/45cae67a4cb37680463e123d14fa5aef82141927/knowledge/runs/run-meiji-player-model-comparison/comparison-evidence.json) · [#2636 の映像確認](https://github.com/Motoki0705/tennis-lab/blob/45cae67a4cb37680463e123d14fa5aef82141927/knowledge/runs/run-meiji-stopped-clip-observations/README.md#L42)

## 5・7. 速度 manifest と資源見積もり

速度用は **`003/cam0 0–129`、`004/cam3 200–329`、`028/cam1 550–679`** を提案します。各系列で reset し、先頭30 frame を状態 warm-up、後続100 frame を定常計測に使います。全条件で **390実入力・300定常サンプル**です。媒体 SHA-256・範囲・順序を固定し、公式の未来参照が必要なら対象区間内の出力と必要な後続入力・flush を記録します。

毎フレーム forward する構成は既存 `benchmark()` に B1 の順序付き入力を渡せます。現行 harness は cold start、warm-up、計測で先頭から読み直すため、各開始に reset を結びます。生サンプルは3×130件を保存し、定常 P50/P95 は各ブロック後半の300件で集計します。窓単位で出力する公式構成には、窓の wall time、出力数、初出力までの時間、lookahead を記録します。同期済み `stage_wall`、CUDA event の `model_gpu`、NVML のロード前からの増分、torch allocated/reserved を再利用します。長系列のメモリ増加は `028/cam3` 全1,288 frame で、同じ位置の使用量と系列全体時間を測る案です。 [#2497 の計測契約](https://github.com/Motoki0705/tennis-lab/blob/45cae67a4cb37680463e123d14fa5aef82141927/src/utils/inference_benchmark.md%23%E8%A8%88%E6%B8%AC%E3%81%A8%E9%9B%86%E8%A8%88) · [harness の入力順](https://github.com/Motoki0705/tennis-lab/blob/45cae67a4cb37680463e123d14fa5aef82141927/src/utils/inference_benchmark.py#L659)

| 単フレーム対照 | 過去の B1 wall P50／P95 (ms) | NVML 増分[local path] allocated peak (MiB) | 短区間の推定占有時間 |
|---|---:|---:|---:|
| DINO PT16 | 165.69／170.71 | 2,406／2,102 | 92秒 |
| DINO TRT16 | 94.79／101.53 | 984／12 | 61秒 |
| RF-DETR-L PT16 | 39.77／48.48 | 368／285 | 27秒 |
| RF-DETR-L TRT16 | 26.43／33.46 | 142／7 | 15秒 |
| ECDet-L／X O365 PT16 | 52.91／63.14、50.75／55.68 | 324／264、432／365 | 27秒、26秒 |
| RT-DETRv4-L／X PT16 | 53.67／60.03、58.16／73.34 | 338／273、570／477 | 44秒、45秒 |

過去の RTX 5060 Ti、PyTorch 4／OpenCV 1 の receipt から、`420 / images_per_s + load + cold_start` で8条件計 **約5.6分**です。420は390実入力とharnessの全体 warm-up 30回で、初回 forward は `cold_start` に含みます。CUDA event の forward 合計は約155秒相当です。8条件すべてで長系列を追加する場合は、再ロードを除き約11.8分相当です。共用の圧縮媒体は216 MiB、390枚の BGR キャッシュは2.26 GiB、既存重み・拡張・使用 plan は重複除外で4.80 GiB、追加の短区間 timing JSON は約2 MiBです。旧 receipt のパスから移動していた ECDet／RT-DETRv4 の4重みと RF-DETR-L の B1 plan は保存先を見つけ、SHA-256 が一致しました。推定には queue 待ち、デコード、再ビルド、追加 parity 推論を含めていません。 [過去の計測表](https://github.com/Motoki0705/tennis-lab/blob/45cae67a4cb37680463e123d14fa5aef82141927/knowledge/runs/run-meiji-player-model-comparison/conditions.csv)

呼び出し口は DINO の `speed_models.Dino`、RF-DETR の `rfdetr.benchmark_adapter()`、ECDet の `edgecrafter.make_benchmark_adapter()`、RT-DETRv4 の `Assets.verify()` と `benchmark_adapter()` です。#2702 は同じ BGR 入力契約と予測 receipt が揃った条件から接続できます。ECDet／RT-DETRv4 の既知の TRT 変換不成立は既存証拠を使います。新しい時系列 TRT 条件は、同じ入力列で PT16 と BBox・score・ID 対応・状態 shape/dtype・reset 後の再現性を照合して Pareto の採否を決めます。 [DINO](https://github.com/Motoki0705/tennis-lab/blob/45cae67a4cb37680463e123d14fa5aef82141927/knowledge/runs/run-person-model-speed-baseline/speed_models.py#L151) · [RF-DETR](https://github.com/Motoki0705/tennis-lab/blob/45cae67a4cb37680463e123d14fa5aef82141927/knowledge/runs/run-meiji-player-model-comparison/rfdetr.py#L301) · [ECDet](https://github.com/Motoki0705/tennis-lab/blob/45cae67a4cb37680463e123d14fa5aef82141927/knowledge/runs/run-meiji-player-model-comparison/edgecrafter.py#L254) · [RT-DETRv4](https://github.com/Motoki0705/tennis-lab/blob/45cae67a4cb37680463e123d14fa5aef82141927/knowledge/runs/run-meiji-player-model-comparison/rtdetrv4.py#L345) · [#2702](https://github.com/Motoki0705/tennis-lab/issues/2702)

## 6. 実装境界とテスト

- `knowledge/runs/run-meiji-temporal-detr-detection/` に媒体計画・系列実行と receipt・速度計測・集計と overlay を置きます。`bundle`、`prediction_rows`、既存 adapter、`score_players()` を読み取りで再利用します。`src/tennis_scene/evaluation/player_pose/temporal_detection.py` の新規追加は、既存 matcher での行対応と、時刻・適格マスクから計算する欠測・復帰・残差・ID 集計に絞る案です。層別の閾値と Meiji 固有の入力は run 側に置けます。
- CPU fixture は、①異なる2系列で採点外も順に入力し、reset と遅延出力の対象キーを検査、②1箱を2人に割り当てる誤りと層別前後のマッチ差を検査、③未知点・打切り・不等間隔と、高速移動に正しく追従したとき残差がゼロになる例を手計算で照合、④速度の順序・300件・warm-up除外・終端同期を疑似時計で検査、の4組です。既存の bundle、比較予測、scorer、難例時刻、終端同期・backend 拒否のテストは **18件通過、pytest 4.13秒**でした。 [テスト作成方針](https://github.com/Motoki0705/tennis-lab/blob/45cae67a4cb37680463e123d14fa5aef82141927/tests/README.md%23%E3%83%86%E3%82%B9%E3%83%88%E4%BD%9C%E6%88%90%E6%96%B9%E9%87%9D) · [採点テスト](https://github.com/Motoki0705/tennis-lab/blob/45cae67a4cb37680463e123d14fa5aef82141927/tests/unit/tennis_scene/evaluation/player_pose/test_scoring.py) · [同期テスト](https://github.com/Motoki0705/tennis-lab/blob/45cae67a4cb37680463e123d14fa5aef82141927/tests/unit/utils/test_inference_benchmark.py#L214)
- 下流は代表 clip で、検出置換なら新しい BBox 行から COCO17 と CLIP 特徴を生成して共通追跡へ、native ID 利用なら同じ特徴と実観測フラグを camera-local ID に結びます。`frame_offsets` と `source_rows` を保ち、選別とカメラ間対応は既存経路に渡します。現行の永続入力検査が受理する検出器は DINO／RF-DETR-L です。時系列モデルの3Dまでの検証には、候補の出自を保持する実験用接続の合意が必要です。 [人物の観測契約](https://github.com/Motoki0705/tennis-lab/blob/45cae67a4cb37680463e123d14fa5aef82141927/src/tennis_scene/pipeline/README.md#L326) · [保存入力の検査](https://github.com/Motoki0705/tennis-lab/blob/45cae67a4cb37680463e123d14fa5aef82141927/src/tennis_scene/pipeline/orchestration/people_artifacts.py#L41)

親に決めてほしいのは、**固定 cohort では採点点列の時間指標を採用し、元フレーム単位の完結 run と物理的な再出現遅延を N/A として受け入れるか**です。元フレーム単位の実測を必須にする場合は、別途固定した参照が必要です。実用上の「同等」まで判定する場合は許容差も事前に固定してください。公式の履歴・未来参照・padding と #2702 の追加条件は、資産と receipt が揃った時点で確定できます。

調査対象は `codex/parent-2707-issue-2707-primary` の `45cae67a4cb37680463e123d14fa5aef82141927` です。CPU 調査のみで、worktree は clean です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}