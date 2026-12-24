# Ball detection training

公開入口は `src.tasks.ball_detection.scripts.train`。GPU実行は元repo共通のtraining queueを使う。

| stage | 初期化 | 実装と教師 |
|---|---|---|
| `convnext_heatmap` | 保存configで明示 | `convnext_heatmap/`の既存Lightning/GAN。既存heatmap契約 |
| `temporal` | `--architecture dpt\|query --phase pretrain\|finetune` | `temporal/`。共通128frame pack、逐次重み・AdamW継承、heatmap／直接座標 |
| `vjepa` | なし（seed で初期化） | [`../vjepa/`](../vjepa/README.md)。保存済み特徴、共通heatmap objective |
| `vjepa_fusion` | scene形式の検出器 | [`../vjepa/fusion/`](../vjepa/fusion/README.md)。凍結CNNの特徴とV-JEPA特徴、共通heatmap objective |

ConvNeXtの設定と混合fine-tuningの実行例は[Ball Detection](../README.md#meiji混合ft)を参照する。
JPEG復号・GPU転送・precision・compileは `runtime/`、採点は `evaluation/`、保存と復元は `checkpoints/` が担当する。

## 実験記録

学習・評価の保存先は、選択したどの dataset の中にも置かないでください。シンボリックリンクの解決後のパスで検査します。
比較評価で `fail_fast=false` の場合、入力の識別に失敗したジョブを記録し、残りのジョブを続行します。
出力先が入力と重なる場合は、レポートを書き込む前に比較全体を停止します。

[選択と教師](../data/README.md#学習評価の選択)は両経路で共通です。ConvNeXt は `data.json` と checkpoint 内の
`BallDataModule.experiment`、長系列は `run.json` と再開用 checkpoint に、各 dataset の SHA-256、
順序を含む clip ID と split の digest、解決済みの教師・窓・抽選設定、seed、Git commit を記録します。
これらが変わった状態での再開は拒否します。推論や重みだけを取り込む初期化では旧 checkpoint も利用できます。
長系列の入力は [窓の準備](../data/windows/README.md#窓の準備) で作成します。

## 共通heatmap objective

`training/heatmap_objective.py` の `heatmap_objective(logits, batch, sigma_ratio=.012, gamma=2.)`
を長系列DPTの更新に使う。

logitsはnative /4格子の `(B,T,H,W)`、batchはnormalized `uv: (B,T,2)` と
boolean `position_valid` / `heatmap_valid: (B,T)` を持つ。
position_validはheatmap_validの部分集合で、位置教師は有限の[0,1]座標を要求する。
位置教師には格子対角比sigmaのGaussian、確認済み不在（heatmap_validのみtrue）には全面0を作る。
未知・座標不明・教師領域外はdatasetがheatmap_validをfalseにし、目的関数で除外する。
目的関数は領域・不在ラベルを推測せず、渡されたmaskだけを使う。
空間平均のFocal BCEを求め、heatmap_validなframeだけで平均する。教師・損失はFP32。
返り値はscalar lossと `(B,T)` のper-frame lossで、後者の集計にも必ずmaskを使う。
全不在のbatchは有効、教師0件のbatchは拒否する。

任意Tのモデルと重み専用artifactは [MDDモデル](../models/mdd/README.md#任意長のheatmap専用モデル) を参照。

## 共通packによる更新数ベースのtemporal学習

`--stage temporal`はDPTのheatmapと、query-onlyの直接座標を扱う。
DPT事前学習からqueryへはCNNのみ、それ以外の同構成の逐次段階へは全重みを継承する。
queryの設定は単一queryの `model/mdd_temporal_query.yaml`、4ストリームmHCの `model/mdd_mhc_query.yaml`、
MSDA/CAの `temporal_models/mdd_multiscale_query.yaml` から選ぶ。
実験行列・本学習の予算は呼出側で決める。
学習・評価・比較動画のCLIは、任意入力を含む全pathに絶対pathを要求し、共通の
`NonHydraPathBoundary`で存在・role・入力/出力方向を処理開始前に検証する。
異なるdirectoryのmanifest・較正結果・比較runは、それぞれ明示したartifactとして読める。
窓と採点集合は[data/windows](../data/windows/README.md#全フレーム教師の可変長窓)、
閾値・指標の規則は[確定プロトコル](../../../../knowledge/runs/run-ball-all-frame-protocol-20261022/protocol.md)を参照。

必須指定はモデル・train/evaluation manifest・段階・アーキテクチャ・seed・更新数・
1更新の入力frame数（128の整数倍）・microbatchの窓数・LR・warmup更新数・最小LR比・
weight decay・gradient clip・評価/保存の更新間隔・Gaussian sigma比・focal gamma・
位置判定距離・拡張・runtime。これらの学習予算に暗黙の既定値はない。
`--schedule-updates`と`--schedule-offset`で段階を越える曲線を固定し、`--initial-learning-rate`から
peakまで線形warmupした後、最小LR比までcosineで減衰する。継承時は接続点のLRを照合する。
`--freeze-updates`は各段階のCNN凍結更新数、`--encoder-lr-ratio`は解除後のheadに対する倍率。
凍結中のCNN LRは0で、既存AdamW状態は変更しない。いずれも明示必須。
AdamWのbetas=(0.9,0.999)、eps=1e-8と、linear warmup後のcosine scheduleをrecipeへ保存する。

X3D/CSNの共通DPT T32からmHC query T64へは、encoderの入力ch・variant・時間処理・幅・深さを
照合し、CNNの全stateだけをstrict転送する。dim・heads・FFN幅・層数・DPT幅はこの転送では
一致を要求せず、Transformerと座標headを新規初期化する。`optimizer_transfer=inherit`は
一致するencoder parameterのAdamW momentだけを継承し、新規Transformerの状態は初回更新まで空に保つ。
従来のDPT→単一queryはT32→T32と全構成の照合を維持する。
同じmHCモデルのT64→T128などは全設定（Tと明示メモリ制御を除く）と全stateを照合する。
元artifactは保存Tのまま検証し、resumeはT・recipe・ソース・optimizer・RNG・pack位置を保存どおりに復元する。
encoderのhaloとmHC span・readoutの仕様は[MDDモデル](../models/mdd/README.md#x3dcsn-encoderと4ストリームmhc座標モデル)を参照。

```bash
.venv/bin/python -m src.tasks.ball_detection.scripts.train --stage temporal \
  --architecture dpt --phase pretrain \
  --manifest /absolute/prepared/train_T32.json \
  --evaluation-manifest /absolute/prepared/evaluation_T32.json \
  --model-config /absolute/configs/model/mdd_dpt_heatmap.yaml --output /absolute/new-run \
  --updates <Upre> --input-frames <128の整数倍> --microbatch-windows <窓数> \
  --learning-rate <peak-LR> --initial-learning-rate <開始LR> --warmup-updates <更新数> --minimum-lr-ratio <比率> \
  --schedule-updates <曲線全体の更新数> --schedule-offset <段階開始位置> \
  --freeze-updates <CNN凍結更新数> --encoder-lr-ratio <解除後倍率> --optimizer-transfer fresh \
  --weight-decay <値> --gradient-clip <値> --evaluation-interval <更新数> --checkpoint-interval <更新数> \
  --seed <seed> --sigma-ratio <値> --gamma <値> --distance-px <元画像pixel> --augmentation none \
  --device cuda --precision bf16 --jpeg-decoder nvjpeg --compile-mode off --input-verification lazy
```

`frames`とmemory controlsを含むmodel YAMLを別ファイルで確定して渡す。
学習は単一deviceのT=32/64/128、CPUはFP32、CUDAはBF16を受け付け、DDPを拒否する。
native画像のresize/paddingを行わない。異なる解像度の窓は同じmicrobatchへ混ぜず、pack内でまとめる。

抽出はseed・pack出現位置に結び付いた復元抽出で、dropout等のモデルRNGと独立する。
`source_weights: null` は全packから一様に選ぶ。重みを指定するとdatasetを重み付きで選び、その中のpackを一様に選ぶ。
prefetch済みでも未更新の出現は進めず、checkpointの位置から再抽出する。
`--augmentation video --augmentation-config <全項目を宣言したYAML>`は128frame packを結合して
既存VideoAugmenterを1回適用し、その後T枚へ分割する。人工遮蔽にはobservedの内部frameが必要。
観測が端だけのpackや推定点しかないpackは教師を保持して遮蔽を適用せず、requested/eligible/appliedを監査記録する。cameraで画面外へ出たobservedはmaskとし、不在へ読み替えない。
MDDは各子窓の変換後RGBからモデル内で再計算する。

全maskの子窓もforward/backwardする。microbatchごとに有効frameの損失の**和**をbackwardし、
更新全体の教師数で勾配を割ってからclip・optimizer更新を行う。
queryは位置教師だけのsmooth-L1を使い、位置教師0件の子窓もzero-lossでforward/backwardする。
不在・未知へ座標を作らず、更新全体の位置教師数で正規化する。
最後のmicrobatchが短くてもpackのframe数は減らさない。
`train.jsonl`は毎更新、pack ID/番号/抽出位置、入力frame数、累積frame数、子窓/蓄積回数、
拡張前後のkind別教師数、拡張audit hash、lossと分子、LR、勾配norm、入力待ち・更新時間・速度、
peak allocated/reserved VRAMを保存する。速度・VRAMは当該更新の範囲で、評価/保存時間を含まない。

### 全重みfine-tuningと同run再開

fine-tuningは新しいoutputへ`--phase finetune`、目的Tのmodel configとtrain/evaluation manifest、
新しい予算を渡し、`--initial-artifact <pretrain/weights-update-NNNNNNNN.pt>`・
`--initial-artifact-sha256 <SHA-256>`・`--parent-update <固定更新数>`を追加する。
保存artifactを元のTで検証・復元し、新しいTのモデルへparameter/bufferをstrict転送する。
T64の事後学習からT128へ進める。DPT→queryだけはT32事前学習からT32の新規queryへのCNN転送とする。
抽出位置と累積更新数・入力枚数を親から継承する。
`--optimizer-transfer inherit`には親の重み専用artifactではなく、全状態checkpointを渡す。
同名の転送parameterのAdamW moment/stepを継承し、新規query部分の状態だけ新規にする。
`fresh`は明示したweights-only比較用であり、同run再開と区別する。構造の変更は拒否する。
snapshot・split・共通集合・decoderの変更は、[別データへの追加学習](#別データへの追加学習match_001)を明示しない限り拒否し、
T・frame分割・activation checkpointing以外のモデル設定を変更しない。

runは`ball_temporal_run.v2`、再開checkpointは`ball_temporal_checkpoint.v2`。
`run.json`へ解決済みrecipe・入力/コード/祖先の来歴、run内へ両manifestを保存する。
`weights-update-NNNNNNNN.pt`はheatmapが`mdd_heatmap_model.v1`、直接座標が
`mdd_temporal_coordinates.v1`の重み専用artifactで、更新数・段階・
snapshot/集合/decoder/コード/recipeの来歴を`training`へ追加する。
評価または保存の更新間隔と最終更新で重みを保持する。checkpoint選択にtestは使わない。
`--evaluation-interval 0`は、最終更新も含めて学習中のvalidationを行わない。

resumeは元outputと元の全設定を維持し、`--resume <元output/checkpoint-update-NNNNNNNN.pt>`を
指定する。初期artifact引数は渡さず、保存済み祖先を使う（祖先ファイルを開き直さない）。
`latest.json`が指す最新checkpointとhashを要求し、T・予算・manifest・recipe・コード内容・
Torch版の変更を拒否する。モデル・AdamW・schedule更新位置・Python/NumPy/Torch/CUDA RNG・
pack抽出位置を復元する。manifest内のsnapshot pathを含む入力identityも同じに保つ。
`--stop-after-update <更新数>`は元の総予算とscheduleを変えない診断停止で、途中checkpointを保存する。

各checkpointは原子的に置換してから`latest.json`を公開する。コミット済みlogの長さとhashを
checkpointへ記録し、再開時にはそのprefixを検証する。checkpoint公開前に書かれた末尾だけを
切り戻して再実行する。停止中の更新を二重に数えず、過去checkpointからの巻戻し再開を拒否する。

Python APIの`persist(output, stage)` callbackはrun初期化後、完成checkpointと`latest.json`の公開直後、
停止/完了記録後に同期して呼ぶ。例外はそのまま学習を停止させ、次の更新へ進めない。
保存先・世代名・receiptの管理は呼出側が担当し、汎用のサイズ/hash照合付き保存・復元には
[`RcloneSnapshotStore`](../../../utils/artifact_store/README.md)を使える。
callbackは学習予算・モデル・入力identityを変更せず、実験用controllerはknowledge側に置く。

### 別データへの追加学習（match_001）

`--adapt-to-other-data`を付けたfine-tuningだけが、親と異なるsnapshot・decoderを受け付ける。
`run.json`の`recipe.adaptation`に、親と今回のsnapshot・splitの件数・教師コマの一覧・decoderの版を並べて残す。
testのclipを含むmanifest、親と同じデータ・decoderでの指定は拒否する。再開時も同じ指定が必要。

match_001では、train・valの視点だけを一覧にし、#4891の30 Hz入力表のコマにある`observed`だけを教える。
入力は元の59.94 fpsのまま。画像外の点は教えない。準備時に[1点比較](../evaluation/top_point/README.md)の正解と照合する。

```bash
A="python -m src.tasks.ball_detection.scripts.adapt_to_match"
$A prepare --dataset <ball_detection/meiji> --timeline <match001-v1/inputs> --output <windows> --window-length 32
# 学習: scripts.train --stage temporal --architecture dpt --phase finetune --adapt-to-other-data ...
#       --model-config configs/temporal_models/x3d_csn_dpt_heatmap.yaml
$A summarize --run <run> --warmup 10       # 秒/更新・入力待ち・VRAM・学習損失。validationは読まない
$A export-scene --run <run> --output <pt>  # 完了したrunの最終重みを標準sceneの形式にする
```

### 共通frame評価と比較動画

```bash
.venv/bin/python -m src.tasks.ball_detection.scripts.evaluate --mode temporal \
  --artifact /absolute/run/weights-update-NNNNNNNN.pt --manifest /absolute/prepared/evaluation_T64.json \
  --split val --output /absolute/validation.json --distance-px <元画像pixel> \
  --device cuda --precision bf16 --jpeg-decoder nvjpeg --compile-mode off --input-verification lazy
```

共通の評価境界IDは`ball_detection.evaluate_temporal`。frame identityと位置指標は
`evaluation/temporal_metrics.py`を両方式で共用する。全observed GTを分母として、
元画像pixelの平均/中央値/P95・所定距離内率、source/FPS/group/自然遮蔽/区間端距離別の
支持数を出す。支持数0の率・位置誤差はnull。自然遮蔽は観測点の遮蔽申告を使い、未記録はnullにする。
queryのtestは`--split test`を指定し、`--calibration`は渡さない。
queryは存在出力を持たず、FPR/FNR・存在閾値・較正結果・混同行列を出さない。

heatmapのtestは`--split test --calibration /absolute/validation.json`を指定する。
validationの正例が0なら停止する。Meiji単独など確認済み不在が0のときは、
`calibration.mode=unavailable` と理由を保存し、位置評価だけを行う。FPR・FNRはnullとする。
同scoreを分割しない変化点探索とall-present/all-absentの端点modeを保存し、同じartifact・
validation教師集合・復号条件で較正した閾値だけをtestへ適用する。
存在判定で位置誤差の分母を減らさず、observed FNRと不在kind別/合算FPRを追加する。

評価JSONは方式別のschema、artifact/manifest/snapshot/実採点集合のhash、runtime、
主・副指標を持ち、heatmapには較正规則と混同行列も保存する。
隣接する`*.frames.jsonl`へ未知frameも含む全ownerの座標・実PTS・kind・owner offset・
左右context・MDD先頭・区間端距離を保存する。scoreはheatmapの予測だけが持つ。
実際のowner/教師/採点集合をmanifestと照合し、欠落・重複・非finite出力で停止する。

```bash
.venv/bin/python -m src.tasks.ball_detection.scripts.visualize_temporal_heatmaps \
  --evaluations /absolute/dpt-T32/validation.json /absolute/dpt-T64/validation.json \
  --clip-id <同じclip> --start <開始frame> --stop <終了frameの次> --output /absolute/comparison.mp4
```

比較動画はheatmap評価専用。共通集合・snapshot・復号条件の一致と予測file hashを照合し、既存のoverlay/panel/VideoWriterで
同じ区間を横に並べる。位置は閾値で隠さずorangeで描き、validation閾値による不在判定も表示する。
入力評価・出力動画のhashと範囲をsidecar JSONへ保存する。

Python APIの`train_temporal_model(..., update_observer=...)`は、数値計算の外で
`before_update(update)`と`metrics()`を呼べる任意の資源監視hookを持つ。既定はNoneで、
学習recipeやCLIの挙動を変更しない。admissionはCUDA同期・計測開始・sampler消費より前、
metricsは更新時間の計測後に呼び、返り値を各train.jsonl行の`resources`へ保存する。
hookの例外は伝播し、次の更新や完了markerへ進まない。
