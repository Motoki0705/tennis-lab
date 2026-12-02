# 明治4カメラのCPU処理時間とGPU時間の概算

対象は `meiji_4cam/video_000` の7本、5,376フレーム。計測対象の main は `d396f0a9f4d2da158f4450a0c2c4f13fbbf44a5c`。人物モデル、共有コート、driftはi2363の条件に従う。現行mainの選手のみの手順に合わせ、イベント入口の設定は `event_detection.method=rule` とした。 [#3228](https://github.com/Motoki0705/tennis-lab/issues/3228) · [固定条件](condition.json) · [i2363の条件](../run-i2363-trt-player-video/condition.json)

## 保存済み入力

i2363の選手のみの出力は、外部ボールと多視点シーンの採用より前の世代を指す。現在の `scene.json` から多視点採用と外部ボール取込の順に来歴を照合し、保存済みの選手のみのindexを開く。多視点段にはバージョンを固定したボール由来のコート向き、i2444の3D候補、#3113のT2追跡とGVHMR結果を読む。身体配置は `max_nfev=800`、`orientation_mode=correction_yaw`、`solver_method=whole`。SMPLの幾何計算は #3113のCPU配置と同じデバイス設定を使う。 [#3113のビルダー](https://github.com/Motoki0705/tennis-lab/pull/3156)

`I2363` は i2363 の各runを持つディレクトリ、`I2444_CANDIDATES` は i2444 の `refine/timing/meiji4`、`V6_WORK` は #3113 の `meiji-v6-full`、`GVHMR_MEASUREMENTS` は #2355 の `campaign-additive-finite-1/measurements`。生の記録とCPU再実行の出力は作業worktreeの `outputs/i3228-cpu/` に置く。

```bash
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH=.
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
bundle=knowledge/runs/run-i3228-scene-timing
.venv/bin/python -B "$bundle/run.py" --i2363 "$I2363" --v6-work "$V6_WORK" \
    --output outputs/i3228-cpu/inventory inventory
.venv/bin/python -B "$bundle/gpu.py" --i2363 "$I2363" --v6-work "$V6_WORK" \
    --gvhmr-measurements "$GVHMR_MEASUREMENTS" --output outputs/i3228-cpu/gpu-estimates.json
```

## GPU時間の概算

DINOはカメラ数とフレーム数、ViTPoseは保存済み検出行数と反転前後のcrop数、CLIP-ReIDは有効な外観cropと対応付けで再推論したcrop、HMR2・GVHMRは保存済みの系列から作業量を求めた。画像モデルのカーネル時間と同期付き中央値は、固定バッチの件数で按分した。GVHMRでは同じ長さの系列を最大4本ずつまとめ、#2355の145・177フレームの同期時刻と既存のNsight SQLiteを参照した。範囲外の系列長には線形と二次のスケールによる感度幅を付けた。 [#2336の画像モデル](../run-i2336-vision-batch-sweep/metrics.json) · [#2335のCLIP-ReID](../run-i2335-trt-batch-sweep/metrics.json) · [#2355のGVHMR](../run-i2355-gvhmr-pred-cam-clamp/records/campaign-additive-finite-1.json)

転送量は実装の転送箇所とdtypeから計算した。たとえばViTPoseは反転前のcropをH2D、反転平均後のFP32 heatmapをD2Hする。転送時間は帯域8〜24 GB/sとした場合の感度で、転送開始の固定コストと同期待ちを含まない。同期付き代表クリップでは実際のbatch shapeで作業量を揃え、inference・transfer spanを引用した。spanにはホスト側処理と計時用の同期が入るため、カーネル時間や転送時間と同じ量として扱えない。 [i2363の代表検証](../run-i2363-trt-player-video/qualification-v2.json)

選手のみの標準経路7本では、カーネル時間の合計は約2,759秒、同期付き中央値での概算は約2,835秒、転送の帯域感度は19〜57秒だった。同期付き `clip_037` の実batchに揃えた比較で、画像4モデルの同期付き中央値とinference spanの差は−22.4〜+1.5%。GVHMRは1バッチの比較で2.19 msと211.58 msだった。GVHMRのspan差は大きく、同じ範囲で解釈できるGPU時間の追加の誤差幅は求められない。 [クリップ・モデル別の作業量、転送量と照合](gpu-estimates.json)

隠蔽の判定にはカーネル時間を使う。比較用の感度では、同期付き代表クリップのinferenceとtransfer spanの合計を、モデルごとの同期付き中央値の作業量比で各クリップへ配分する。標準経路7本の感度は約3,030秒。ホスト側の同期を含む条件であり、実カーネル時間の推定とは区別する。

## CPU再実行

CPUノードは各stageが参照した保存済み入力を使い、現行componentとassemblerを呼ぶ。入力の読込み・組立、計算、保存と再読込み、シーンexportを個別に計時する。1スレッドのCPU時間とプロセス全体のCPU時間を記録し、RSSは計時前後とプロセス生存期間のピークを記録する。GPUモデルの宣言はアーカイブのTensorRTファイルと照合する。CPUの再実行でGPUモデルのロードを要求すると明示的に停止する。

選手のみ経路の `player_association` は `reuse_clip_embeddings=false` でcropを再抽出する。CPU計測ではこのノードのCLIP-ReIDにだけ同じチェックポイントのPyTorch CPU FP32・B=16を指定する。保存済みのTRT FP16と対応結果を比較し、差し替えたCLIP forwardのspanを計算全体からwall・主スレッドCPU・プロセスCPUごとに差し引く。decode・cropなどのspan、CPUモデル初期化、特徴値の違いによる対応の差分も記録する。1クリップの上限は30分、全7クリップの実行枠は合計約1時間。

入力照合では7本の選手のみのindexと、T2が参照する候補、#3113の身体成果物を確認した。短い再生では `clip_027` の元フレーム80〜95の三角測量がwall 3.217秒、主スレッドCPU 3.116秒で、座標、有効mask、棄却理由、inlier、再投影誤差の5配列がi2363とバイト一致した。235フレームの試行は短時間試験の55秒上限で停止した。概算と入力照合、16フレームの試行を通じてCUDAの初期化はなく、共有GPU queueへの投入は0件。

```bash
tl parent-local-jobs start --name i3228-cpu-nodes -- \
    bash "$bundle/measure-nodes.sh" "$I2363" "$V6_WORK" "$I2444_CANDIDATES" \
    "$V5" outputs/i3228-cpu/measurements-v1
```

`V5` は明治4カメラの既存の `multiview-v5`。選手ID連結は全69本を対象として、#3113のT2と注釈の参照を照合する。ローカルjob内の各計測は順番に実行し、終了値と時間を `stages.tsv` に保存する。

再投入した local job `20261202T031109Z_6b66ea0cdc9d_i3228-cpu-nodes` は4段とも終了値0だった。三角測量は7本で845.09秒、`clip_035` で328.79秒。全7本で保存済みの5配列と一致した。人物対応付けのCLIP forwardを除いたwallは合計149.72秒で、保存済みの選手IDと7本すべてで一致した。多視点の候補・T2・prepareは全7本で保存済み配列と一致した。S1のCPU配置と、それを入力にした多視点シーンでは配列差を記録した。標準経路のシーンexportは7本で91.42秒。ID連結は全69本を読み、記述子の準備と連結にwall 85.80秒、主スレッドCPU 55.53秒を要した。4段の出力と環境は `outputs/i3228-cpu/measurements-v1` にある。

## モデル前後、永続化、並列性

`host.py` は実動画と保存済み検出・身体ビューを使い、本番のbatch adapterを通す。GPU forwardは保存された形状の合成出力を返す。DINOは保存済みの検出行数で絞り込みと整列を動かす。重複boxの統合は本番設定で無効。ViTPoseは反転平均後のheatmapをCPUでデコードする。DINOのbox演算、ViTPoseの反転演算、CLIPの画素・特徴正規化、HMR2のdevice上の処理はCPUでの参考計時に使う。バッチ境界にはカメラごとの端数が入る。計時は同じnode内のdecode、crop、stack、CPUでの出力の受け取りと散布に分ける。

`persist.py` は7本に絞ったi2363の進捗JSONを使い、ノード開始・終了の原子的な書込を測る。さらに当時のscene indexと必要な成果物を作業出力にコピーし、現行の `publish_annotation` でシーン参照検証、配列検査、入力の再ハッシュ、マーカー書込を測る。マーカーの計時にはコピー時間を含めない。`py-spy 0.4.4` は共有環境から独立したvenvへ導入し、49 Hzでnative stackを保存する。

`scale.py` は三角測量を8個の32フレーム区間、標準経路のS1を短い4本の各2回で測る。三角測量はスレッドとプロセス、S1はプロセスで1・2・4・8並列を比べる。並列数ごとに処理する入力を固定し、配列ごとのSHA-256、ワーカーのRSS、起動やシリアライズを含む経過時間も記録する。この計測では各ワーカーのOMP・MKL・OpenBLAS・Torch・OpenCVの上限を1にする。

初回の `20261202T042150Z_bfcca1541aab_i3228-host-profile` では、batch dispatch spanの属性不足でモデル前後の記録書込が失敗した。保存計測と標準・多視点・公開のnativeプロファイルは完了した。モデル前後の再実行は `host-only` を指定し、`host-v2` に記録する。

`20261202T042156Z_0567d17ccaec_i3228-cpu-scale` の並列計測は終了値0。三角測量のプロセス1・2・4・8並列は42.31・24.34・15.80・13.46秒。S1は114.41・55.61・39.64・35.79秒。三角測量のスレッド並列は1スレッドより遅く、8スレッドで154.12秒だった。並列数を変えた全条件で配列のSHA-256が一致し、8プロセスの各ピークRSSの和は三角測量7.33 GiB、S1 10.42 GiBだった。計測値は `outputs/i3228-cpu/scale-v1` にある。

```bash
tl parent-local-jobs start --name i3228-host-profile --cpu-slots 4 --memory-mib 9216 -- \
    bash "$bundle/measure-host.sh" "$I2363" "$V6_WORK" "$I2444_CANDIDATES" \
    outputs/i3228-cpu/measurements-v1 "$PY_SPY" outputs/i3228-cpu/host-v1
tl parent-local-jobs start --name i3228-cpu-scale --cpu-slots 8 --memory-mib 18432 -- \
    env CUDA_VISIBLE_DEVICES= PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    .venv/bin/python -B "$bundle/scale.py" --i2363 "$I2363" --output outputs/i3228-cpu/scale-v1
tl parent-local-jobs start --name i3228-host-replay --cpu-slots 4 --memory-mib 9216 -- \
    bash "$bundle/measure-host.sh" "$I2363" "$V6_WORK" "$I2444_CANDIDATES" \
    outputs/i3228-cpu/measurements-v1 "$PY_SPY" outputs/i3228-cpu/host-v2 host-only
```

再計測 `20261202T143853Z_2fb87341f794_i3228-host-replay` は終了値0。7本の全98ノードのモデル前後記録と `host.raw`（8,426サンプル、採取エラー0）を `host-v2` に保存した。`host-v1` からは7本の公開・進捗の生データ、標準・多視点・公開の3本のnative profileを使う。

## 集計と模擬の再現

計測は `condition.json` のmainと同じ `src`・`third_party`・`uv.lock` で実行する。新しいcheckoutで再実行するときは、測定版のsourceとこのrun bundleを用意する。作業量とGPU時間の既存記録は `gpu-estimates.json` に収めた。短い試験では `clip_027` の16フレームのヤコビアン比較と、同じclipの1 cameraの資産再利用を測った。

```bash
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH=.
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
bundle=knowledge/runs/run-i3228-scene-timing
.venv/bin/python -B "$bundle/probe.py" --i2363 "$I2363" \
    --output outputs/i3228-cpu/probes/triangulation.json triangulation
.venv/bin/python -B "$bundle/probe.py" --i2363 "$I2363" \
    --output outputs/i3228-cpu/probes/selection.json selection
.venv/bin/python -B "$bundle/analyze.py" --input outputs/i3228-cpu \
    --probes outputs/i3228-cpu/probes --output outputs/i3228-cpu/analysis-final
```

生のCPU計時・進捗・native profileはworktreeのoutputsに置く。jobのログは上記の各local job IDから参照できる。集計では完了JSON、CUDA状態、clipの集合、モデル別の件数を検証する。 [レポートと順位表](report.md) · [CPU実測と短い追加試験](cpu-results.json) · [関数の集計](profiles.json) · [模擬](schedule-results.json)
