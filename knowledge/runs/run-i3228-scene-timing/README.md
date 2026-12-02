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

7本のCPU計測と全クリップのID連結、関数プロファイル、並列性、スケジューリングは未計測。
