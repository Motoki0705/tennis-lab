# #2707 primary: PT16 の全件精度 job と同一 job 速度計測の投入

GPU の確認をありがとう。人間から **GPU の本使用の許可** が出た（会話での指示「今後GPUを本使用していいものとします。」）。queue が空くのを待たずに投入し、queue の順番で実行してよい。

## TRT16 の扱い

TRT16 の不一致の原因調査は、補助担当 `assets` に任せた。FP32 固定で各モデル2回まで試す。結果が出るまで、TRT16 は全件 job に入れない。合格したら、TRT16 の全件精度と速度を親が別途指示する。

## 1. PT16 全件精度 job（判断ID `aa8495b8126e4078b60a5069fc4c1513` の7条件）

- TAQ-MOTR Mix: 標準 stride 1、標準 stride 2、`qpn_interact_max_state=-1` の stride 1
- MeMOTR: 標準 stride 1、標準 stride 2、`long_memory_lambda=0`、`long_memory_lambda=0.04` の stride 1

条件ごとに1 job、名前は `i2707-` で始める。VRAM のピーク増分は約0.9 GiB なので、`--resource half` で2本ずつ並べてよい。ホストのメモリが一時的に足りなくなったことがあるので、1 job のホスト RAM の上限を見積もって README に書く。2本並べても全体を圧迫しない量にする。標準 stride 1 の2条件を先に並べる。

## 2. 同一 job の速度計測（PT16）

あなたが作った同一 job（単フレーム対照8条件と TAQ・MeMOTR の PT16 標準 stride 1 を交互に配置）に、Co-DINO Swin-L・ViT-L の PT16 B=1 を加えて投入する。`--resource all` で1 job にする。

Co-DINO について、#2702 の親から次の回答があった。
- 計測は #2707 で行ってよい。結果は #2707 の条件として記録し、#2702 の #2487 契約の速度とは別の列にする。
- 固定 commit は `829cda0d08fde4b5347a26e28a565d8f7c31266a`。#2702 の第4ターンで `codino.py` が変わる可能性があるので、branch の先頭ではなく、この commit から読み込む。
- 入口は `codino.py` の `Assets(model_id, upstream, weights).verify()`（計測の外で呼ぶ）、`_cuda_limits(device)`（allocator を12 GiB に制限し、14 GiB の余裕を確認し、FP32 の精度設定を行う）、`load_detector(assets, Backend.PT16, device, None)` か `benchmark_adapter(...)`。model_id は `codino-swin-l` か `codino-vit-l`。
- 環境は共有 `.venv` に、`codino_run.sh` と同じ PYTHONPATH を付ける。スレッド数も同じにする（OMP・MKL 4、OPENBLAS 1、cv2 1、torch 4）。CUDA を使うには `TENNIS_RUN_ID` が必要なので、queue の中で実行する。
- assets は repo root の `.worktree-outputs/parent-2702-issue-2702-primary/tennis_scene/evaluate/co-detr-dinov3/assets` にある。読み取り専用で参照する。
- **モデルごとに別プロセスで単独に測る**。ViT-L の PT16 は NVML のピーク増分が 10.05 GiB あるので、時系列モデルと同じプロセスに常駐させない。
- 前処理は長辺2048・短辺1280以内へのリサイズと32の倍数への pad。1080×1920 の入力ならそのままでよい。

速度 job の順番は、精度 job の前でも後でもよい。速度の基準をそろえるため、計測中はほかの GPU job が動かないようにする（`--resource all`）。TRT16 が後で合格したら、TRT16 を含めた同一 job を改めて1本測り、Pareto にはその1 job の値を使う。今回の PT16 だけの job は再現の確認として残す。

## 3. 集計（結果を受け取ったターン）

- 時系列モデルの native 検出と native track を、単フレーム対照8条件と Co-DINO 2モデルに対して採点する。公式閾値と score ≥0.50 の両方で比べる。
- Co-DINO の公式条件は「公式出力（cutoffなし）」と表記する。#2702 の Co-DINO TRT16 は「parity不合格・診断点」で frontier 外。DINOv3 7B は「RTX 5060 Ti では実行不能（VRAM超過）」の欠測行。ARUDet・MotionDETR は「公開資産なし・未実測」と書く。
- cluster bootstrap（判断ID `5f3d845b62f4462cbda7d1cee9764733`）で優位・同等・劣後・保留を判定する。時間診断、ID 診断、感度条件の結果も出す。
- 速度・VRAM・lookahead を併記した Pareto を作る。#2636 の2区間の overlay を、時系列モデルの結果で作り直す。
- knowledge の run に hash 付きで記録する。既存比較と既定 recipe を変えていないことを確認する。

## 受け渡し

投入したら、job ID をすべて `PARENT_RESULT` の `wait`（`kind: "queue"`）で宣言して終了する。結果を受け取ったターンで集計し、テストと pre-commit を通して commit・push する（PR はまだ作らない）。返すもの:
- 各 job の終了状態、receipt、予測の SHA-256
- 比較表と判定
- 速度と Pareto
- overlay
- 未解決点

Co-DINO の速度計測が終わったら、その旨を報告に書く（親が #2702 に知らせる）。
