# 単眼全長クリップの FM・diffusion・回帰

[入力表と教師](../README.md) と [凍結特徴](../features/README.md) から1視点ずつ全長を扱う。
[実験表](../configs/experiments.json) の各行はレシピ、順序付き特徴版、学習 seed の組。
[読込時](../configuration/experiments.py) に共通設定と結合して検査し、展開形を checkpoint に残す。

| 条件 | 方式 | 時刻 | 損失 |
|---|---|---|---|
| E003 a / b | FM | logit_normal / zero_mix | grouped |
| E003 c / d / e | FM / diffusion / 回帰 | zero_mix（回帰は固定） | split＋投影 |
| E003 f | FM | zero_mix | split |
| E004 Qwen3.8-27B / 3.5-4B | FM / diffusion | zero_mix | split＋投影 |
| E005 Qwen4 LM＋画像特徴 | FM / diffusion | zero_mix | split＋投影 |

E004・E005 は c・d のレシピを固定する。E004 では Qwen4 を含む全3 backbone × 2方式で seed 43 も反復する。
共通は D=384、6 head、6層、seed 42（反復は43）、30,000更新、warmup 1,000、cosine、
最大学習率 2e−4、EMA 0.999、4,000更新ごとに val、10,000更新ごとに保存。
両 attention と FFN の出力に学習時のみ dropout 0.1。AdamW の weight decay 0.05 は線形層の重みだけに掛ける。
[従来の E002](../configs/fm_d384_l6.json) と [S3・S4](../configs/fm_smoke.json) の設定・重みも読める。
[旧設定の解釈](../configuration/flow.py) は FM、grouped、静的重み1、投影損失・dropout なし、全パラメータに decay 0.01。
E002 の32万更新は A100 の `s3time`（LSF 4680）で1更新0.078秒、計算約6.9時間、検証・保存込み約7.2時間と見積もった。

## 生成方式

[Process](../models/process.py) の s は0が雑音、1が答え。ガウス雑音 ε の FM と diffusion は同じ族で、
違いは雑音の混ぜ方、予測対象、損失の重み、サンプラーにある。x は標準化した答え。
`logit_normal` は sigmoid(N(0,1))、`zero_mix` は25%が厳密に0、75%が U(0,1)。

- FM は `x_s=(1−s)ε+s x`、目標 `x−ε` の MSE。`x̂=x_s+(1−s)v`。Euler 16歩。
- diffusion は `x_s=sin(πs/2)x+cos(πs/2)ε`、目標 x の等重み MSE。出力が x̂。
  DDIM（η=0）で各左端の x̂ から ε を求め、次の係数で混ぜ直す。16歩目は x̂ を返す。
- 回帰は s と状態入力を0に固定し、x を1回で予測する。8 seed の結果は同一。

## 共通ネットワーク

- [Scene](../models/state.py) はボール `[F,3]`、選手 `[F,4,135]`、
  静的属性 `[4,11]` の組。選手は骨盤 XYZ、全身と身体21関節の6D（回転行列の先頭2行）。
  順番・単位・カメラ側の正準化は教師と共通。β 10個と配置倍率1個は選手ごとに1トークン。
  [Transformer](../models/transformer.py) は9種類それぞれに独立した入出力線形層と学習埋め込みを持つ。
- 視覚特徴を共有線形射影し、行・列に幅の半分ずつの2D sinusoidal位置を加算。
  各層で時刻 k の5トークンだけが `k//2` 番の 14×24 特徴へ cross attention する。
  隣り合う2時刻の10クエリを束ねて鍵・値を共有する。softmax の範囲は各クエリの336点。
  奇数長で余る5クエリは出力を即座に捨てる。中心からのずれを半フレーム（1/60秒）単位の
  `60 × (k/30 − patch_center_s)` に変換し、−1、+1、末尾複製時は0を線形射影して加える。
  smoke の初期値（seed 42）で同じ状態を2時刻に入力し、各層・各物体で Q 射影後の差の
  次元方向 RMS が 1/3 以上かを検査する。線形層2段の標準初期化で差の期待二乗平均は
  4/9 になるため、その平方根 2/3 の半分を基準とした。
- 続いて全 `5F+4` トークンで双方向 self attention、幅4D の GELU FFN。
  時間 RoPE の位置は5物体で共通の経過秒。head 内のペア i の角周波数は
  `ω_i = rope_max_rad_per_s × rope_base^(−2i/d_head)`。smoke の最高周波数では
  隣の時刻と 1 rad 差になり、フレーム番号を使う標準 RoPE と同じ位相になる。
  静的4個は cross attention を通さず、恒等回転のため先頭時刻（位置0）と同じ相対位置の偏りを持つ。
  β と scale はクリップ全体で共有し、専用の埋め込みと双方向 self attention で全時刻から情報を集められるため、今回はこの偏りを許容する。
  各副層の前に `1000s` の sinusoidal 埋め込みと
  MLP から得た AdaLN の倍率とシフトを使う。CUDA では BF16 autocast と Flash / efficient SDPA を使う。
  窓分割・時刻の間引き・系列長による切り捨ては行わない。

## 教師・統計・学習と復元

[データ読込](data.py) は固定入力 manifest と [特徴ストア](../features/store.py) の
`check_example` を使い、各モデルの revision・凍結記録、入力行、frame、PTS、格子、各 SHA-256、
教師の行・重み・有効数を検査する。S3・S4・`s3time`・`time-group` は S2 の `version.json` と
`clip_057-cam0`、`clip_035-cam0` の2例を使う。この4段階では reviewed と S5 の test_only draft のどちらの教師も使える。
本番学習・評価・可視化は全220例の特徴 manifest と reviewed・test_only=false の教師が必要。test は開かない。

1. train のみでスロット別・次元別に有効値の母平均・母標準偏差（下限 1e−6）を求める。
   動的な値は有効な時刻単位、静的な値は有効時刻が1つ以上ある選手×例を1票とする。
   各スロットに統計用の観測が必要。区間外の球と補間済みの姿勢も標準化して x1 に残す。
2. [目的関数](objective.py) は各項内で次元平均後に有効な物体・時刻を重み付き平均し、項を足す。
   静的は1時刻以上有効な選手。grouped は球・選手135次元・静的、split は球・骨盤・全身向き・体21関節・静的。
   v2 の静的項は0.1倍。投影ありでは x̂ を m に戻し、球と骨盤を教師と同じ K・R・t で投影する。
   画素差を32で割った各座標の Huber（δ=1）を物体種別に平均し、2項の和を0.5倍して加える。
   3Dと同じマスク内で予測奥行きが0.1 m未満の点は除き、`excluded_{ball,pelvis}_fraction` に記録する。
   有効数0の項は0。校正は損失と評価専用で、生成の引数には含めない。
3. [runner](runner.py) は1更新1例、epoch ごとに `seed + epoch` でシャッフル。
   AdamW（勾配ノルム上限1）で固定回数更新する。1始まりの更新番号を j、
   ウォームアップ長を W とし、最初の W 更新は最大学習率の j/W 倍を使う。
   `constant` はその後一定。`cosine` は `max(1,W)` 回目の最大値から半周期で減衰し、
   最終更新に0を使う。各更新で実際に使った値を `learning_rate` に記録する。
   val は固定乱数の損失監視だけに使う。S3 では2例の固定乱数損失を開始前と最後で比べ、
   低下しなければ停止する。S3 の probe と val は常に学習中の重みで計算する。
4. `config.json`、`logs/version_0/metrics.jsonl`、`logs/version_0/checkpoints/` に保存する。
   `metrics.jsonl` には全更新を記録する。meiji-ia では45秒ごとに `stdout.log` 全体を Drive に同期するため、
   本番の標準出力には最初の10更新、val 計算時、checkpoint 保存時、最終更新の行を重複なく出す。
   S3 は標準出力にも全更新を出す。
   途中は `resume-0.ckpt` と `resume-1.ckpt` を交互に使い、最終だけ `last.ckpt` にする。
   学習中の重み、設定時の EMA、optimizer、学習率スケジューラ、更新番号、乱数状態、
   train 統計、設定、commit、Torch 版、データ・特徴の版と SHA-256 を保持する。
   再開時は保存した学習率と更新番号の整合性も検査する。保存ごとに ArtifactStore で Drive に送り、最後に `checkpoint.json`
   でファイル名と SHA-256 を公開する。再開は未完の同一条件に限り、次の更新から新しい run に保存する。
5. [推論](../inference/euler.py) の入力は学習済みモデルと保存統計、1例の特徴・時刻数・seed。
   生成後に物理単位に戻す。再開時は dropout 用の乱数状態も復元する。
   `ema_decay` が数値なら初期重みを複製し、AdamW 更新後に毎回 `EMA ← decay × EMA + (1−decay) × model`
   とする。S3 保存直前の参照生成、S4、評価、可視化にはこの EMA を使い、null のときだけ学習中の重みを使う。
   `summary.json`、`seed0.json`、`diversity.json`、`best_of_8.json` の `generation_weights` に
   `ema` または `model` を記録する。S4 は参照生成の seed 0 出力を全要素で照合する。許容差は絶対・相対とも0。
   判定は同じ実行環境に限定し、CPU と A100 の間の一致は要求しない。

## 評価表と再生

**val は設計に使った開発用の値**。最終 test は開かない。`evaluate-group` は各 run の通常の評価表に
球・骨盤の動きの誤差（有効2時刻以上の物体ごとに位置残差の時間平均を引いてから距離を平均）を加える。
[diagnostics.json](../evaluation/diagnostics.py) は同じ split・視点でソート順の次クリップに特徴を差し替え、
時間パッチを先頭から必要数だけ循環して val 44例の seed 0 を再評価する。対応は `pairs` に保存する。
`s0` は train のソート順4本ごとと val 全11本の各 i 番目で cam(i mod 4) を選ぶ。
正しい映像・差し替え・train 平均で、初期状態から1回で復元した x̂ の教師スロット別標準化 MSE を比較する。
[paired.json](../evaluation/compare.py) は run 間および対照との差（左−右）を11クリップ単位で集計。
同じ11組を復元抽出し、1万回の平均差の2.5・97.5百分位を示す（seed 42）。欠測のある対の区間は null。

[評価器](../evaluation/metrics.py) では、単眼クリップごと・生成ごとに、各チームの2通りを比較する。
有効な骨盤距離の総和が小さい順序を全長で固定し、同値は元の順番。
[集計](../evaluation/report.py) はまず各クリップ×視点で計算し、クリップ内の視点平均、
val 11クリップの単純平均の順に行う。p90・最高速度も例別の値を同じ順で平均する。
該当なしは null とし、各指標の有効視点数・クリップ数を併記する。

- `seed0.json` が主報告。`ball_m` は `ball_weight=1` の全時刻での3D距離。
  `pelvis_m` と `mpjpe_mm` は `player_smpl_valid` の時刻×選手で集計する。
  [順運動学](../evaluation/body.py) は GVHMR の SMPL-X に各自の β を与え、正準全身向きと
  親相対回転で22関節を構成する。骨盤を引き配置 scale を掛け、同じ時刻・選手で22距離を平均する。
  全身向きは保つ。3主指標の p90、向きの相対回転角（度）も記録する。
- COCO17 は SMPL-X→SMPL と pelvis・COCO17 回帰を合成し、寄与する頂点にだけスキニングを施す。
  SMPL joint 0 を引いて回帰し、scale と骨盤位置を反映する。`player_kp_3d` と有効な
  SMPL・可視関節の共通部分で絶対 MPJPE（mm）、反射なしの相似整列後の PA-MPJPE（mm）を測る。
  PA は各時刻・選手で非共線の3点以上が必要。各有効率と、球・骨盤・22関節・COCO17 の
  予測と教師を同じ入力カメラで投影した画素距離（768×448、双方が正深度）と正深度率を出す。
- ID 入れ替わりは両者有効な時刻での瞬間的な最小距離対応の反転を選手単位で数える。
  同値は飛ばし、ペアの反転1回で2 ID を数える。球速は両端が有効な隣接時刻の距離×30で、
  最高値と 70 m/s 超の割合を記録する。長さ（10秒未満、10秒以上20秒未満、20秒以上）、
  カメラ、選手指標はさらに `body_camera_matches` でも分ける。
- `constant.json` は保存した train 平均を各時刻に繰り返した値を同じ評価器で測る。
  `diversity.json` は seed 0〜7 の各スコア、主指標の seed 間母標準偏差と例別母標準偏差の集計。
  `best_of_8.json` は教師を使い例ごと・主指標ごとに選ぶ最小値と選択 seed。主報告には含めない。
- `predictions/<clip>-<camera>.npz` は対応付け前の seed 0 の物理量で、教師と同名の6列。
  `ranking.json` は主指標ごとに大きい順。上位と下位を選んで [再生](../visualization/replay.py) する。
  `input.mp4` は B と同じ PTS で復号した入力に再投影、`court.mp4` は同時刻の上面・側面図。
  水色は教師、橙色は seed 0。教師が有効な球と選手の骨盤・関節、固定対応後の番号を30 fps で示す。

## 計算量と I/O の見積もり

直接射影のパラメータ数は `2D² + 3247D + 587 + L(22D² + 19D)`。
特徴次元 C では `2048D` を直接射影で `CD`、低ランクで `r(C+D)` に置換する。smoke は **1,174,731**、
Qwen4 LM の `D=384, L=6` は **21,050,315**。
`T=ceil(F/2), M=336T, Q=10T, N=5F+4` とし、積和を2 FLOP と数える。
主な順伝播は視覚射影 `A=2CMD` と各層の
`B=4(M+Q)D²+4×336QD+24ND²+4N²D`。
特徴へ逆伝播しない直接射影の学習1更新を `2A+3LB` と近似する。
入出力・時間変調・活性化・softmax・optimizer・カーネル固有の再計算は含めない。

| F | N | smoke の1更新 | BF16 特徴 | BF16 射影後 |
|---:|---:|---:|---:|---:|
| 143 | 719 | 39.2 GFLOP | 94.5 MiB | 5.9 MiB |
| 318 | 1,594 | 90.9 GFLOP | 208.7 MiB | 13.0 MiB |
| 1,056 | 5,284 | 361.6 GFLOP | 693 MiB | 43.3 MiB |

smoke の最長時に学習パラメータ・勾配・AdamW の FP32 状態で約18 MiB。EMA は学習パラメータ数を変えず、
FP32 重みの複製に約4.5 MiB を使う。特徴、射影、全層の K/V を加え約932 MiB。
逆伝播の作業域に射影4個分、層ごとに FP32 `N×D` を40個分と仮定すると約1.28 GiB。
CUDA context、allocator の予約、SDPA 実装の差を除く概算。上限は S3 の allocated / reserved と LSF で確認する。

[各特徴版](features.py) は同一入力行、frame・PTS・パッチ中心、14×24格子、manifest と実テンソルの次元、
backbone・revision・SHA-256 を照合する。全件は BF16 の mmap のまま保ち、1例ずつ転送し GPU 上で連結する。

| 特徴 | C | train / val（GiB） |
|---|---:|---:|
| Qwen4 LM | 2048 | 35.96 / 11.69 |
| 3.5-4B | 2560 | 44.94 / 14.62 |
| 3.8-27B | 5120 | 89.89 / 29.24 |
| Qwen4 LM＋merger 前の2×2 | 6656 | 116.85 / 38.01 |

5120次元の全件キャッシュには約119 GiB。実効0.5〜1.5 GiB/sなら初回走査は約79〜238秒、
キャッシュなしの train 1周は約60〜180秒。ホスト→GPU が12〜24 GiB/sなら転送は1周約3.7〜7.5秒。
各プロセスは初回に独立に検証する。同一版をまとめると OS のページキャッシュを共有できる。
異なる版を同時に回すと容量を超えうるため、版別に計時して投入する。学習・評価グループはホスト192 GiBを申告する。

## CPU 検査

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
.venv/bin/python -m pytest tests/unit/tasks/mono_scene_fm \
  tests/integration/tasks/mono_scene_fm \
  -q -p no:cacheprovider -n 0
```

本番設定の読込とパラメータ数、合成データで計時・予測、時間位置・注意範囲、勾配、損失、固定対応と評価、実ファイルの読込、途中再開、
再生成、動画の復号を検査する。小さい合成メッシュに実際の GVHMR 順運動学・スキニングを使う。

## meiji-ia での段階実行

リードは [特徴側の手順](../features/README.md#meiji-ia-での実行) と同じ
`/hpc_share/$USER/qwen4-4891` の環境と、統合済み commit の checkout を使う。
[排他ジョブの手順](../../../../.agents/skills/tennis-meiji-ia/references/jobs.md) に従い、
各投入直前に GPU の利用者と残予算を確認する。A100 80 GB 1枚、同時1本、
特徴側等を含めて計40 GPU時間、2027-01-04 まで。`plan` はコマンド表示だけを行う。
`submit` は共通ランナーの gpu 排他指定、1 CPU、空き待ち15分で投入する。

| サーバー上の場所 | 用途 |
|---|---|
| `/hpc_share/$USER/data/4891-match001-v1/` | B と同じ入力表・動画 |
| `/var/tmp/$USER/mono_scene_fm_features/<特徴版>/` | S2 の2例または all の全件 |
| `/hpc_share/$USER/data/mono_scene_fm/<教師版>/teacher/` | `manifest.json` と NPZ。入力と同様に版別に転送し照合する |
| `/hpc_share/$USER/ckpt/body_models/smplx/SMPLX_NEUTRAL.npz` と `/hpc_share/$USER/ckpt/body_models/gvhmr/` | 評価・動画用。許諾済みの [SMPL 資産](../../../submodules/README.md#smpl補助資産の取得) を用意する |

特徴は抽出ホストのローカルディスクにあり、30 日間アクセスがないと削除されることがある。
全例確定後に [Drive への回収と照合](../features/README.md#特徴を回収する) を済ませ、同じホストで本番学習に進む。

### E003〜E005

`plan` で確認し、投入時だけ `submit` に替える。`time-group` は同じ実験の1・2・3プロセスを
順に計測する（上限15分）。S2 の短・長を交互に各20回、先頭各2回後に同期する。重みは保存しない。
サーバーの `runs/<run-id>/result-files/summary.json` で `results` の実測総更新数/秒、
`predicted_train_updates_per_second` と1本比 `speedup`、メモリを見て総時間が縮む場合だけ並列数を増やす。
`train-group` は上限600分、`evaluate-group` は240分。各1ジョブ内で同時1〜3本を指定する。

```bash
entry=src/tasks/mono_scene_fm/scripts/meiji/submit_fm.sh
teacher=match001-v1
bash "$entry" plan time-group "$teacher" 3 e003c
bash "$entry" plan train-group "$teacher" 1 e003a e003b e003c e003d e003e e003f
bash "$entry" plan train-group "$teacher" 1 "e003b@$interrupted_run"
bash "$entry" plan evaluate-group "$teacher" 1 "e003a@$train_run" "e003b@$resumed_run"
.venv/bin/python -m src.tasks.mono_scene_fm.evaluation.compare paired.json "$eval_a/e003a" "$eval_b/e003b"
```

[グループ実行](../scripts/group.py) は `outputs/mono_scene_fm/{train,evaluate}/fm-<stage>/<run-id>/<実験名>/`
に独立して保存する。失敗しても後続を続行し、`group.json` に終了コードを残し、全体は失敗にする。
再開時は未完の実験に旧グループ ID を付ける。同じ commit・設定・データで新しい run に続ける。
評価時は実験ごとに最終重みを持つ学習 run ID を付ける。別ジョブ間の比較には回収済みの各実験ディレクトリを使う。

E005 の前に `bash "$entry" plan probe configured "$teacher" e005-fm` を使う。
[線形プローブ](../evaluation/probe.py) はソート順の train 11本ごと・val 3本ごと（各4クリップ×4視点）で、
球・骨盤のパッチ分類を LM と画像特徴で別々に調べる。画像版は全件確定前でも対象32例を SHA 照合して使える。
train の12パッチごとに正例と背景を等重みでリッジ回帰し、val の6パッチごとに特徴・位置頻度・併用の
AUC と top4 を `summary.json` に保存する。座標はパッチの先頭フレームで決める。

### E002 と S3・S4

S3 で2例の損失・時間・メモリを確認し、S4 で再読込後の最大絶対差を調べる。
各段階の終了状態 `completed` と `summary.json` を確認し、S3 と本番学習の run ID をそれぞれ
`s3_run`、`train_run` に設定する。評価・可視化は同じ最終重みを使い、`hard` と `easy` は
`ranking.json` の `<clip>-<camera>` から選ぶ。

```bash
features=m001-qwen4-v1
config=fm_d384_l6
bash "$entry" plan s3 "$features" "$teacher" fm_smoke
bash "$entry" plan s4 "$features" "$teacher" fm_smoke "$s3_run"
bash "$entry" plan s3time "$features" "$teacher" "$config"
bash "$entry" plan train "$features" "$teacher" "$config"
bash "$entry" plan evaluate "$features" "$teacher" "$config" "$train_run"
bash "$entry" plan visualize "$features" "$teacher" "$config" "$train_run" "$hard" "$easy"
.venv/bin/python scripts/meiji_ia.py status --via auto --run-id "$run"
```

[s3time](timing.py) は上限30分。短・長の2例を各20回交互に更新し、先頭各2回を除く。
本番の更新総数を使わず、計時用スケジューラの終点を `max(40, warmup_updates + 1)` にする。
特徴転送から EMA 更新・GPU 同期までを計測し、重み保存・再開・検証・成果物の Drive 転送は行わない。
サーバーの `runs/<run-id>/result-files/summary.json` の `result` に例別の中央値・平均秒、メモリのピーク、
2例の平均を通る直線 `a + b × F` と入力 manifest の train 176例による1周・1更新の予測秒、
`updates_in_8h = floor(28800 / predicted_update_seconds)` を保存する。初回読込・検証・保存の時間は別途見込む。

S3・S4・学習・評価・可視化の LSF 時間上限は順に30、20、600、90、45分。
運用記録は `operations/meiji-ia/mono-fm-4891/<run-id>/`、計時以外の成果物は
`outputs/mono_scene_fm/<用途>/fm-<段階>/<run-id>/` に保存する。
用途は S3・学習が `train`、S4・評価が `evaluate`、可視化が `visualize`。
[復旧](../../../../.agents/skills/tennis-meiji-ia/references/recovery.md) では
旧ジョブの終端と最後の正常な `checkpoint.json` を確認し、同一 commit・設定・データの
`s3` または `train` の引数末尾に旧 run ID を加える。`--resume-of` 付きの新規 attempt で
Drive から取得した checkpoint の SHA-256 を検査し、保存時の更新番号から続ける。
