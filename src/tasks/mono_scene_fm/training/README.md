# 単眼クリップ全長の Conditional Flow Matching

[入力表と教師](../README.md) と [凍結特徴](../features/README.md) から、1視点ずつ全長を扱う。
[設定の検証](../configuration/flow.py) では全項目を必須とする。
[fm_smoke.json](../configs/fm_smoke.json) は S3・S4 専用。
[fm_d384_l6.json](../configs/fm_d384_l6.json) は本番設定で、`s3time` でも使う。

| 設定 | smoke | 本番 | 意味 |
|---|---|---|---|
| `purpose` | `smoke` | `production` | 設定の用途 |
| `width`, `heads`, `layers` | 128, 4, 2 | 384, 6, 6 | 幅 D は4の倍数、head 幅は偶数。層数 L |
| `rope_max_rad_per_s`, `rope_base` | 30, 10000 | 30, 10000 | 時間 RoPE の最高角周波数（正、rad/s）と底（1より大） |
| `steps` | 4 | 16 | Euler の K |
| `tau` | `uniform` | `logit_normal` | U[0,1) または sigmoid(N(0,1)) |
| `projection`, `projection_rank` | `linear`, null | `linear`, null | 2048→D。`factorized` は正の rank r で 2048→r→D、バイアスは最後だけ |
| `updates` | 32 | 320000 | 固定更新回数 |
| `learning_rate` | 0.0003 | 0.0002 | 最大学習率 |
| `warmup_updates`, `schedule` | 4, `constant` | 1000, `cosine` | 線形ウォームアップの更新数（0で無効）と以降の減衰方式 |
| `ema_decay` | 0.9 | 0.999 | EMA の減衰率（0以上1未満）。明示的な null で無効 |
| `checkpoint_every`, `validate_every` | 16, 16 | 10000, 4000 | 保存・損失監視の更新間隔。最終更新でも実施 |

本番は A100 の `s3time`（LSF 4680、commit `d02b4efb8`）を基に32万更新に固定した。
train 176例の予測平均は1更新あたり0.078秒で、計算に約6.9時間、検証・保存を含めて約7.2時間を見込む。
所要時間が見積もりより35%延びても約583分で、上限600分に収まる。
`train` は設定読込時に `cosine` で `updates <= max(1, warmup_updates)` を拒否する。

## 状態と速度場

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
  各副層の前に `1000τ` の sinusoidal 埋め込みと
  MLP から得た AdaLN の倍率とシフトを使う。CUDA では BF16 autocast と Flash / efficient SDPA を使う。
  窓分割・時刻の間引き・系列長による切り捨ては行わない。

## 教師・統計・学習と復元

[データ読込](data.py) は固定入力 manifest と [特徴ストア](../features/store.py) の
`check_example` を使い、Qwen4 の revision・凍結記録、入力行、frame、PTS、格子、各 SHA-256、
教師の行・重み・有効数を検査する。S3・S4・`s3time` は S2 の `version.json` と
`clip_057-cam0`、`clip_035-cam0` の2例を使う。この3段階では reviewed と S5 の test_only draft のどちらの教師も使える。
本番学習・評価・可視化は全220例の特徴 manifest と reviewed・test_only=false の教師が必要。test は開かない。

1. train のみでスロット別・次元別に有効値の母平均・母標準偏差（下限 1e−6）を求める。
   動的な値は有効な時刻単位、静的な値は有効時刻が1つ以上ある選手×例を1票とする。
   各スロットに統計用の観測が必要。区間外の球と補間済みの姿勢も標準化して x1 に残す。
2. [目的関数](objective.py) は独立な標準正規 x0 と例ごとの τ を引き、`xτ = x0 + τ(x1−x0)`
   から速度 `x1−x0` を回帰する。ボール3、選手135、静的11の各次元内で二乗誤差を平均し、
   これをそれぞれ `ball_weight`、`player_weight`、`max_k player_weight` で加重して
   時刻・物体をまとめて平均する。重みの総和が0ならその項は0。3項を等係数で加算し、
   `ball`、`players`、`static`、`total` を別々に記録する。
3. [runner](runner.py) は seed 42、1更新1例、epoch ごとに `42 + epoch` でシャッフル。
   AdamW（weight decay 0.01、勾配ノルム上限1）で固定回数更新する。1始まりの更新番号を j、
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
   初期ノイズから `τ=i/K` で速度の 1/K を加える操作を i=0,…,K−1 で反復し、物理単位に戻す。
   `ema_decay` が数値なら初期重みを複製し、AdamW 更新後に毎回 `EMA ← decay × EMA + (1−decay) × model`
   とする。S3 保存直前の参照生成、S4、評価、可視化にはこの EMA を使い、null のときだけ学習中の重みを使う。
   `summary.json`、`seed0.json`、`diversity.json`、`best_of_8.json` の `generation_weights` に
   `ema` または `model` を記録する。S4 は参照生成の seed 0 出力を全要素で照合する。許容差は絶対・相対とも0。
   判定は同じ実行環境に限定し、CPU と A100 の間の一致は要求しない。

## 評価表と再生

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
低ランク射影では `2048D` を `r(2048+D)` に置換する。smoke は **1,174,731**、
本番の `D=384, L=6` は **21,050,315**。
`T=ceil(F/2), M=336T, Q=10T, N=5F+4` とし、積和を2 FLOP と数える。
主な順伝播は視覚射影 `A=2×2048MD` と各層の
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

入力 manifest から BF16 本体は train 35.96 GiB、val 11.69 GiB。ホストは96 GiB を申告し、
起動時に全対象を一度 SHA 検査、safetensors の mmap を維持し OS ページキャッシュを再利用する。
ワーカー複製・全件の pin・別の先読みコピーは使わない。GPU に送るのは1例ずつ。評価で同じ例の8 seed は特徴転送と視覚射影を1回にまとめる。
実効 0.5〜1.5 GiB/s を仮定すると初回全件走査は約32〜95秒、キャッシュがない train 1 epoch は
約24〜72秒、val 1巡は約8〜23秒。キャッシュ常駐時は追加ディスク読出しがほぼなく、
ホスト→GPU を 12〜24 GiB/s と仮定すると train 1巡で約1.5〜3秒。
ファイル操作・待ち時間は別途。実測は `summary.json` の `data_seconds` と
`metrics.jsonl` の例別更新秒（転送と同期込み、val・保存を除く）で見直す。

## CPU 検査

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
.venv/bin/python -m pytest tests/unit/tasks/mono_scene_fm/test_fm.py \
  tests/integration/tasks/mono_scene_fm/test_fm_lifecycle.py \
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

投入前に `entry`、`features`、`teacher` を設定する。以下は計画表示の例。
各行で内容を確認し、実行する段階だけ `plan` を `submit` に替える。
終了状態 `completed` と `summary.json` を確認してから次へ進む。
S3 の run ID を `s3_run` に設定する。

```bash
entry=src/tasks/mono_scene_fm/scripts/meiji/submit_fm.sh
features=m001-qwen4-v1
teacher=match001-v1
config=fm_d384_l6
bash "$entry" plan s3 "$features" "$teacher" fm_smoke
bash "$entry" plan s4 "$features" "$teacher" fm_smoke "$s3_run"
bash "$entry" plan s3time "$features" "$teacher" "$config"
```

S3 は最短・最長を全長のまま各 epoch で1回ずつ使い、損失と各長さの時間・メモリを確認する。
S4 は別プロセスで再読込し、各出力の最大絶対差を出す。

### 本番寸法の計時 `s3time`

[計時処理](timing.py) は S2 準備後、`clip_057-cam0`（143フレーム）と
`clip_035-cam0`（1,056フレーム）をこの順に交互に20回ずつ更新する。
S3 と同様に2例から標準化統計を作り、本番と同じ [更新処理](runner.py) で
特徴転送から逆伝播、AdamW、EMA、GPU 同期までを測る。seed は42。
本番の `updates` は使わず、計時用スケジューラの終点だけを `max(40, warmup_updates + 1)` とする。
本番設定では全40更新が線形ウォームアップ中で、学習率は本番の最初の40回と一致する。

上限30分。再開・val 監視・checkpoint 保存は行わず、成果物は Drive に送らない。
共通ランナーの運用記録は通常どおり同期する。サーバーの
`/hpc_share/$USER/qwen4-4891/runs/<run-id>/result-files/summary.json` の `result` を読む。

- `examples` は例ごとの `median_seconds` と `mean_seconds`（秒/更新）。初期化の影響を避けるため
  最初の各2回を外し、各18回を集計する。`peak_allocated` と `peak_reserved` はバイト単位。
  例ごとのピークは集計対象の18回、`result` 直下のピークは初期化も含む全40回から取る。
- `linear_fit` の `a`（秒）と `b`（秒/フレーム）は2例の平均更新秒を通る直線 `a + b × F` の係数。
  `VideoInputs` の入力 manifest から train 全176例のフレーム数 F を読み、予測秒の総和を
  `predicted_epoch_seconds`、平均を `predicted_update_seconds` とする。
- `updates_in_8h` は `floor(28800 / predicted_update_seconds)`。
  2点からの近似で、初回の読込、キャッシュミス、検証、保存、ジョブの再開などの時間は別途見込む。
  8時間は更新回数の見積もりに使う。ジョブごとの LSF 時間上限は変わらない。

### 本番学習・評価・可視化

レビュー済みの `teacher` と `config=fm_d384_l6` を使い、val を見る前に評価コマンドを固定する。
学習の run ID を `train_run` に設定し、可視化は評価の `ranking.json` から
`hard` と `easy` に `<clip>-<camera>` を選ぶ。評価と可視化は同じ最終重みを使う。

```bash
bash "$entry" plan train "$features" "$teacher" "$config"
bash "$entry" plan evaluate "$features" "$teacher" "$config" "$train_run"
bash "$entry" plan visualize "$features" "$teacher" "$config" "$train_run" "$hard" "$easy"
.venv/bin/python scripts/meiji_ia.py status --via auto --run-id "$run"
```

S3・S4・学習・評価・可視化の LSF 時間上限は順に30、20、600、90、45分。
運用記録は `operations/meiji-ia/mono-fm-4891/<run-id>/`、`s3time` を除く成果物は
`outputs/mono_scene_fm/<用途>/fm-<段階>/<run-id>/` に保存する。
用途は S3・学習が `train`、S4・評価が `evaluate`、可視化が `visualize`。
[復旧](../../../../.agents/skills/tennis-meiji-ia/references/recovery.md) では
旧ジョブの終端と最後の正常な `checkpoint.json` を確認し、同一 commit・設定・データの
`s3` または `train` の引数末尾に旧 run ID を加える。`--resume-of` 付きの新規 attempt で
Drive から取得した checkpoint の SHA-256 を検査し、保存時の更新番号から続ける。
