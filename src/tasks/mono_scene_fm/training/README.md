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
| E005 DINOv3 L / V-JEPA 2.1 G / DA3 L / DINOv3＋V-JEPA | FM / diffusion | zero_mix | split＋投影 |
| E007 g / h | FM / diffusion | zero_mix | split＋投影＋選手の時系列 |
| E007 n / o（選手の初期雑音に時間相関） | FM / diffusion | zero_mix | split＋投影 |
| E008 S / L / XL | FM / diffusion | zero_mix | split＋投影 |
| E009 i / j、k / l、m | FM / diffusion | zero_mix | split＋投影 |

E004・E005 は c・d のレシピを固定する。E004 では Qwen4 を含む全3 backbone × 2方式で seed 43 も反復する。
E008 は Qwen4 の c・d から幅・head・層だけを S=256/4/4、L=512/8/8、XL=768/12/12 に変更。
L は両方式、S・XL は E003 で骨盤誤差が小さかった方式だけを実行する。
基本は D=384、6 head、6層、seed 42（反復は43）、30,000更新、warmup 1,000、cosine、
最大学習率 2e−4、EMA 0.999、4,000更新ごとに val、10,000更新ごとに保存。
両 attention と FFN の出力に学習時のみ dropout 0.1。AdamW の weight decay 0.05 は線形層の重みだけに掛ける。
[従来の E002](../configs/fm_d384_l6.json) と [S3・S4](../configs/fm_smoke.json) の設定・重みも読める。
[旧設定の解釈](../configuration/flow.py) は FM、grouped、静的重み1、投影損失・dropout なし、全パラメータに decay 0.01。
E002 の32万更新は A100 の `s3time`（LSF 4680）で1更新0.078秒、計算約6.9時間、検証・保存込み約7.2時間と見積もった。

[E022](../../../../knowledge/research/4891-qwen4-fm/experiments/E022.md) は手首と球の視線の幾何（`contact`）、
[E023](../../../../knowledge/research/4891-qwen4-fm/experiments/E023.md) は予測位置の V-JEPA 特徴（`reread`）、
[E024](../../../../knowledge/research/4891-qwen4-fm/experiments/E024.md) は骨盤相対 22 関節の損失（`fk_weight`）を
E013 に個別に加える。[E026](../../../../knowledge/research/4891-qwen4-fm/experiments/E026.md) は Web の更新（`web_version`）を混ぜ、試合の30,000更新を保って計40,000更新とする。
[E029](../../../../knowledge/research/4891-qwen4-fm/experiments/E029.md) は [E027](../../../../knowledge/research/4891-qwen4-fm/experiments/E027.md) の球の視線（`ball_ray`）と FK 損失を重ね、`-web` の 2 本には Web の更新と床の罰則（`floor_weight`、Web の例だけ）も加える。
[E030](../../../../knowledge/research/4891-qwen4-fm/experiments/E030.md) は視線のカメラ中心を、視線がコートの中心に最も近づく点に替え（`ball_ray_origin`）、`general` の 2 本では学習だけで 2D の検出を[区間ごとに隠す](occlusion.py)（`detection_dropout`）。隠した時刻も損失に残し、時刻数を `hidden_times` に記録する。
元から有効だった関節・球の点の数は `valid_detections`、そのうち実際に消えた数は `hidden_detections` に、選手の枠ごとと球に分けて残す。
E033 は教師の改善とレシピの変更を分けて測る。どれも `e029-vjepa-comb` から[表](../configuration/experiments.py)の項目だけを変え、ほかの違いは読込で拒否する。
`apair` は旧教師、`b` は改善教師の[束](../README.md#旧教師と改善教師の束e033)（`teacher_version`）、`m` は `b` に検出の連続欠測、`s` は `b` に時刻の配分 `zero_logit_mix`、`ms` は両方を加える。
`train-group` の教師のディレクトリ名は `teacher_version` と同じにする。平均・標準偏差は例から求めず、[Dataset](data.py) の `stats` にある共通の値を全条件で使う。
既定はすべて無効。選手の空き枠を除外し、映像のない合成例は読み直さず、3D 教師のない例には FK 損失を掛けない。

## 生成方式

[Process](../models/process.py) の s は0が雑音、1が答え。ガウス雑音 ε の FM と diffusion は同じ族で、
違いは雑音の混ぜ方、予測対象、損失の重み、サンプラーにある。x は標準化した答え。
`logit_normal` は sigmoid(N(0,1))、`zero_mix` は25%が厳密に0、75%が U(0,1)。
`zero_logit_mix` は `zero_mix` と同じ乱数で s を引き、0 でない値を確率1/2で sigmoid(N(0,1)) に替える。
替えるかどうかと正規乱数は、seed と更新番号で決まる専用の CPU の乱数列から毎回同じ数だけ引く。val の損失には替える前の s を使う。
実際に使った s は学習の各行の `flow_time` に残す（val の行は全例の平均）。3D 教師のある例の速度予測だけに使え、Web や球だけの合成とは組み合わせられない。

- FM は `x_s=(1−s)ε+s x`、目標 `x−ε` の MSE。`x̂=x_s+(1−s)v`。Euler 16歩。
- diffusion は `x_s=sin(πs/2)x+cos(πs/2)ε`、目標 x の等重み MSE。出力が x̂。
  DDIM（η=0）で各左端の x̂ から ε を求め、次の係数で混ぜ直す。16歩目は x̂ を返す。
- 回帰は s と状態入力を0に固定し、x を1回で予測する。8 seed の結果は同一。

`noise_sigma_frames` は出力の30 Hz 時間軸で測る。既定の0では従来の独立雑音を同じ順で引く。
正の σ では学習・生成・s=0 診断で、各選手の骨盤・全身向き・身体姿勢の雑音だけを成分別に平滑する。
時刻 k の重みはクリップ内の全 j に対して `exp(−(k−j)²/(2σ²))` を並べたベクトルを長さ1に正規化する。
長さごとに計算し、両端や1時刻のクリップでも分散は1。球・β・scale は独立雑音のまま。
元映像が30 fps 以外でも、[入力表](../generate_dataset/inputs.py)で30 Hz に対応付けた時刻を使う。別の出力 fps は扱わない。
回帰は σ=0 のみ。旧 checkpoint の省略値は0とし、再開・評価では設定との一致を検査する。

## 共通ネットワーク

- [Scene](../models/state.py) はボール `[F,3]`、選手 `[F,4,135]`、
  静的属性 `[4,11]` の組。選手は骨盤 XYZ、全身と身体21関節の6D（回転行列の先頭2行）。
  順番・単位・カメラ側の正準化は教師と共通。β 10個と配置倍率1個は選手ごとに1トークン。
  [Transformer](../models/transformer.py) は9種類それぞれに独立した入出力線形層と学習埋め込みを持つ。
- 各層で時刻 k の動的トークンは `k//frame_stride` の1格子だけへ cross attention する。
  既定の `ball_visual=true` では球と選手の5個、[E014](../../../../knowledge/research/4891-qwen4-fm/experiments/E014.md) の
  `ball_visual=false` では選手の4個だけをクエリにする。`visual=false` の実験行では `ball_visual` を指定しない。
  線形射影後に行・列別の2D sinusoidal位置を加算する。2時刻共有なら2時刻分をまとめ、
  奇数長では末尾の余分な1時刻分を捨てる。中心差は半フレーム単位で −1、+1、単独なら0。
  同じ格子の連結では線形層の列を分けて各特徴を射影し、共有側を2時刻に展開して足す。
  全解像度での連結と線形射影に等価で、共有側の中心差もクエリに残す。
  `pack_2x2` は既定 false。実験行の4番目で true にすると各特徴を左上・右上・左下・右下順に
  チャネルへ連結し、格子数を1/4にする。設定・checkpoint・計時と評価の summary に残す。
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

## E009 の単眼入力

[前処理と照合](../README.md#e009-の単眼骨格の監査)を済ませた骨格を使う。
i・j は各選手の COCO17 の (u/768, v/448, 信頼度, 有効フラグ) を共通の線形層で射影し、
時刻ごとの選手トークンに足す。全員欠測の時刻も残し、乱数による骨格の欠落は加えない。
m は i・j で選んだ一方の方式から格子射影・cross attention とその時刻変調を外す。
特徴ファイルは開かず、動画差し替え対照も計算しない。

k・l は [順運動学と投影](../models/feedback.py) で肩・肘・手首・腰・膝・足首の左右12点を求める。
投影値から観測を引き32 pxで割った XY を各軸 ±`feedback_limit` に制限する。実験表の4（128 px）は暫定値。
欠測・奥行き非正・初回なら差を0にし、観測あり・奥行き非正・前回ありの3フラグとともに線形射影して加える。
学習は seed と更新番号から確率1/2で同じ状態の勾配なしの予測を先行させる。結果を `feedback` に記録する。
生成は各 seed の2ステップ目以降で直前の x̂ を使う。FM は `x_s + (1−s) v`、diffusion は予測そのものを
保存統計で物理単位へ戻す。時刻と関節は一括して計算する。設定を省略すると追加の学習パラメータはない。

## E012 の球の入力

[単眼の球の版](../README.md#e012-単眼の球の入力)を骨格と同じ場所に置く。`ball_2d` で
(u/768, v/448, 得点, 有効) を幅 D に線形射影して同時刻の球に加える。30 Hz の全長を使い、教師の区間外も残す。
欠測は連続しても補間せず 0 のまま。学習・生成とも教師の有効区間を入力側のマスクに使わない。
`ball_feedback` では上記の選手と同じ更新・同じ予測から球の差と 3 フラグを作る。各軸 ±128 px、
検出なしなら 5 成分とも 0。両設定は既定で無効。追加パラメータは検出が 5D、再入力が 6D。
`gpu` では球の全入力を 1 回だけ載せて共有する（`shared_ball_bytes`）。checkpoint は `ball_sha256` も照合する。
動画差し替えでは骨格・校正・球の入力を保ち、映像特徴だけを替える。

## 特徴 manifest の契約

[読込](features.py) は `version.json` と全件版 `manifest.json` の `identity` の一致を要求する。
既存の `version`、`model`（実験表の backbone）、`revision`、`model_files_sha256`、`frozen` に次を追加する。
旧 Qwen のみ4項目が全てなければ従来の 14×24・2時刻共有・LM と設定次元で検査する。

| identity の項目 | 意味 |
|---|---|
| `kind` | `lm` は Qwen、`image` は DINOv3 / DA3、`video` は V-JEPA |
| `grid` | 保存格子の [高さ, 幅]。モデル内での2×2連結前 |
| `frame_stride` | 30 Hz 出力何時刻に1格子か。1 または 2 |
| `dim` | 1マスのチャネル数。DA3 はこの値と実テンソルで確定する |

各例の shape は `[ceil(F/frame_stride), 高さ, 幅, dim]`。BF16、キー `features`。
入力行、全 frame・PTS、メタデータ SHA とファイル SHA を照合する。
`meta.json` の `patch_center_s` は各格子が担当する出力時刻の平均秒。
奇数末尾に1時刻しか残らなければその時刻を使う。抽出窓にパディングを要求しない。
新しい版の revision と次元を展開した設定を保存する。モデル名は [実験表](../configs/experiments.json) の sources に従う。

## 教師・統計・学習と復元

S3・S4・`s3time`・host 配置の `time-group` は `clip_057-cam0`、`clip_035-cam0` の2例と reviewed または S5 draft 教師を使う。
本番学習・評価と gpu・pinned 配置の `time-group` は全220例と reviewed・test_only=false の教師が必要。test は開かない。

1. train のみでスロット別・次元別に有効値の母平均・母標準偏差（下限 1e−6）を求める。
   動的な値は有効な時刻単位、静的な値は有効時刻が1つ以上ある選手×例を1票とする。
   各スロットに統計用の観測が必要。区間外の球と補間済みの姿勢も標準化して x1 に残す。
2. [目的関数](objective.py) は各項内で次元平均後に有効な物体・時刻を重み付き平均し、項を足す。
   静的は1時刻以上有効な選手。grouped は球・選手135次元・静的、split は球・骨盤・全身向き・体21関節・静的。
   v2 の静的項は0.1倍。投影ありでは x̂ を m に戻し、球と骨盤を教師と同じ K・R・t で投影する。
   画素差を32で割った各座標の Huber（δ=1）を物体種別に平均し、2項の和を0.5倍して加える。
   3Dと同じマスク内で予測奥行きが0.1 m未満の点は除き、`excluded_{ball,pelvis}_fraction` に記録する。
   有効数0の項は0。`feedback_limit` がある場合は生成中の投影にも校正を使う。
   [E007 g・h](temporal.py) は球を除き、標準化した誤差 x̂−x の1階・2階差分を選手別に求める。
   連続する有効な2・3時刻だけを使う。train の標準化教師の差分 RMS を全有効要素で
   pelvis・root・body × 各階ごとに求め（下限 1e−6）、`temporal_rms` として保存する。
   誤差の差分をこの RMS で割った Huber（δ=1）の6群平均を0.5倍して足す。重み0では計算しない。
3. [runner](runner.py) は1更新1例、epoch ごとに `seed + epoch` でシャッフル。
   全体の L2 ノルムを `grad_norm_before_clip` に記録し、上限1で切って AdamW 更新する。1始まりの更新番号を j、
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
   再開時は保存した学習率と更新番号の整合性も検査する。再開は未完の同一条件に限り、次の更新から新しい run に保存する。
   保存ごとに、サーバーの `checkpoint.json` をそのファイル名と SHA-256 に書き換えてから、[記録・重み・`checkpoint.json` の順に
   Drive へ送る](saving.py)。失敗したファイルは15・60・180秒おいて送り直す。それでも送れないときは、途中の checkpoint なら
   標準エラーに警告を出して学習を続け、次の更新の `checkpoint_not_sent` と、`summary.json` の `result.checkpoints_not_sent` に
   更新番号と理由を残す。最初の `config.json` と最終の checkpoint は必ず届かせる。届かなければ終了コード1で終わるが、
   サーバーのファイルは残る。
   `NAME@RUN` は、同じ作業ルートに run があればサーバーのファイルを読み、なければ Drive から取る（`summary.json` の `source_from`）。
   SHA-256 が合わなければ止まり、もう一方には切り替えない。
5. [推論](../inference/euler.py) の入力は学習済みモデルと保存統計、1例の設定済みの観測（視覚特徴・骨格）と時刻数・seed。
   最終重みの評価は別 commit でも許可し、学習版を `training_commit` に記録する。学習再開は同一 commit に限る。
   生成後に物理単位に戻す。再開時は dropout 用の乱数状態も復元する。
   `ema_decay` が数値なら初期重みを複製し、AdamW 更新後に毎回 `EMA ← decay × EMA + (1−decay) × model`
   とする。S3 保存直前の参照生成、S4、評価、可視化にはこの EMA を使い、null のときだけ学習中の重みを使う。
   `summary.json`、`seed0.json`、`diversity.json`、`best_of_8.json` の `generation_weights` に
   `ema` または `model` を記録する。S4 は参照生成の seed 0 出力を全要素で照合する。許容差は絶対・相対とも0。
   判定は同じ実行環境に限定し、CPU と A100 の間の一致は要求しない。

## 評価表と再生

**val は設計に使った開発用の値**。最終 test は開かない。`evaluate-group` は各 run の通常の評価表に
球・骨盤の動きの誤差（有効2時刻以上の物体ごとに位置残差の時間平均を引いてから距離を平均）を加える。
ジッターは対応付け後に3時刻連続で有効な骨盤とコート座標の SMPL22 関節で評価する。
`{pelvis,smpl22}_accel_mm` は2階差分の教師との距離（mm/フレーム²）、
`_accel_ratio` は加速度の大きさの平均の予測/教師比。分母0は null。比は最小値選択から外す。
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
- `evaluate-group ... --web-val` は試合 val の後に [Web val](../evaluation/web.py) 7本も生成し、`web_val.json` と `web_predictions/` を残す。
  Web を学習に使っていない実験にも指定できる。版が隠した時刻の骨格と球をゼロにして入力し、保管した観測との投影誤差（768×448 px）を
  隠した点と見えた点に分けて測る。値は点→クリップ→元動画の順に平均する。`web_paired.json` は元動画ごとの差（左−右）で、区間は付けない。
- `constant.json` は保存した train 平均を各時刻に繰り返した値を同じ評価器で測る。
  `diversity.json` は seed 0〜7 の各スコア、主指標の seed 間母標準偏差と例別母標準偏差の集計。
  `best_of_8.json` は教師を使い例ごと・主指標ごとに選ぶ最小値と選択 seed。主報告には含めない。
- `predictions/<clip>-<camera>.npz` は対応付け前の seed 0 の物理量で、教師と同名の6列。
  `ranking.json` は主指標ごとに大きい順。上位と下位を選んで [再生](../visualization/replay.py) する。
  `input.mp4` は B と同じ PTS で復号した入力に再投影、`court.mp4` は同時刻の上面・側面図。
  水色は教師、橙色は seed 0。教師が有効な球と選手の骨盤・関節、固定対応後の番号を30 fps で示す。

### 固定後処理 post2

[後処理](../postprocess/__init__.py) には、seed 0 の予測と同じカメラの校正・骨格・球の単眼検出だけを渡す。
[条件と採否](../../../../knowledge/research/4891-qwen4-fm/experiments/E017.md#事前登録した評価)は E017〜E019 で共通。
`run` は評価を回収したディレクトリ、`dest` は新しい出力先、`skeleton` は `m001-skeleton-v2` の展開先とする。

```bash
state="$HOME/.local/state/tennis-lab-agents/issue-4891"
.venv/bin/python -m src.tasks.mono_scene_fm.evaluation.postprocess \
  --predictions "$run/predictions" --output "$dest" --weights "$state/postprocess/postfit/nets.pt" \
  --skeleton-dir "$skeleton" --ball-dir "$state/m001-ball-i935-v1"
```

`--data data` と `--ckpt ckpt` が既定。骨格と球を `data/mono_scene_fm/match001-v1/` の下に置いた場合は
両方のディレクトリ指定を省略できる。val 44 例に限定し、元の評価を上書きしない。
`predictions/` は補正後の同じ6列。`before.json` と `seed0.json` はそれぞれ補正前後を
[同じ評価器](../evaluation/metrics.py) で CPU 再採点した結果で、教師は補正に渡さない。
`summary.json` に前後の平均、補正後−前の対の差と95%区間、各入力と重みの SHA-256 を残す。

E022 の診断では別の出力先で `--no-anchor` を付ける。球の画面位置の補正と選手の処理は保ち、
手首への補正だけを省く。`summary.json` の stage は `post2_no_anchor` になる。

足首の残差 MLP は上記の `nets.pt` を共用する。SHA-256 は
`9d6ab63e74664508dce298071c1873706e587a325bae0d3425b4926a699e6a21`。
[再作成](../postprocess/fit.py)は `.venv/bin/python -m src.tasks.mono_scene_fm.postprocess.fit --skeleton-dir "$skeleton" --output "$new_dir"`。
train 44 本・176 視点だけで正規化と学習を行い、seed 0・1・2 各12 epoch の出力を平均する。
照合した環境は PyTorch 2.13.0+cu130 の CPU 2 スレッド、NumPy 2.3.5。
再作成した重みが一致した場合に `nets.pt` と、入力版・使用例・seed を含む `manifest.json` を保存する。

### E033 の共通採点

[common.py](../evaluation/common.py) は、各 run の seed 0 の予測を、その run を生成したカメラで post2 に通してから、
すべての条件を同じ教師・同じ時刻で採点する。主表は改善教師、もう1つは旧教師。`runs` は `evaluate-group` を回収した run ごとのディレクトリ、
`teachers` は束の置き場所、`state` と `skeleton` は post2 の節と同じ。

```bash
.venv/bin/python -m src.tasks.mono_scene_fm.evaluation.common --runs "$runs"/* \
  --old "$teachers/m001-common-old-v1/teacher" --new "$teachers/m001-common-new-v1/teacher" \
  --weights "$state/postprocess/postfit/nets.pt" --skeleton-dir "$skeleton" \
  --ball-dir "$state/m001-ball-i935-v1" --correction-dir "$state/m001-ball-a1024dp-v1" --output "$dest"
```

- `e029-vjepa-comb` と `e033-*`、それぞれの `-43` を渡せる。足りない run を使う差は `missing` になる。8 run で CPU 約5分半。
- `common.json` の `scores` は条件別の値、`contrasts` は差（左−右）と95%区間、`strata` は未検出の長さ・打点・手前と奥などの内訳、`coverage` は採点した時刻の割合。
  `decision` は C を採るかの判定で、run が足りないか、束が `provisional` なら `choice` は null。`views.json` に視点ごとの値、`post2/` に補正後の予測が残る。
- `without_view` は、骨格に誤りのある `clip_002-cam0` を除いた43視点での C−B（[登録](../../../../knowledge/research/4891-qwen4-fm/experiments/E033.md#副の表-clip_002-cam0-を除いた-cb)）。判定には使わず、除く視点は引数で変えられない。
  球の差の符号か7条件の合否が主の比較と違えば、`differs` に入り、画面の最後の行に「!!! 食い違い !!!」と出る。
- 次の副指標は判定に使わない。`ball_velocity_mps` は、球の次のフレームまでの変化（×30）の誤差の平均（m/s）。両フレームが採点対象の対だけで測り、打点・バウンドをまたぐ対も含む。
  `ball_motion_m` は時間平均を引いた位置の誤差で、これとは別物。
- 残りは姿勢が有効な時刻だけで測る。`arm_motion_mm` は、両肘と両手首の骨盤基準の位置について、次のフレームまでの変化の誤差の平均（mm/フレーム、30 Hz）。
  `below_floor_mm` は、22関節がコート面（z=0）より下にある深さの平均で、下にない関節は 0 と数える。`below_floor_teacher_mm` は同じ値を教師で測ったもの。
- 改善教師だけにある時刻は少ないので誤差を出さない。件数は束の `manifest.json` にある（合計は `counts`、例ごとは `support` の `new_only`）。
- `--reproduce` は、旧教師の元の時刻での採点も足す。以前の報告値との照合だけに使う。
- E033 の評価は、固定した s での速度と x̂ の誤差を `fixed_times.json` に残す。教師は run ごとの束なので、同じ教師の条件どうしだけを比べる。

### 進捗ページの動画（CPU）

```bash
.venv/bin/python -m src.tasks.mono_scene_fm.visualization.progress \
  --teacher data/mono_scene_fm/match001-v1/teacher --view side --output "$dest" \
  --example clip_063-cam0 "$eval/e003c" "$eval/e003d"
```

`--example` を固定3例分繰り返す。視点は横の `side` または校正を使う `camera`。
入力・教師・各 run の seed 0 を `<出力>/<視点>/<例>/` に H.264・576×336・30 fps・各2 MB以下で別々に保存する。
評価ディレクトリの summary と教師・身体資産のハッシュを照合する。
NPZ だけを回収した場合は `--npz-only` で `<run名>/<例>.npz` を置いた各ディレクトリを渡す。
その場合は元 run の照合を行えない。動画生成は凍結特徴やモデルの再読込を要しない。
骨格を使う run があれば、入力映像に有効点と両端が有効な骨を重ねた `input_skeleton.mp4` も作る。
`--npz-only` では実験表の名前で判定する。骨格を別置きした場合は `--skeleton-dir /path/to/m001-skeleton-v2` を渡す。

## 計算量と I/O の見積もり

直接射影は `2D² + (1199+C)D + 587 + L(22D² + 19D)` パラメータ。C は連結・変換後の幅。
低ランクでは `CD` を `r(C+D)` に置換する。smoke は 1,174,731、Qwen4 M は 21,050,315。
BF16 入力のバイト数 B、1時刻分の格子数 G、全格子数 M、物体クエリ数 Q、N=5F+4 のとき、
学習1更新は概ね `2DB+3L[4(M+Q)D²+4GQD+24ND²+4N²D]` FLOP。

以下は train 176例の平均と最長1,056時刻での概算。右側が2×2連結時。DA3 は次元確定前の試算。
E002 の0.078秒に計算量差を40 TFLOP/s、転送量差を18 GiB/sで換算して加えた。
GPU は E002 の3.98 GB に入力・FP32モデル状態・BF16格子（2L+5組）・連結用一時領域の差を加えた。
実効性能・予約メモリ・ストレージ待ち・検証・保存は現地で確認する。

| 特徴 | 平均 MiB/更新 | 全220例 GB | 秒/更新 | 最長 GPU GB | 3万更新 h |
|---|---:|---:|---:|---:|---:|
| Qwen4 | 209 | 51 | 0.078 | 4.0 | 0.65 |
| 3.8-27B | 523 | 128 | 0.101 | 5.1 | 0.85 |
| DINOv3 | 835 | 204 | 0.225 / 0.139 | 22.4 / 11.4 | 1.88 / 1.16 |
| V-JEPA | 680 | 166 | 0.157 / 0.113 | 12.6 / 8.0 | 1.31 / 0.94 |
| DA3 仮1024次元 | 1074 | 263 | 0.276 / 0.165 | 28.5 / 14.4 | 2.30 / 1.37 |
| DA3 仮2048次元 | 2148 | 525 | 0.355 / 0.245 | 32.2 / 21.9 | 2.96 / 2.04 |
| DINOv3＋V-JEPA | 1515 | 371 | 0.276 / 0.189 | 24.7 / 13.8 | 2.30 / 1.58 |

host 配置の[先読み](prefetch.py) は mmap 上の次例を別スレッドで読み、最長2例分のバッファを再利用する。
CUDA 時はページ固定。5120次元で約3.4 GiB、DINOv3 で約5.4 GiB/プロセス。OS のページキャッシュは別。
キャッシュなしで待ちを隠すにはそれぞれ約5.0、3.6 GiB/s以上必要。2×2連結も転送量は同じ。
`feature_bytes` と `prefetch_wait_seconds` を毎更新記録し、待ちを `seconds` に含める。
初回の全件 SHA 照合は別で、[合計 150 MB/s まで](#meiji-ia-での段階実行)。版別に投入して同じファイルのページキャッシュを共有する。

### グループの特徴配置

`train-group` と `time-group` は並列数の後に `--feature-placement gpu|pinned|host` を指定する。
[親](placement.py) が特徴構成ごとに照合する。val と host の train は子ごとに mmap する。
gpu・pinned は単一ストリームの train を版ごとに1回だけ共有し、最後の子が終わるまで保持する。
容量不足なら必要量と空きを示して停止する。配置は実行記録にだけ残し、再開時に変更できる。

- gpu は実際の BF16 要素数で空き VRAM を検査する。子は CUDA IPC のビューを直接読む。
- [pinned](pinned.py) は名前のない RAM 上のファイル（`memfd_create`）を親が事前確保し、BF16 を詰める。`/dev/shm` の容量の上限（サーバーは 189 GB）を受けない。
  spawn 時にファイル記述子を渡し、親と子が各自のマッピングを1回ずつ `cudaHostRegister` する。
  子は GPU に最長2例分を確保し、専用ストリームで次の1例を現在の更新と並行して転送する。
  登録失敗時はバイト数・CUDA エラー・経過秒を表示する。親なら全体を停止し、子ならその run を失敗とし残りを続ける。

Web を混ぜる実験（E026・E029 の `-web`）は、試合の特徴を同じ組のほかの実験と共有し、Web train の特徴を別の 1 つの領域に置いて共有する（gpu 配置と `time-group` は非対応）。
使わない子には Web の領域を渡さない。実行記録の `web` に件数とバイト数を残す。

### 3カメラの収録を混ぜる

`meiji_version` と `meiji_mix`（`[n, m]`）と `updates` を run に書くと、続く n+m 更新のうち m 回が
[3カメラ](../multiview/README.md)の3D教師つきの例になる。run の名前には `meiji` を入れる（ないと読み込みで止まる）。

- 残りの n 回は、3カメラを混ぜない run と同じ例を同じ順に読む（Web の混ぜ方もそのまま）。3カメラの中では、全例を1回ずつ読んでから次の周に入る。
- 読むのは[学習用の収録](../multiview/data.py)だけで、教師の `status` が `confirmed` でないと止まる。
- 平均・標準偏差・時間差の尺度は match_001 の train だけで決める。学習中の `val` も match_001 のまま。
- 姿勢がなく位置だけの時刻（`player_pelvis_weight`）は、骨盤の位置と投影の損失だけに入る。体の向き・関節・体型・FK・時間差分の損失と採点には入らない。
  位置と姿勢をまとめて平均する損失（`loss: grouped`）では使えず、止まる。
- 選手のいない2枠は注意から外し、損失にも入れない。損失は例の中の有効な時刻と選手の平均なので、2人の例の1人は4人の例の1人の2倍の重みになる。
- `config.json` の `dataset.meiji_3d` に収録の割り当て、例の名前、教師・骨格・球・特徴の SHA-256 が残る。1つでも違えば再開も評価もしない。
- gpu 配置は非対応。特徴は組で1回だけ共有する。学習分の V-JEPA は 67.3 GB で、試合と合わせて子3本なら 221 GB（上限 256 GB）。
- `time-group` は pinned だけ対応する。試合の train を1周する間に入る3カメラの更新も合わせて、本番と同じ順番で計時する。

下表は十進 GB の概算。pinned は共有する全版のページ単位の合計に親4 GB＋子1本8 GB（教師、Python、CUDA 管理分の仮定）を足し、
ジョブの上限 256 GB と `MemAvailable` の両方を確認してから確保する。サーバーの RAM は 376 GB で、他の利用者も使う。
共有ページは物理 RAM で1回分とした。LSF の使用量集計と登録の可否は実機で確認する。
VRAM は上表と[最長1例](../features/backbones.md#保存量と時間)を基にした概算で、コンテキスト・予約分は別途必要。

| 配置・特徴 | train 176例 | 共有 RAM | RAM 見積（子3本） | VRAM 見積 |
|---|---:|---:|---:|---:|
| gpu Qwen4 / 3.5-4B | 38.6 / 48 | 0 | 特徴の常駐なし | 3本で約49 / 60 |
| pinned 3.8-27B | 97 | 97 | 125 | 3本で約21 |
| pinned V-JEPA | 126 | 126 | 154 | 3本で約45 |
| pinned DINOv3 | 155 | 155 | 183 | 2本で約51、3本で約76 |
| host DA3 | 398 | 0 | 先読み約15/本＋ページキャッシュ等 | 1本で約32 |

DINOv3 は子3本で 80 GB の GPU の残りが約4 GB。まず2本まで計測して予約量を確認する。
DA3 と複数ストリームの連結は host を使う。

通常終了時は転送完了後に登録を解除する。強制終了・取消時も最後のファイル記述子とマッピングが閉じると OS が解放する。
使用量は `grep Shmem: /proc/meminfo`、保持元は `grep memfd:mono-fm /proc/$pid/maps` で確認する（`df /dev/shm` には出ない）。
`(deleted)` の領域は手動削除不要。残っていれば所有者・run・PID を照合し、リードが該当ジョブの残存プロセスだけを終了させる。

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
各投入直前に GPU の利用者と残予算を確認する。A100 80 GB 1枚、同時1ジョブ、
特徴側等を含めて計40 GPU時間、2027-01-04 まで。`plan` はコマンド表示だけを行う。
`submit` は共通ランナーの gpu 排他指定、1 CPU、空き待ち15分で投入する。

| サーバー上の場所 | 用途 |
|---|---|
| `/hpc_share/$USER/data/4891-match001-v1/` | B と同じ入力表・動画 |
| `/hpc_share/$USER/data/mono_scene_fm_features/<特徴版>/` | S2、probe または全件の特徴。ほかのディスクには写さない |
| `/hpc_share/$USER/data/mono_scene_fm/<教師版>/teacher/` | `manifest.json` と NPZ。入力と同様に版別に転送し照合する |
| `/hpc_share/$USER/ckpt/body_models/smplx/SMPLX_NEUTRAL.npz` と `/hpc_share/$USER/ckpt/body_models/gvhmr/` | 評価・動画用。許諾済みの [SMPL 資産](../../../submodules/README.md#smpl補助資産の取得) を用意する |

特徴は `/hpc_share` から直接読む。初回の照合は [disk.py](disk.py) を通り、ファイルを分けて並べて読み、合計 150 MB/s を超えない。
その後は OS のページキャッシュから読む。キャッシュから消えた分は、使う時に 1 本ずつ読み直す。
照合の時間の見込みは 126 GB で 14 分。上限は 1 つのプロセスの中の合計なので、自分で特徴を照合する子（host 配置の学習・計時と `evaluate-group`）は並べない（`PARALLEL` は 1 だけ）。

### E003〜E005・E007・E008

`plan` で確認し、投入時だけ `submit` に替える。`time-group` は1から指定上限（最大3）までを
順に計測する（上限は pinned が45分、他は15分。重みは残さない）。host・gpu は S2 の短・長を交互に各20回、先頭各2回後に同期する。
pinned は本番と同じ転送経路で4更新後に同期し、先頭の転送から train 全176例を本番の順序で1周測る。
メモリの指定は、pinned の学習と計時が256G、host の学習と評価が192G、ほかの計時が96G。登録時間は更新時間から除外する。
子の準備完了を待つ各回の上限は300秒で、超過した並列数は計測失敗とする。
サーバーの `runs/<run-id>/result-files/summary.json` で `results` の実測総更新数/秒、
`predicted_train_updates_per_second` と1本比 `speedup`、メモリを見て総時間が縮む場合だけ並列数を増やす。
`train-group` は上限600分、`evaluate-group` は240分。gpu・pinned 配置の学習と計時は、1ジョブ内で同時1〜3本を指定する。host 配置と `evaluate-group` は1本ずつ。
`submit_fm.sh` は並列数が2以上、または親も CUDA を使う gpu・pinned 配置なら `--gpu-mode shared` を付ける。
他ジョブとの排他は維持する。共有時に GPU の `compute_mode` が `Default` 以外または取得失敗なら子を起動しない。
gpu 配置では IPC 用に `expandable_segments:False` を指定する。

gpu 配置の計時では全 train を保持して S2 の2例を測る。計時と各学習の `summary.json` に
`feature_placement`、`loaded_train_examples`、`shared_train_bytes`、`prepare_seconds` と、
gpu は `free_before_bytes`、pinned は `memory_plan` と親・子の登録秒（`parent_register_seconds`・`worker_register_seconds`）を残す。
pinned の `results` は子ごとの転送秒（CUDA イベントの `transfer_seconds`）と待ち秒（`prefetch_wait_seconds`）を合計する。
転送量の合計を転送秒の合計で割った値が `transfer_gb_per_s`、全体の実経過秒で割った値が `effective_gb_per_s`。
`results[].workers` で子ごとの値を確認できる。失敗した並列数は速度比較から外し、後続も測って終了コード1を返す。

pinned の計時は、メモリと[再開](recovery.py)も調べる。

- 指定上限の並列数の回では、計時の後に全部の子が同時に、本番の `train` と `restore` で短い学習をする。
  続けて32更新を2回（A・B）と、16更新で保存して止め、読み直して残り16更新（C）。この間だけ warmup は8更新。
- 使う8視点は、時刻数と2D検出だけで決める（最長、最短、球が速い2、球の未検出が多い2、関節の未検出が多い2）。
  名前・理由・値は `workers[].recovery.views` に残る。検証は最長の val 1視点。2D を使わない設定の計時では行わず、`recovery_check` に書く。
- 更新番号、例の順、隠した時刻、FM の時刻、学習率、scheduler、乱数、optimizer の更新回数が A・B・C で1つでも違えば失敗。
- 重み・EMA・optimizer のモーメント・損失は、A と B が等しいときだけ C にも一致を求める。等しくないときは
  `recovery.differences` に A と B の差（`a_b`）、A と C の差（`a_c`）、その比を出すだけで、合否は人が決める。
- 重みは一時ディレクトリに置き、比べたら消す。設定・データ・commit の記録を本番と変えてあるので、写しても本学習では開けない。
- `results[].memory` に、GPU 全体の最小の空き、ホストの最小の空き、親の最大 RSS。`workers[].memory` に子の最大 RSS。
  共有の特徴は親にも子にも数えられるので、`peak_private_bytes` で比べる。
- `workers[].longest_update` は最長クリップの1更新の秒とメモリ、`updates_per_process` は子ごとの更新数。更新数が違えば失敗。
- 失敗した子の理由は `errors` と `workers-<n>/<子>-error.txt` に残る。損失・勾配・重みが非有限なら、その例の名前が入る。

```bash
entry=src/tasks/mono_scene_fm/scripts/meiji/submit_fm.sh
teacher=match001-v1
bash "$entry" plan time-group "$teacher" 3 --feature-placement gpu e003c
bash "$entry" plan time-group "$teacher" 3 --feature-placement gpu e004-4b-fm
bash "$entry" plan time-group "$teacher" 3 --feature-placement pinned e004-27b-fm
bash "$entry" plan time-group "$teacher" 3 --feature-placement pinned e005-vjepa-fm
bash "$entry" plan time-group "$teacher" 2 --feature-placement pinned e005-dinov3-fm
bash "$entry" plan train-group "$teacher" 3 --feature-placement gpu e003a e003b e003d e003e e003f
bash "$entry" plan train-group "$teacher" 1 --feature-placement host "e003b@$interrupted_run"
bash "$entry" plan evaluate-group "$teacher" 1 "e003a@$train_run" "e003b@$resumed_run"
.venv/bin/python -m src.tasks.mono_scene_fm.evaluation.compare paired.json "$eval_a/e003a" "$eval_b/e003b"
```

[グループ実行](../scripts/group.py) は `outputs/mono_scene_fm/{train,evaluate}/fm-<stage>/<run-id>/<実験名>/`
に独立して保存する。学習・評価では1本が失敗しても残りを続ける。全実験の名前と終了コードは
`<run-id>/summary.json` の `runs`（従来の `group.json` にも同じ内容）に記録する。
1本でも失敗すると `failed=true` とし、集計と成功分を Drive に送って全体は終了コード1で終える。
再開時は未完の実験に旧グループ ID を付ける。同じ commit・設定・データで新しい run に続ける。
評価時は実験ごとに最終重みを持つ学習 run ID を付ける。別ジョブ間の比較には回収済みの各実験ディレクトリを使う。

### E009 の投入

k・l では上表の `SMPLX_NEUTRAL.npz` が学習時から必要。親は train・val の骨格と校正を1本の FP32 テンソルに
まとめて子に共有し、`shared_pose_bytes` に記録する。i〜l の Qwen4 の共有は E003 と同じ。
次は並列数2の例。実測と残予算で並列数を決め、`plan` の確認後に `submit` に替える。

```bash
entry=src/tasks/mono_scene_fm/scripts/meiji/submit_fm.sh
bash "$entry" plan train-group match001-v1 2 --feature-placement gpu e009i e009j e009k e009l
bash "$entry" plan evaluate-group match001-v1 1 "e009i@$run" "e009j@$run" "e009k@$run" "e009l@$run"
# i 採用時は e009m-fm、j 採用時は e009m-diffusion の一方だけ
bash "$entry" plan train-group match001-v1 1 --feature-placement gpu "$m"
bash "$entry" plan evaluate-group match001-v1 1 "$m@$m_run"
```

### E012 の投入と球の比較

`entry` は上と同じ。`run` は学習の run ID。評価後は `inputs`・`teacher`・骨格・球の版をそろえた
データルートを `data`、評価を回収した組の親ディレクトリを `g2`・`g4`・`group` に指定する。
[球の比較](../evaluation/ball.py)の `--runs` を省くと k と視線上の最近点だけで計算できる。
従来の比較器で主 3 指標、球の比較で旧 run を含む画素・高さ・奥行きの差を求める。

```bash
names=(e012a-fm e012b-fm e012b-diffusion e012c-fm)
bash "$entry" plan train-group match001-v1 3 --feature-placement gpu "${names[@]}"
bash "$entry" plan evaluate-group match001-v1 1 "${names[@]/%/@$run}"
runs=("$g4/e010b-diffusion" "$g4/e010c-fm" "${names[@]/#/$group/}")
.venv/bin/python -m src.tasks.mono_scene_fm.evaluation.compare paired.json "$g2/e009k" "${runs[@]}"
.venv/bin/python -m src.tasks.mono_scene_fm.evaluation.ball ball.json --data "$data" --e009k "$g2/e009k" --runs "${runs[@]}"
```

### E005 の段階

1. `bash "$entry" plan probe configured "$teacher" e003c` の実験名を
   `e003c`、`e005-dinov3-fm`、`e005-vjepa-fm`、`e005-da3-fm` に替えて各1回。
   ソート順で train 11本ごと・val 3本ごと（各4クリップ×4視点）の32例と
   `version.json` だけでよい。教師は reviewed。先頭から train は24時刻、val は12時刻ごと。
   [リッジ回帰](../evaluation/probe.py) は特徴・視点別位置頻度・併用の各条件で骨盤と球を別々に評価する。
   球は最高点、骨盤は32 px未満を抑制した4ピークから有効な教師へ最小総距離で対応付ける。
   `summary.json` の `points_sha256` が共通か確認し、768×448での中央値・16/32/64 px以内率を見る。
   16 px 格子は `mean_2x2` に32 px平均の結果も残す。
2. 映像エンコーダの球・骨盤の順位和の上位2つ（同点は骨盤）で c・d を実行する。
   先に上記の `time-group`（全例の準備前は S2 の2例で host）で
   `results[0].projected_update_hours` を確認し、1.5 GPU時間を超える見込みなら開始前にリードが判断する。
3. DINOv3 と V-JEPA が同方式の Qwen4 以上の骨盤精度で予算が残る場合だけ
   `e005-concat-fm`・`e005-concat-diffusion` を使う。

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
.venv/bin/python scripts/meiji_ia.py status "$run"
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
サーバー（なければ Drive）の checkpoint の SHA-256 を検査し、保存時の更新番号から続ける。
