# 凍結 Qwen4 の全長映像特徴

E004 の Qwen3.5 / 3.8 と E005 の DINOv3 / V-JEPA 2.1 / DA3 については
[追加 backbone の抽出と回収](backbones.md) を参照。

[単眼入力](../README.md#単眼入力) の 1 行ごとに 1 回、全長を因果的に処理する。
`Qwen/Qwen4-35B-A3B` の `c06f0c19d9411aba77f8d5948f69ae825c7161cb` を
BF16 で凍結し、アダプタ・量子化・生成・学習は使わない。入力は
`match001-v1/inputs/manifest.json` の固定 SHA-256、指定の NPZ と MP4 のみ。
train 176 例と val 44 例で構成し、教師と test を開かない。

## 入出力

- [inputs.py](inputs.py) で PyAV の表示順を `frame` と突き合わせ、選択した全 PTS を検査する。
  `resize_rgb` 後の RGB uint8 は `[F,448,768,3]`。時刻表の 30 Hz 列を
  `fps=30, frames_indices=range(F), total_num_frames=F` として渡す。
  自動抽出・リサイズ・フレームごとの画素制限はすべて無効にする。
- 動画だけの user メッセージで `enable_thinking=False, add_generation_prompt=False`。
  公式テンプレートの ID を直接 processor に渡す。奇数時の末尾複製を含め
  `T=ceil(F/2)`、`video_grid_thw=[[T,28,48]]`。全時刻の小数 1 桁の文字列、
  区切り、各 336 個の video pad、全長、`mm_token_type_ids==2` との一致を検査する。
  総長は `20 + 338T + Σ 時刻文字列のトークン数`。表示秒が重なっても位置は統合しない。
- [prefill.py](prefill.py) で最終 mixer の `last_hidden_state` から映像位置を時系列・行・列順に抜く。
  [store.py](store.py) は `/var/tmp/$USER/mono_scene_fm_features/<版>/<clip>-<camera>/`
  に `features.safetensors`（キー `features`、BF16 `[T,14,24,2048]`）、
  `meta.json` と `meta.sha256` をまとめて未使用の名前に公開する。
  37,176 パッチ群でテンソル本体は 47.65 GiB。
- メタデータに元フレーム・PTS・パッチ中心秒、格子、映像数と総トークン数、
  `input_ids`（little-endian int64、行優先）の SHA-256、特徴 SHA-256、
  入力行と manifest SHA-256、モデル revision と各 shard の SHA-256、凍結検査、
  分割長、Git commit、ライブラリ版、LSF ID、復号開始から特徴取得までの秒、
  CUDA の peak allocated / reserved（bytes）を記録する。保存・照合込みの秒は標準出力に残る。
- `version.json` で同一版の条件を固定する。再開時に既存例の表、メタデータ、
  テンソルの SHA-256・型・形を再照合し、不一致なら停止する。
  全 220 例がそろった時だけ `manifest.json` を確定する。例のパスと SHA-256 は版ルート相対。

## 分割が保持する情報

以下は Transformers 5.27.1 の `transformers/` 起点。
M は [models/qwen4_moe/modeling_qwen4_moe.py](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)。
1 例・padding なしで、間の境界を 64 の倍数に固定し、最後は余りも処理する。

| 処理 | 一括計算との対応 |
|---|---|
| 視覚 | M:1841–1907,1991–2024 と `vision_utils.py:42–78`。2 枚 1 組の 1,344 パッチ内で attention が完結する。1 組ずつ `visual` に渡し、merge 後の `pooler_output` を CPU に順に保存して各区間の video pad に挿入する（M:2223–2227,2377–2404）。 |
| M-RoPE | M:2094–2107,2143–2199,2292–2315。全 ID と modality から `get_rope_index` を 1 回呼ぶ。時刻ごとの格子位置 `(s,s+h,s+w)` を維持し、得られた 3 軸を区間に切って LM に明示する。 |
| QSA | M:1105–1114,1148–1181,1211–1247,1326–1362,1454–1486、`cache_utils.py:531–569,776–834`、`masking_utils.py:1683–1712`。各層の KV、4 トークン平均と先頭 RoPE による圧縮キー、端数を同じ `StaticCache(max_cache_len=L)` に保持。累積個数で各 query の未来群を除外し、完成群の上位 512 組と現在の端数を参照する。固定長用の負の prefix は選択時に物理位置へ戻る。 |
| Gated DeltaNet | M:214–231,243–254,521–542,563–639、`cache_utils.py:1454–1530`。各層の conv 状態 0 と再帰行列を継承する。64 刻みで GDN の内部 chunk と QSA の 4 刻みを同時にそろえる。 |
| PLE | M:855–908,945–990,1625–1627,2350–2355。元 ID を `ple_input_ids` に渡す。第 2 層の状態 2 に直前 2 ID、状態 1 に dilation 3 の直前 9 値を保持。PLE の畳み込みは `integrations/hub_kernels.py:104–106,643–668` により PyTorch 経路。 |
| 残差 | M:1494–1522,1550–1575,1663–1683。4 枝への複製、注入、枝別 RMSNorm とゲート混合はトークンごとに完結。過去トークンとの依存は上記の状態を通る。 |

可変長 cache では `topk` に渡る候補の幅が変わり、同点時の選択が一括版と異なり得る。
固定長 cache は最初から同じ幅を使う。Transformers の改変は不要。
浮動小数点の演算順や同点処理による差は S1 で測る。
S1 の比較対象は `model.model(..., use_cache=False)` の視覚を含む一括 forward。
全位置と映像位置の最大絶対差・位置別 cosine の平均と最小値を出す。
QSA は層・query ごとに完成群の集合の積を取り、層ごとの合計一致数を
一括版の有効選択総数で割る。順位・欠番・強制追加の端数は含めない。全層平均も出す。

## CPU 検査

モデルの重みは不要。5.27.1 の overlay と固定 revision の processor キャッシュを指定する。
書き込み用 HF_HOME を分ける。通常の lock だけでは Qwen4 のテストは skip になる。

```bash
o=../lead-4759-qa-expand/outputs
export PYTHONPATH="$PWD/$o/m5-overlay:$PWD" HF_HOME="$(mktemp -d)"
export HF_HUB_CACHE="$PWD/$o/hf/hub" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 USE_HUB_KERNELS=0 OMP_NUM_THREADS=4
.venv/bin/python -m src.tasks.mono_scene_fm.features.transfer --data data tokens "$HF_HUB_CACHE"
.venv/bin/python -m pytest tests/{unit,integration}/tasks/mono_scene_fm/test_feature*.py \
  tests/integration/tasks/mono_scene_fm/test_qwen4_prefill.py -q -p no:cacheprovider -n 0 -s
```

実動画 cam0 の CPU 実測。7・8・64 枚は `clip_057` の先頭からの検査専用入力。

| F | T | 映像 | 総長 L |
|---:|---:|---:|---:|
| 7 / 8 | 4 | 1,344 | 1,396 |
| 64 | 32 | 10,752 | 11,028 |
| 143 (`clip_057`) | 72 | 24,192 | 24,788 |
| 1,056 (`clip_035`) | 528 | 177,408 | 182,030 |

CPU FP32 の乱数モデルは 4 層、幅 32、専門家 4、GDN 3 層、QSA 1 層、PLE 有効。
141 トークンを 64 + 64 + 13 に分け、通常と同点の両方で全位置を比較する。
診断テストでは QSA の選択消失と GDN の畳み込み履歴欠落も別々に注入する。
CPU の SDPA 比較は Math と CPU Flash を指定する。CUDA の Efficient と Flash、
実機の BF16・FLA・grouped_mm は A100 で確認する。

## A100 80 GB の見積もり

[モデル読込](runtime.py) は #4759 の commit `10ddbc08b` にある
`src/tasks/event_vlm/sft/training/model.py:65–111,276–299` の配置・カーネル確認を移植。
固定版の meta device 構築で MTP 除外後 104.24 GiB。N-gram 表 38.15 GiB を CPU に残し、
GPU の読込時は約 66.09 GiB（語彙ヘッド込み）。本番抽出では語彙 logits、全層出力は作らない。
最長 L=182,030、圧縮群 G=45,508 の KV と圧縮キーは約 3.58 GiB、再帰行列等を含め約 3.64 GiB。

| 分割長 B | Indexer 一時量 | SDPA 一時量 | 主要項合計 | 余裕 2.5 GiB 込み |
|---:|---:|---:|---:|---:|
| 1,024 | 1.56 | 3.65 | 73.38 | 75.88 |
| 2,048 | 3.12 | 4.51 | 74.25 | 76.75 |
| 4,096 | 6.25 | 6.25 | 75.99 | 78.49 |

単位 GiB。Indexer は FP32 の 4 heads の積・ReLU・和で `36BG` bytes。
SDPA は KV を 16 heads に展開した 2.78 GiB と bool・BF16 mask と整列コピーで
`5BL` bytes を想定（`integrations/sdpa_attention.py:116–128`、
`masking_utils.py:1571–1614`）。両者の大きい方を重みと状態に加えた。
CUDA、作業領域、残差、allocator の余裕は仮定であり、実測上限は未確認。
巨大な全 head のスコア行列を作る math SDPA は無効にする。
1,024 から開始し、S2 で割当量・予約量と LSF の GPU ピークを照合する。

## meiji-ia での実行

リードが [接続・コード同期](../../../../.agents/skills/tennis-meiji-ia/references/setup.md) と
[環境構築](../../../../.agents/skills/tennis-meiji-ia/references/environment.md) に従い、
統合 commit の環境を専用ルート `/hpc_share/$USER/qwen4-4891` に用意する。
`10ddbc08b` とは `uv.lock` が異なる。#4759 の環境で bootstrap・投入しない。
[ジョブ内](../scripts/meiji/job.sh) では `/hpc_share/$USER/` 下の
`m5-4759/{m5-overlay,linear-kernel}` と `eval-3388/cache/hf` のみを読み取り利用する。
これらがない場合や GPU 用 Torch・拡張の組合せが合わない場合は停止する。
実行は 1 本ずつ、#4891 全体で 40 GPU 時間、2027-01-04 まで。残予算を投入前に確認する。

### 入力を用意する

[Drive の接続・転送](../../../../.agents/skills/tennis-drive/references/commands.md) に従い、
各側で非公開設定を選ぶ。以後の例は Bash で、各 checkout のルートから実行する。
転送には空き容量と未使用の宛先を確認し、出力 JSON の ID と検証結果を保管する。

```bash
# WSL
export RCLONE_CONFIG="$HOME/.config/tennis-lab/rclone-drive.conf"
drive=(.venv/bin/python .agents/skills/tennis-drive/scripts/drive.py --timeout-seconds 14400)
"${drive[@]}" quota
staging="$(mktemp -d)/4891-match001-v1"
.venv/bin/python -m src.tasks.mono_scene_fm.features.transfer --data data stage "$staging"
"${drive[@]}" upload "$staging" staging/4891-match001-v1 --verify
```

`stage` は入力 manifest・NPZ 220 件・動画 220 件だけを複製し、
コピー先で SHA-256 を検査する（計 441 ファイル、約 2.30 GiB）。

```bash
# meiji-ia の CPU ジョブ内。統合済み commit の checkout で実行
set -euo pipefail
umask 077
export TENNIS_MEIJI_IA_ROOT="/hpc_share/$USER/qwen4-4891"
source .agents/skills/tennis-meiji-ia/scripts/remote/env.sh --job
export CUDA_VISIBLE_DEVICES='' RCLONE_CONFIG="$HOME/.config/tennis-lab/rclone-drive.conf"
drive=(python .agents/skills/tennis-drive/scripts/drive.py --timeout-seconds 14400)
data="/hpc_share/$USER/data/4891-match001-v1"
"${drive[@]}" download staging/4891-match001-v1 "$data" --verify
python -m src.tasks.mono_scene_fm.features.transfer --data "$data" verify-inputs
```

### 排他ジョブを段階ごとに投入する

[投入・監視](../../../../.agents/skills/tennis-meiji-ia/references/jobs.md) に従う。
サーバー上の対象 commit の作業場所で、まず `plan` で引数を確認する。
[submit.sh](../scripts/meiji/submit.sh) は HEAD の完全 SHA を共通ランナーに渡す。
投入直前に `nvidia-smi` と `bjobs -u all -q gpu` を確認し、使用中は待つ。
LSF の `gpu`、`num=1:mode=exclusive_process:j_exclusive=yes`、
`--cpus 1 --mem 192G --gpu-wait 15m` を使う。

```bash
entry=src/tasks/mono_scene_fm/scripts/meiji/submit.sh
version=m001-qwen4-v1
bash "$entry" plan s0 "$version" 1024
bash "$entry" submit s0 "$version" 1024
```

各回の `completed`、ログと `summary.json` を照合してから、最後のコマンドの
`s0` を次の段階名に替えて個別に投入する。表の時間は LSF 上限で、所要時間の実測ではない。

| 順序 | 上限（分） | 確認内容 |
|---|---:|---|
| `s0` | 30 | 全入力の SHA、保存先の排他的 rename、A100、Torch 2.15、Transformers 5.27.1、FLA・conv の実装、33 shard を含む固定版 SHA、凍結と配置 |
| `s1` | 45 | 最短 cam0 の先頭 64 枚。一括・分割の差、QSA の一致率、秒とメモリ。許容差は未設定のため実測値をリードが確認する |
| `s1diag` | 60 | S1 の差の診断。下記の一括・分割と対照実験を 1 ジョブで行う。原因が判明するまで S2 以降を保留する |
| `s2` | 90 | 最短 `clip_057` と最長 `clip_035` の cam0 全長。トークン数、メモリ、所要秒、2 例の保存・再読込 |
| `all` | 300 | 同条件で S2 を再利用し、全 220 例を照合して manifest SHA-256 を報告 |

計画上は smoke 合計 2〜3 時間、全例 2〜5 時間。#4759 の短系列からの外挿には
全長の QSA 計算や毎ジョブの 105.84 GiB 超の読込が含まれないため、S2 で見直す。
OOM 時は解像度・fps・長さを変えない。分割長や commit を変えた場合は新しい版を選び、S1 から比較し直す。

```bash
# WSL。run は各投入時の run_id
.venv/bin/python scripts/meiji_ia.py status --via auto --run-id "$run"
"${drive[@]}" download "outputs/mono_scene_fm/generate/qwen4-$stage/$run/summary.json" \
  "./$run-summary.json" --verify
```

進捗・ログは `operations/meiji-ia/mono-fm-4891/<run-id>/` へ周期同期し、
終了時に `run_with_outputs.sh` が要約を転送する。中断時は
[復旧手順](../../../../.agents/skills/tennis-meiji-ia/references/recovery.md) に従い、
旧 LSF の終端を確認して `bash "$entry" submit all "$version" 1024 "$run"` で
同一条件の新しい attempt を作る。途中で止まった例は先頭から処理する。
作業中の一時領域や破損例を完成品として採用しない。

### S1 の差を診断する

```bash
entry=src/tasks/mono_scene_fm/scripts/meiji/submit.sh
bash "$entry" plan s1diag m001-qwen4-v1 1024
bash "$entry" submit s1diag m001-qwen4-v1 1024
```

[diagnostics.py](diagnostics.py) は S1 と同じ `clip_057` cam0 先頭64枚、11,028 トークンを使う。
重みの照合・読込は 1 回、forward は計 13 回。層ごとの出力は hook で CPU に移し、
抽出用の版ディレクトリには書き込まない。
上記の回収手順で `stage=s1diag` と指定する。`summary.json` の `diagnostic` 以下を読む。

| `comparisons` のキー | 比較対象と見方 |
|---|---|
| `split_1024` | S1 の再測定。`embeddings` は動画挿入後、`layers[0..39]` は各層の4枝を連結した出力。`attention` と `ple` はそれぞれの演算直後。`all_tokens` は最終混合後、`video` は映像位置のみ |
| `split_2048`, `split_4096` | 境界を移すと誤差の位置も移るか。`positions_equal` と `ple_ids_equal` は M-RoPE と PLE に渡す ID の一致 |
| `repeat`, `one_ulp` | 一括の再実行、一括の LM 入力の各成分を BF16 で隣接する値へ動かした場合（符号は seed 4891 で固定） |
| `packed_flash` | 一括の Efficient (`packed_base`) と Flash の比較。任意マスクを Flash に直接渡せないため、両者で同じ方法で選択済み KV を元の位置順に集める。先頭 2,048 個は通常の因果 attention。両者とも指定 backend 限定で、視覚側も切り替わる。`packed_base` は通常の一括との差も示す |
| `fixed_qsa` | 分割側の各 indexer の出力を一括の同じ絶対位置の選択で置き換える。未完成群も含む。`qsa_recall` は置換後で、1 になる |
| `same_embeddings`, `isolated` | 前者は LM 入力を一括とそろえる。後者はさらに各層への入力を一括の値に戻し、当該層の cache を維持して前層からの誤差伝播を除く |
| `torch_split` | 一括 (`torch_full`) と分割の GDN・PLE 畳み込みをともに参照実装に固定。元の経路が同じでも、入力の stride による影響を調べる |

各比較の `reference` は基準の実行名。`runs.<実行名>` に所要秒、ピークメモリ、
実際の backend 指定と `convolutions` を記録する。[diagnostic_kernels.py](diagnostic_kernels.py)
で参照実装の `F.conv1d` 呼出しを観測し、層・開始位置・形・stride・dilation・実装を残す。
PLE は dilation 3 のため通常も参照実装になる。`different_conv` は一括と 1,024 分割の経路差、
`prefix_matches` は次の畳み込みに前区間末尾の必要な値がそのまま渡ったかを示す。

層番号とトークン位置は 0 始まり。`first_changed_layer` は最初の非ゼロ差、
`first_low_cosine_layer` は平均 cosine が初めて 0.99 を下回る層で、探索の目安に使う。
`split_1024` の各層と `all_tokens` に `cosine_by_token` と `max_abs_by_token` を収録する。
`first_chunk.changed_tokens` が 0 なら最初の区間は一致。`mean_cosine_64` と `max_abs_64` の
要素 i は位置 64i からの最大64個で、1,024 境界の直前と直後は要素 15 と 16 に当たる。

- 一括同士の摂動でも分割と同程度に崩れ、`isolated` の境界に段差がなく、
  `fixed_qsa` で改善すれば丸めと QSA 選択による増幅を支持する。
- `isolated` の特定層で境界に沿った急落が続く場合や、ID・畳み込み履歴が異なる場合は
  履歴の不整合を調べる。先頭区間の差だけで後続区間の履歴欠落は除外できない。
  選択固定後も差が残る場合は MoE の離散選択などもあり、二択を即断しない。

### 特徴を回収する

特徴は抽出ホストのローカル XFS に保存し、30 日間アクセスがないと削除されることがある。
全例が確定したら同じホストから Drive へ転送し、照合を終えてから本番学習に進む。
抽出ホストの checkout ルートで `bash src/tasks/mono_scene_fm/scripts/meiji/save_features.sh plan "$version"` を確認し、`plan` を `submit` に替える。
CPU ジョブが `/hpc_share/$USER/data/mono_scene_fm_features/<版>` と Drive の `outputs/mono_scene_fm/features/<版>` に控えて照合する。以下は旧保存先の手動例。

`all` の `summary.json` にある `manifest_sha256` を両側の `digest` に設定する。
Drive の転送は GPU を解放してから行う。入力時と同じ側ごとの環境変数・`drive` 配列を使う。

```bash
# meiji-ia の抽出ホスト上の CPU ジョブ内
version=m001-qwen4-v1
features=$(python -m src.tasks.mono_scene_fm.features.paths "$version")
python -m src.tasks.mono_scene_fm.features.transfer --data "$data" verify-features "$features" "$digest"
"${drive[@]}" upload "$features" "data/mono_scene_fm_features/$version" --verify

# WSL。回収先は十分な空きがある未使用のディレクトリ
version=m001-qwen4-v1
"${drive[@]}" download "data/mono_scene_fm_features/$version" "$recovered" --verify
.venv/bin/python -m src.tasks.mono_scene_fm.features.transfer --data data verify-features "$recovered" "$digest"
```

回収検査は入力 manifest と NPZ を基準に版・全例のメタデータ・特徴本体の SHA-256 と形を再照合する。
