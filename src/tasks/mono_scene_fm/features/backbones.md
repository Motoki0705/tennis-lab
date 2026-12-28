# E004・E005 の特徴抽出

[実験表の sources](../configs/experiments.json) を [backbones.py](backbones.py) で読み、
[学習側の契約](../training/README.md#特徴-manifest-の契約) に従う。
`revision` 未指定の映像モデルは公式コードの commit、`dim` 未指定の DA3 は
2,048 を使い、実出力も照合する。既存の [Qwen4](README.md) は従来の版と手順で扱う。

## 保存量と時間

BF16 本体の十進 GB。最大は `clip_035` の **1 視点**（1,056 枚）。4 視点の合計はその 4 倍。
全体 74,224 枚、2 枚単位では 37,176 時刻、段階 1 は 16,560 枚、8,292 時刻。

| 選択名 | 版 | 時間刻み | 行×列×次元 | 32 例 | 全 220 例 | 最大 |
|---|---|---:|---|---:|---:|---:|
| q35 | m001-qwen35-4b-v1 | 2 | 14×24×2560 | 14.26 | 63.95 | 0.91 |
| q38 | m001-qwen38-27b-v1 | 2 | 14×24×5120 | 28.53 | 127.91 | 1.82 |
| dinov3 | m001-dinov3-l-v1 | 1 | 28×48×1024 | 45.58 | 204.30 | 2.91 |
| vjepa | m001-vjepa21-g-v1 | 2 | 28×48×1664 | 37.09 | 166.28 | 2.36 |
| da3 | m001-da3-l-v1 | 1 | 32×54×2048 | 117.21 | 525.35 | 7.47 |
| 既存 Qwen4 | m001-qwen4-v1 | 2 | 14×24×2048 | 11.41 | 51.16 | 0.73 |

- 3 系は各 12,799,556 トークン。4B で 2,370 tok/s なら 1.50 時間、27B で 1,000 tok/s なら 3.56 時間。
  映像 3 種で段階 1 の 1 時間を均等に使う場合、各 13.8 枚/s が必要。その速度なら各 220 例は 1.49 時間。
  いずれも準備、検証、転送、probe を含まない条件付き見積もり。実測は smoke 後に更新する。
- 手元 CPU 1 スレッド、温かいファイルキャッシュで 176 MB の DINOv3 相当を 5 回読み、中央値は
  mmap 開始 0.44 ms、全要素のコピー 104 ms（1.69 GB/s）、SHA-256 を含めて 234 ms（0.75 GB/s）。
  サーバーでは標準出力の `verify_gb_per_s` で SHA とヘッダー検査の速度を確認する。
- XFS の空きを毎回確認する。まず Qwen4 の控えを検証し、4B、27B と順に抽出・学習する。
  E005 は 3 種の 32 例（計 199.88 GB）を測り、既存 Qwen4 も同じ probe で比較する。
  その後は選外の部分版、学習済みの版の順に、控えが照合済みのものだけリードがローカルから退避できる。
  上位 2 つを 1 版ずつ完成させる。前回の空き 586 GB なら DA3 の全例は単独で扱う。
  DINOv3 と V-JEPA の連結を行う場合は 370.58 GB。DA3 との連結には格子の調整が必要。

## A100 での実行

[meiji-ia の準備と入力配置](README.md#meiji-ia-での実行) と同じ checkout、固定 venv、
入力 `/hpc_share/$USER/data/4891-match001-v1` を使う。学習用の教師を開かない。
DINOv3 の submodule が対象 commit で初期化されていることと、下記のキャッシュを確認する。

```bash
# サーバーの CPU ジョブ内で各 1 回。既存の venv にインストールしない
export TENNIS_MEIJI_IA_ROOT="/hpc_share/$USER/qwen4-4891"
source .agents/skills/tennis-meiji-ia/scripts/remote/env.sh --job
s=src/tasks/mono_scene_fm/scripts/meiji
bash "$s/prepare_features.sh" fla
bash "$s/prepare_features.sh" vjepa
bash "$s/prepare_features.sh" da3
```

- Qwen は `/hpc_share/$USER/eval-3388/cache/hf` と `/hpc_share/$USER/m5-4759/m5-overlay`
  （Transformers 5.27.1）を読み取り専用で使う。Torch 2.15.0 と同じ環境の
  `$TENNIS_MEIJI_IA_ROOT/cache/fla-0.6.2` に [flash-linear-attention](https://pypi.org/project/flash-linear-attention/0.6.2/#files)
  と [fla-core](https://pypi.org/project/fla-core/0.6.2/#files) の wheel を
  [固定 SHA](../scripts/meiji/fla-requirements.txt) で入れる。依存更新なし。畳み込みは PyTorch 標準でよい。
- 映像用の重みは `$TENNIS_MEIJI_IA_ROOT/cache/encoders/` の `.pth`、`.pt`、`.safetensors` を
  SHA-256 で識別する。追加の公式コードは `cache/encoder-code/{vjepa,da3}` へ取得し、commit と未変更を確認する。
  リポジトリのライセンスと著作権表示を保つ。下記の固定版以外は読み込まない。

LSF の GPU を予約する前に、ログインノードの統合済み checkout で対象モデルを 1 つずつ検証する。
`q35` は 4B、`q38` は 27B。smoke と全例抽出には同じ記録を使える。

```bash
export TENNIS_MEIJI_IA_ROOT="/hpc_share/$USER/qwen4-4891"
s=src/tasks/mono_scene_fm/scripts/meiji
bash "$s/prepare_features.sh" q35
bash "$s/prepare_features.sh" q38
```

- [CPU 検証](weight_check.py) は 2 並列で隠しファイルを含む全ファイルの SHA-256 を計算する。
  1 段目のリンク名は LFS なら SHA-256、Git 管理ファイルならヘッダー込みの Git blob ID と照合する。
  2 段目の共有先の名前はハッシュ照合に使わない。
- `$TENNIS_MEIJI_IA_ROOT/cache/verified-weights/<選択名>-<revision>.json` に検証時刻・commit・ファイルごとの記録を保存する。
  GPU 側はファイルの一覧、リンク、実体のパス・サイズ・mtime_ns・inode・ctime_ns を照合する。
  記録の欠落や不一致で停止したら、変更理由を確認してから CPU 検証をやり直す。GPU 側で重みの SHA は再計算しない。
- `identity.weights_sha256` と `identity.model_files_sha256` は従来どおりで、`identity.weights_preverified` が真になる。
  `summary.json` の `weight_verification` に検証時刻・検証時の commit・記録の SHA-256 を残す。
  検証時刻は特徴版の同一性に含めない。27B の速度判定は抽出と同じ commit の smoke を使う。

```bash
# サーバーの統合済み checkout。計画を確認し、各段階は 1 本ずつ投入
s=src/tasks/mono_scene_fm/scripts/meiji
name=q35
stage=smoke
bash "$s/submit.sh" plan   "$stage" "$name"
bash "$s/submit.sh" submit "$stage" "$name"
```

LSF は排他 GPU 1 枚、1 CPU、192G、`--gpu-wait 15m`。再開は同一 commit と版で末尾に前回の run ID を足す。
各回の結果は `outputs/mono_scene_fm/generate/<選択名>-<段階>/` に対応する run の `summary.json` で見る。
前のジョブの終了と結果を確認してから次の段階に進む。

| 段階 | 上限 | 内容 |
|---|---:|---|
| `smoke` | 45 分 | 最短 2 本の cam0（057 の 143 枚と 051 の 151 枚）。特徴は公開しない |
| `subset` | 60 分 | E005 の train 16 と val 16。各 split で整列した clip を 11 個おき、3 個おきに取り全 4 視点を使う |
| `extremes` | 60 分 | 必要な場合に学習時間の試験用 057 と 035 の cam0 を追記 |
| `all` | 240 分 | E004 または E005 の上位 2 種。既存例を照合し残りを追記。220 例で manifest を確定 |

`subset` を照合後、既存の `bash "$s/submit_fm.sh" plan probe configured match001-v1 e005-dinov3-fm`
を確認し、`plan` を `submit` に替えて実行する。ほかは `e005-vjepa-fm`、`e005-da3-fm`、`e003c`。
[学習手順](../training/README.md) に従い、上位 2 種を決めてから全例に進む。

### Web の特徴

[E026 の Web 入力](../README.md#e026-の-web-入力) 34 本は、試合の `m001-vjepa21-g-v1` と同じ設定で `web34-vjepa21-g-v1` に抽出する。

```bash
bash "$s/submit.sh" submit e026 vjepa   # 再開は末尾に前回の run ID
```

重み・分割・実行環境などの識別情報が試合の版と違えば、最初の1本の前に停止する（commit の違いは許す）。
学習時にも同じ照合をする。試合の版がローカル XFS に必要。Drive への控えは対象外なので、消えたら抽出し直す。

## smoke の読み方

- `examples[].comparison` で全体と各層の最大絶対差、平均・最小 cosine を見る。
  Qwen3 系は `split`（1,024 分割）、`one_ulp`（一括の入力を BF16 1 刻み動かす）、
  `isolated`（一括の各層入力を再生し cache を保持）を一括と比較する。
  `positions_equal`、`input_check` は真が必須。`isolated` でも区切りから急にずれる場合は履歴を調べる。
  `split` だけが崩れ、`one_ulp` と同程度なら丸めの増幅が候補になる。
- `gdn.calls` と `gdn.probe` は FLA 実呼出数と先頭 256 トークンでの逐次 PyTorch との出力・最終状態差、
  初回コンパイル込みの秒数と再実行・逐次の秒数。FLA が解決できない場合や未使用なら停止。
  SDPA は CUDA でマスクなしは Flash、ありは efficient のみ許可する。`sdpa_calls` は成功時の実呼出数。
- 映像モデルは非因果なので同じ画像バッチ・動画窓で全キーを維持し、query だけを 1,024 個に区切る。
  `by_window[].layers` で層ごとの差、`all_tokens` で採用した全格子の差を確認する。
  V-JEPA の `overlap` は異なる窓で同じ時刻を見た差で、数値同値性の判定から分ける。
- `control_peak_bytes` は比較中、`peak_allocated` と `peak_reserved` は hook を外した本番経路。
  `tokens_per_s` は LM なら全トークン、映像なら採用格子の全マスを数える。
  `estimated_220_forward_hours` は短い 2 本からの単純外挿で、長い動画の密な attention は割高になる。
  27B が 1,000 tok/s 未満なら停止し、同一 commit で合格するまで抽出を拒否する。
  2,048 / 4,096 への変更は VRAM と差を再測定してから判断する。

## 保存、控え、復元

例ごとに `features.safetensors`、`meta.json`、`meta.sha256` をローカル XFS に排他的に公開する。
読み込みを 1 例先行し、直前の保存と検証を別スレッドで行う。版、入力、SHA、shape が異なれば停止する。
`/var/tmp` は 30 日間利用がないと消えうるため、GPU 解放後に同じホストから正本を `/hpc_share` に移し、
全例確定後は [Drive 回収](README.md#特徴を回収する) と照合を終えてから本番学習に進む。

```bash
# 抽出ホストの CPU ジョブ。stage と digest は該当 run の summary.json に合わせる
version=m001-dinov3-l-v1
stage=subset  # subset と extremes は version_sha256、all は manifest_sha256
data="/hpc_share/$USER/data/4891-match001-v1"
xfs=$(python -m src.tasks.mono_scene_fm.features.paths "$version")
share="/hpc_share/$USER/data/mono_scene_fm_features/$version"
transfer=(python -m src.tasks.mono_scene_fm.features.transfer --data "$data")
"${transfer[@]}" copy-features "$stage" "$xfs" "$share" "$digest"
# all 確定後。Drive 配列は Qwen4 の手順を参照
if [[ $stage == all ]]; then
    "${transfer[@]}" verify-features "$share" "$digest"
    "${drive[@]}" upload "$share" "data/mono_scene_fm_features/$version"
fi
```

復元は `copy-features` の `"$xfs" "$share"` を逆順にする。部分版は同じ段階の指定で転送する。
コピーは既存ファイルを照合し、未作成ファイルだけを一時ファイルから排他的リンクで追加する。
全件 manifest は最後に置く。NFS への抽出先切替や自動削除は行わない。

## ローカル RTX 5060 Ti で 4B のみ確認する

WSL の worktree で固定 revision を通常の HF cache に用意する。`prepare_features.sh local` は CPU で
4B と 2 wheel を取得し、ローカルの専用 cache に 4B の事前検証記録を作る。`../lead-4759-qa-expand/outputs/{m5-overlay,hf/hub}` は読み取りのみ。
リードが [共有キュー](../../../../.agents/skills/training-queue/SKILL.md) から実行する。

```bash
s=src/tasks/mono_scene_fm/scripts/meiji
bash "$s/prepare_features.sh" local
export TRAINING_QUEUE_DIR="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/.training_queue"
run="q35-smoke-$(git rev-parse --short HEAD)-1"
bash .agents/skills/training-queue/scripts/training_queue.sh add \
    "bash $s/feature_env.sh local outputs/mono_scene_fm/generate/$run" \
    --name "$run" --provider codex --session "$CODEX_THREAD_ID" --issue 4891 \
    --idempotency-key "4891/$run" --resource all --estimate-seconds 2700
```

## 使用する出力と出典

- [Qwen3.5 の実装](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py)
  で M-RoPE を全系列で作り、GDN の再帰・畳み込みと full KV を同一 DynamicCache で継承する。
  映像と user メッセージは共通、非思考・生成接頭辞なし。`identity.prompt` に公式テンプレートの差を残す。
  Qwen4 は system 文と外側の区切りがあり、最初の映像位置は 24、3 系は 10。全 shard の SHA は CPU で、キーは読み込み時に照合する。
  生成しないため `mtp.*` は除外し、LM head を呼ばない。4B の共有埋め込みは同一性を検査する。
- 映像 3 種は RGB を 255 で割り、平均 (0.485, 0.456, 0.406)、標準偏差 (0.229, 0.224, 0.225) で正規化する。
  正方形化、切り抜き、間引きなし。[DINOv3](https://github.com/facebookresearch/dinov3/blob/4add255125e6cbf446c6a43c5f3028aa41b63648/LICENSE.md)
  は既存ローダーの `x_norm_patchtokens` を使う。
- [V-JEPA 2.1](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/src/hub/backbones.py#L192-L260)
  は Meta の公式 `target_encoder` の最終正規化後。64 枚窓を 32 枚ずらし、中央 32 枚を残し両端は端まで採用する。
  末窓は短縮し、奇数の最後だけ [公式の画像経路](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/app/vjepa_2_1/models/vision_transformer.py#L235-L267)
  に通す。複製・黒埋めなし。`windows` は窓と採用区間の各始端・終端（終端を含まない）。
  [Meta のライセンス表記](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/LICENSE) を保持する。
  重みの SHA はサーバー計測値。S3 の ETag `0389612716b4526fcf338d225df87e75-3605` と一致し、配布元との照合は済み。
- [DA3-LARGE-1.1](https://huggingface.co/depth-anything/DA3-LARGE-1.1/blob/main/config.json)
  は 756×448 に縮小し 1 枚 1 視点、最終ブロックの local/global 連結を使う。
  [公式コード](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/41736238f5bced4debf3f2a12375d2466874866d)
  の [モデル表](https://github.com/ByteDance-Seed/Depth-Anything-3#model-zoo) は重みを CC BY-NC 4.0、
  [配布カード](https://huggingface.co/depth-anything/DA3-LARGE-1.1) は Apache-2.0 と表記する。
  本件は非商用研究に限定し、再配布は行わない。
