# Event VLM Thinking-Mode GRPO (`src/tasks/event_vlm/rl`)

`Qwen/Qwen3.5-4B`（M2）向けに、混合データセット（A1 接触分類 train 3,349 件＋明治 DB 由来 12 種動画 QA `train_balanced` 1,698 件＝計 5,047 件）上で **思考あり GRPO（`enable_thinking=True`）** を実行するための学習・マージ基盤です。

## 主な特徴

- **事前エンコード済み視覚キャッシュの再利用**: `#3696` の `m2-mixed-3696-prepared`（`vision/`・`tool_call/`）をそのまま読み込み、各プロンプトの末尾を厳密検証の上で `<|im_start|>assistant\n<think>\n\n</think>\n\n` から `<|im_start|>assistant\n<think>\n` へ変換する（不一致時は即エラー）。
- **ラウンド内の対数確率の共有** — vLLM で得た $G$ 件の完了を使い、凍結参照方策とロールアウト時の方策の対数確率をラウンドごとに事前計算して各 PPO epoch で再利用する。
- **追加 VRAM ゼロの参照方策 $\pi_{\text{ref}}$**: ベース重み（未学習 M2 またはマージ済み混合 SFT `epoch-01`）を凍結し、新規 LoRA（`dropout=0.0`）を装着することで、`model.disable_adapter()` により追加 VRAM なしで $\log \pi_{\text{ref}}$ を算出する。
- **出力位置のみの `lm_head` 射影**: 248,320 語彙への射影を完了トークン位置だけに限定し、融合 `-F.cross_entropy` でメモリ使用量を抑える。
- **統合階層報酬（`[0.0, 1.0]`）**: A1 接触分類（`submit_contact` XML）および DB QA 12 問種（`score_answer`）を単一の決定論的ルールで採点し、`</think>` 閉じ・打ち切りペナルティ・空思考割引（`-0.05`）を統一適用する。
- **Clip-Higher + Schulman k3 KL**: $\epsilon_{\text{low}}=0.20, \epsilon_{\text{high}}=0.28$、k3 KL 正則化、zero-variance group スキップ、Dr.GRPO 型の全有効トークン正規化を採用。

## チャンク同期 vLLM ラウンド

`m2-thinking-grpo.json` は 1 ラウンドあたり最大 256 プロンプト、各プロンプト 8 生成、1 ステップあたり 16 プロンプト、`ppo_epochs=2` を指定する。5,047 件で 1 epoch は 20 ラウンド、632 ステップになる。設定の 2 epoch を完走すると 40 ラウンド、1,264 ステップになる。下の `--max-epochs 1` は 2 epoch 分の学習率スケジュールを使い、比較対象の `epoch-01` で停止する。2 epoch を回す場合はこの引数を外す。

`meiji-ia` の LSF 排他 GPU ジョブ内で、同じ checkout と Hugging Face キャッシュを各工程から参照する。`TRAIN_PYTHON` には学習用 Python、`VLLM_PYTHON` には vLLM 環境の Python を指定する。各ラウンドの `plan.json` が重み・アダプタと順序付き視点 ID を固定し、学習前に `rollouts_manifest.json` と `rollouts.jsonl` を照合する。

旧 #3696 の `m2-mixed-3696-prepared` を使う場合は、キャッシュが固定している `train_balanced` JSONL と映像を v2 バンドルにする。その v2 マニフェストの SHA-256 を `plan-round` と `rollout-vllm` に渡し、`rollout-vllm` に `--allow-repacked-v2-bundle` を付ける。v2 バンドルで作成したキャッシュには作成時のバンドルと SHA-256 を渡す。 [バンドルの作成手順](../db_qa/README.md#混合-sft-と-vllm-評価の映像バンドル)

```bash
set -euo pipefail
train_python=${TRAIN_PYTHON:-.venv/bin/python}
vllm_python=${VLLM_PYTHON:?}
hf_cache="$TENNIS_MEIJI_IA_ROOT/cache/hf"
commit=$(git rev-parse HEAD)
common=(
  --config src/tasks/event_vlm/rl/m2-thinking-grpo.json
  --prepared-inputs "$TENNIS_MEIJI_IA_ROOT/inputs/m2-mixed-3696-prepared"
  --prepared-sha256 "$MIXED_PREPARED_SHA256"
  --inputs "$TENNIS_MEIJI_IA_ROOT/inputs/train"
  --manifest-sha256 "$A1_TRAIN_MANIFEST_SHA256"
  --db-qa-jsonl "$DB_QA_TRAIN_BALANCED_JSONL"
  --cache "$hf_cache"
)

run_chunked() {
  local run_dir=$1
  shift
  local plan_json plan_file round_dir rollouts checkpoint checkpoint_sha256
  while :; do
    plan_json=$("$train_python" -u -m src.tasks.event_vlm.rl plan-round \
      "${common[@]}" "$@" --db-qa-bundle-sha256 "$DB_QA_V2_BUNDLE_SHA256" \
      --output "$run_dir" --max-epochs 1)
    if jq -e '.done' <<< "$plan_json" >/dev/null; then
      break
    fi
    plan_file=$(jq -er '.plan_file' <<< "$plan_json")
    round_dir=$(jq -er '.round_dir' <<< "$plan_json")
    rollouts=$(jq -er '.rollouts_file' <<< "$plan_json")

    "$vllm_python" -u -m src.tasks.event_vlm.rl rollout-vllm \
      "${common[@]}" --db-qa-bundle "$DB_QA_V2_BUNDLE" \
      --db-qa-bundle-sha256 "$DB_QA_V2_BUNDLE_SHA256" --allow-repacked-v2-bundle \
      --plan-file "$plan_file" --output "$round_dir"

    "$train_python" -u -m src.tasks.event_vlm.rl train-round \
      "${common[@]}" "$@" --plan-file "$plan_file" --rollouts "$rollouts" \
      --output "$run_dir" --commit "$commit" --checkpointing full
  done

  checkpoint=$(jq -er '.latest_checkpoint' "$run_dir/round_state.json")
  checkpoint_sha256=$(sha256sum "$checkpoint/checkpoint.json" | cut -d ' ' -f 1)
  "$train_python" -u -m src.tasks.event_vlm.rl merge-adapter \
    --model M2 --cache "$hf_cache" "$@" --checkpoint "$checkpoint" \
    --checkpoint-sha256 "$checkpoint_sha256" --output "$run_dir/merged/${checkpoint##*/}"
}
```

共通の Bash 関数を定義し、各 Run のコマンドを個別のジョブで実行する。`jq` はプランと再開状態からファイルパスを読み取る。

### Run A — 混合 SFT epoch-01 起点

```bash
run_chunked "$RUN_A_DIR" \
  --base-checkpoint "$TENNIS_MEIJI_IA_ROOT/preparation/mixed-3696/merged/epoch-01"
```

### Run B — 未学習 M2 起点

```bash
run_chunked "$RUN_B_DIR"
```

学習の保存先 `RUN_A_DIR` と `RUN_B_DIR` は別に指定する。ロールアウトは計画からベース・直前のアダプタ・ラウンド番号を取得する。同じラウンドを再生成する場合は、そのラウンドの `plan.json` に指定された出力先を使う。

## Drive への再送

`train-round` に `--drive-output "$DRIVE_RUN_DIR"` を追加すると、既定で 2 ラウンドごと、および epoch 終了時にチェックポイントと再開状態を送る。転送に失敗したラウンドはローカルの `round_state.json` まで保存されているため、同じ run と転送先を指定して再送できる。`RCLONE_CONFIG` を設定してから実行する。

```bash
"${TRAIN_PYTHON:-.venv/bin/python}" -m src.tasks.event_vlm.rl sync-drive \
  --run-dir "$RUN_DIR" --remote-dir "$DRIVE_RUN_DIR"
```

再送は最新ラウンドのチェックポイントと進捗を検証し、転送が完了すると `drive_synced: true` を記録する。`--round-index` で再送対象の最新ラウンド番号を 0 始まりで照合できる。

## #4451 — 混合 SFT epoch-03 起点の 5120 token

[5120 token の設定](m2-thinking-grpo-5120.json) は #4018 の 1 epoch と同じ 20 ラウンド、632 step で停止する。学習率には 1,264 step のスケジュールを使う。参照と旧方策の系列を最大4本、更新時の系列を最大2本に分ける。各系列の有効トークンに対する損失を加算し、更新単位の全有効トークン数で勾配を割る。

workload は epoch-03 の統合重み、混合 train のキャッシュ、A1 リリース、DB QA の v1 バンドルを照合する。v2 に移す際は v1 の JPEG バイト列を保持し、v2 マニフェストに元の `train_balanced` を結び付ける。準備結果を `inputs.json` に保存する。

`meiji-ia` の Bash で [LSF の投入手順](../../../../.agents/skills/tennis-meiji-ia/references/jobs.md#投入) に従い、完全な commit SHA を指定する。

```bash
scripts=.agents/skills/tennis-meiji-ia/scripts/remote
workload=src/tasks/event_vlm/rl/meiji_ia_4451.sh
bash "$scripts/submit.sh" --session grpo-4451 --issue 4451 --provider codex \
  --commit "$commit" --cpus 1 --mem 64G \
  --outputs outputs/event_vlm/rl/m2-thinking-grpo-4451-pilot \
  -- bash "$scripts/run_with_outputs.sh" bash "$workload" pilot
```

試行は 48 問ずつの2ラウンド。2ラウンドとも更新があり、有限な KL と保存した LoRA の読み込みを確認できたら、本学習は `--outputs outputs/event_vlm/rl/m2-thinking-grpo-4451` と末尾の `train` を指定して投入する。本学習は epoch-03 から開始し、各ラウンドの checkpoint を Drive へ同期する。中断時は元のジョブが終端であることを確認し、`submit.sh --resume-of "$previous_run_id"` と workload 引数 `train "$previous_drive_output_uri"` で再開する。URI を空文字で渡すと、新規学習に切り替えずに準備の前に停止する。復元先に `run.json`、`updates.jsonl`、`round_metrics.jsonl`、`round_state.json`、`checkpoints/` のどれかがあれば、何も書かずに停止する。

更新対象トークンの未丸め `kl_mean` が `reference_reset_kl_threshold=9` を初めて超えた step を記録する。次のラウンドでは、直前の checkpoint の LoRA を固定参照として使う。vLLM と学習の開始方策も同じ checkpoint の LoRA を使うため、切替ラウンドの計算済み参照・旧方策 logp は共用する。以降は固定参照の LoRA を読み込んで参照 logp を計算し、学習中の LoRA を使って旧方策・更新時の logp を計算する。

切替時は Adam のモーメントと Adam 内部のカウンタを初期化し、学習率・scheduler・学習の step を checkpoint から引き継ぐ。最初の有効な更新で `kl_mean` の絶対値が 0.05 を超えた場合は更新前に停止する。切替ラウンドの全群が zero-variance なら、参照と Adam の初期化を保存し、`reference_state.unverified_reset` に切替を残す。この確認は、後のラウンドの最初の有効な更新で同じ上限を使って行う。旧版からは `reference_reset_kl_threshold` の追加だけを許し、再開時に一度切り替える。`run.json` の `legacy_prefix` には旧版の commit、完了ラウンド、checkpoint の SHA-256 を残す。移行を再試行するときは、保存済みの `legacy_prefix` を再開状態と照合して引き継ぐ。切替後の checkpoint には固定参照の LoRA、照合用 SHA-256、由来ラウンド、直近の切替と次回の判定を保存する。`round_state.json` にも同じ参照の来歴と判定を保存する。

`round_metrics.jsonl` は各ラウンドの生成を一度ずつ集計し、KL は全 PPO pass の更新対象トークンで平均する。zero-variance の内訳は全報酬1、全報酬0、同値の部分報酬。打ち切り判定を含む学習時の `think_closed_rate` と、打ち切り前に正しい思考終端が出た割合 `thinking_end_tag_rate` を記録する。生成時間は `rounds/round-*/rollout_stats.json`、GPU 全体のサンプルピークは LSF の運用記録 `gpu.csv` に残る。

各ラウンドの `reference` は参照の由来を示し、`source_round=0` は初期の混合 SFT epoch-03 を表す。`reference_reset` には切替ラウンドと、閾値による切替ならきっかけの step と KL を記録する。`initial_reset_kl` は切替後の最初の有効な更新の値で、その更新があったラウンドの行に記録する。

終了時の LoRA は `checkpoints/epoch-01/adapter/`、BF16 統合重みは `merged/epoch-01/` に保存する。`load_verification.json` に SHA-256 と重みの読み込み結果を記録する。LoRA は照合済みの混合 SFT epoch-03 をベースに PEFT で読み込む。統合重みは Hugging Face の `AutoModelForImageTextToText.from_pretrained` で読み込み、評価 CLI に渡す場合は統合ディレクトリ単体の digest を `--expected-model-files-sha256` に指定する。

## 小規模実行

直接 Hugging Face 経路の `train` は、小規模・非 vLLM の実行向けで `ppo_epochs=1` 専用。複数の PPO epoch を使う設定は上のラウンド手順で実行する。

## 制約

- `train` 分割のみを受け付ける（`val`・`test` は `require_training_split` で即拒否）。
- 学習後のチェックポイントは `python -m src.tasks.event_vlm.rl merge-adapter` で BF16 マージした上で既存の `evaluation` / `db_qa eval-vllm` パイプラインで `val` 評価する。
