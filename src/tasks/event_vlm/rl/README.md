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

旧 #3696 の `m2-mixed-3696-prepared` を使う場合は、キャッシュが固定している元の `train_balanced` JSONL と映像から v2 バンドルを作る。その v2 マニフェストの SHA-256 を `plan-round` と `rollout-vllm` に渡し、`rollout-vllm` に `--allow-repacked-v2-bundle` を付ける。v2 バンドルで作成したキャッシュでは、作成時のバンドルと SHA-256 を使い、フラグを外す。 [バンドルの作成手順](../db_qa/README.md#混合-sft-と-vllm-評価の映像バンドル)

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

## 小規模実行

直接 Hugging Face 経路の `train` は、小規模・非 vLLM の実行向けで `ppo_epochs=1` 専用。複数の PPO epoch を使う設定は上のラウンド手順で実行する。

## 制約

- `train` 分割のみを受け付ける（`val`・`test` は `require_training_split` で即拒否）。
- 学習後のチェックポイントは `python -m src.tasks.event_vlm.rl merge-adapter` で BF16 マージした上で既存の `evaluation` / `db_qa eval-vllm` パイプラインで `val` 評価する。
