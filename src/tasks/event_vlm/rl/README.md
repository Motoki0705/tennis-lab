# Event VLM Thinking-Mode GRPO (`src/tasks/event_vlm/rl`)

`Qwen/Qwen3.5-4B`（M2）向けに、混合データセット（A1 接触分類 train 3,349 件＋明治 DB 由来 12 種動画 QA `train_balanced` 1,698 件＝計 5,047 件）上で **思考あり GRPO（`enable_thinking=True`）** を実行するための学習・マージ基盤です。

## 主な特徴

- **事前エンコード済み視覚キャッシュの再利用**: `#3696` の `m2-mixed-3696-prepared`（`vision/`・`tool_call/`）をそのまま読み込み、各プロンプトの末尾を厳密検証の上で `<|im_start|>assistant\n<think>\n\n</think>\n\n` から `<|im_start|>assistant\n<think>\n` へ変換する（不一致時は即エラー）。
- **単一視覚エンコードの $G$ ロールアウト共有**: 凍結された視覚エンコーダ（`get_video_features`）をプロンプトあたり 1 回だけ実行し、`mm_encoder_outputs` を $G$ ロールアウト生成および $\pi_{\text{ref}}$ / $\pi_\theta$ 対数確率計算で共有する。
- **追加 VRAM ゼロの参照方策 $\pi_{\text{ref}}$**: ベース重み（未学習 M2 またはマージ済み混合 SFT `epoch-01`）を凍結し、新規 LoRA（`dropout=0.0`）を装着することで、`model.disable_adapter()` により追加 VRAM なしで $\log \pi_{\text{ref}}$ を算出する。
- **出力位置のみの `lm_head` 射影**: 248,320 語彙への射影を完了トークン位置だけに限定し、融合 `-F.cross_entropy` でメモリ使用量を抑える。
- **統合階層報酬（`[0.0, 1.0]`）**: A1 接触分類（`submit_contact` XML）および DB QA 12 問種（`score_answer`）を単一の決定論的ルールで採点し、`</think>` 閉じ・打ち切りペナルティ・空思考割引（`-0.05`）を統一適用する。
- **Clip-Higher + Schulman k3 KL**: $\epsilon_{\text{low}}=0.20, \epsilon_{\text{high}}=0.28$、k3 KL 正則化、zero-variance group スキップ、Dr.GRPO 型の全有効トークン正規化を採用。

## 実行例（`meiji-ia` LSF GPU 排他ジョブ内）

```bash
# Run A（混合 SFT epoch-01 起点）
python -u -m src.tasks.event_vlm.rl train \
  --config src/tasks/event_vlm/rl/m2-thinking-grpo.json \
  --prepared-inputs "$TENNIS_MEIJI_IA_ROOT/inputs/m2-mixed-3696-prepared" \
  --prepared-sha256 "$MIXED_PREPARED_SHA256" \
  --inputs "$TENNIS_MEIJI_IA_ROOT/inputs/train" \
  --manifest-sha256 "$A1_TRAIN_MANIFEST_SHA256" \
  --db-qa-jsonl "$DB_QA_TRAIN_BALANCED_JSONL" \
  --cache "$TENNIS_MEIJI_IA_ROOT/cache/hf" \
  --base-checkpoint "$TENNIS_MEIJI_IA_ROOT/preparation/mixed-3696/merged/epoch-01" \
  --commit "$COMMIT" \
  --output "$OUTPUT_DIR"

# Run B（未学習 M2 起点：--base-checkpoint を省略、その他は完全同一条件）
python -u -m src.tasks.event_vlm.rl train \
  --config src/tasks/event_vlm/rl/m2-thinking-grpo.json \
  ... \
  --output "$OUTPUT_DIR_BASE"
```

## 制約

- `train` 分割のみを受け付ける（`val`・`test` は `require_training_split` で即拒否）。
- 学習後のチェックポイントは `python -m src.tasks.event_vlm.rl merge-adapter` で BF16 マージした上で既存の `evaluation` / `db_qa eval-vllm` パイプラインで `val` 評価する。
