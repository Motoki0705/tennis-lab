# 生成済み val completion の token entropy

M2 の未学習 snapshot または生成に使ったマージ済み HF checkpoint で実行します。`--manifest` には生成時の val manifest を渡します。CLI は生成記録と manifest・モデルファイルの SHA-256 を照合し、映像を読み直して M2 の processor に渡します。A1 と `contact_a1` は `submit_contact` 付きテンプレートを使います。各 prompt の token 数または SHA-256 が生成時の記録と異なる場合は停止します。

DB QA は生成時に固定した val JSONL と v1 映像 bundle の SHA-256 を照合して読み込みます。bundle 内の映像ごとにペイロードの SHA-256、フレーム、配置を照合し、旧 NPY 配列から JPEG バイト列を復元します。

```bash
.venv/bin/python -m src.tasks.event_vlm.rl_readiness token-entropy \
  --generation-dir "$generated" --manifest "$val_manifest" \
  --dataset "$a1_dataset" --inputs "$a1_inputs" \
  --db-qa-jsonl "$db_qa_val_jsonl" --db-qa-bundle "$db_qa_val_bundle" \
  --cache "$hf_cache" --output "$entropy_output"
```

`--generation-dir` には `generate` で保存した run を渡します。記録された subset と質問集合の SHA-256 を固定 val manifest に照合します。採点時は、その生成 run と entropy の出力を [`score --entropy-dir`](README.md) に渡します。

マージ済み重みで生成した run は `--checkpoint "$merged_checkpoint"` を追加します。`merged_checkpoint.json` のない旧重みでは、生成時と同じ `--expected-model-files-sha256 "$checkpoint_pin"` も渡します。中断時は同じ引数に `--resume` を追加します。確定済みの行を照合し、書き込み途中の末尾行があれば修復して、残った completion を処理します。

同一質問の映像エンコードと prompt prefill を共有し、各 completion の token ID 列を HF で teacher forcing します。生成トークンを予測する位置だけを `lm_head` に渡し、位置軸と語彙軸を分割して全語彙の `−Σ p ln p` を fp32 で求めます。temperature や top-p などの sampling 変換は適用せず、入力 prompt、入力映像、padding の位置を集計から外します。

`entropy.jsonl` は completion ごとに `total`、`reasoning`、`answer` の `sum_nats`、`mean_nats`、`token_count` を保存します。最初の `</think>` までを思考部に含め、後続を最終回答部に数えます。`</think>` に達していない列は全体が思考部になります。生成が返した EOS・stop token はその時点の区間に含め、生成が返さなかった終端は補いません。空区間の和は `0`、平均は `null` です。

`entropy_request.json` は元の `completions.jsonl` の SHA-256 と計算版を記録します。`entropy_runtime.json` と `entropy_metrics.json` は実行条件、試行ごとの所要時間、処理 token 数、GPU メモリの PyTorch ピークを記録します。`--verify-direct` は固定 smoke の4問でサンプル番号0の hidden state を chunk なしの直接 softmax と照合します。chunk サイズは `--position-chunk-size` と `--vocab-chunk-size` で指定できます。
