---
id: run-i3388-m4-thinking-fixed-batch
type: run
task: event_vlm
sequence: 12
recorded_at: '2026-12-04'
title: M4 Qwen3.8-27Bの自由生成・固定バッチの部分結果
issue: 3388
provider: codex
date: '2026-12-04'
status: failed
summary_impact: none
config:
  dataset: event-vlm-sft-v1
  split: val
  engine: vllm
  batch_size: 4
  enable_thinking: true
  thinking_effort: xhigh
  max_tokens: 16384
metrics:
  planned_samples: 64
  saved_samples: 4
  thinking_median_tokens: 7233
  thinking_p95_tokens: 8153
  thinking_max_tokens: 8153
  generation_limit_count: 0
  lsf_gpu_seconds: 1269
  generated_tokens: 27671
  prepare_seconds: 5.207346523005981
  inference_seconds: 316.7225315719843
  status_counts:
    no_event: 1
    parse_error: 3
repro:
  commit: 59ed52700eb2df1494759a522c6aa11ba04462ec
parents:
- run-i3144-event-vlm-sft-v1
papers: []
---

meiji-iaのA100排他、LSF 3485。最初の4件を保存した時点で、`nvidia-smi` の5秒タイムアウトが伝播して終了値1になりました。保存した4件は後の連続バッチ64件に含まれ、全件が停止トークンで終了しました。思考長の中央値7,233、p95と最大8,153 token、上限到達0件でした。準備と推論は合計321.93秒、1件あたり80.48秒、LSF実行1,269秒。厳格採点は no_event 1件、parse_error 3件でした。 [失敗と部分結果](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7397780522)

部分 `raw.jsonl` は meiji-ia の `/hpc_share/$USER/eval-3388/preparation/smoke-standard-59ed52700eb2-m4-thinking/result/raw.jsonl` にあります。SHA-256は `0d577f18ec7eaa32c8d549c1f2c59cedb971d81131ed2b0be5c27ff9f1743fff` です。

4件は長さの分布や全件時間を判断するには標本が小さく、[A0比較](000014-group-i3388-event-vlm-a0.md)では部分結果として扱います。
