---
id: run-i3696-m2-mixed-nonthinking-tool-val848
type: run
task: event_vlm
sequence: 45
recorded_at: '2026-12-08'
title: M2 Mixed SFT 非思考・submit_contact・val全848件（epoch-01〜03）
issue: 3696
provider: gemini
date: '2026-12-07'
status: done
config:
  model: Qwen/Qwen3.5-4B
  base_revision: 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
  selected_checkpoint: epoch-03
  selected_model_files_sha256: e6c6b957b118e1bbc28baccb12fc4be150b3b896ac2b4917a38cd5f6026da2a7
  split: val
  dataset: event-vlm-sft-v1
  dataset_sha256: e391727d1d10eab3e1bc6831b690a83ea9298c1bbeb589bf728b7ea30adf53db
  candidate_order_sha256: b2d2940791235d64e4c0a34e17cd78837c0a8d78514ce4fed5e3b6c9fc6874aa
  engine: vllm
  question: A1
  tool: submit_contact
  generation:
    answer_format: tool_call
    do_sample: false
    enable_thinking: false
    max_length: 8192
    max_new_tokens: 1024
    temperature: 0.0
    seed: null
  batch_size: 24
  max_num_batched_tokens: 32768
  lsf_job_id: 4174
  cpu_slots: 1
  runtime:
    dtype: bfloat16
    vllm: 0.34.0
    transformers: 5.22.0
    torch: 2.14.0
    xgrammar: 0.2.8
    tool_parser: qwen3_coder
metrics:
  rows: 848
  strict_rescore:
    epoch-01: {exact_match: true, parse_error: 0, invalid_label: 0}
    epoch-02: {exact_match: true, parse_error: 0, invalid_label: 0}
    epoch-03: {exact_match: true, parse_error: 0, invalid_label: 0}
  resolved_reference_rows: 816
  selected_checkpoint: epoch-03
  kind_accuracy: 0.8357843137254902
  kind_macro_f1: 0.7207189448802221
  subtype_accuracy: 0.6703431372549019
  subtype_macro_f1: 0.3946529368183938
  web_annotation_kind_accuracy: 0.8667763157894737
  web_annotation_subtype_accuracy: 0.6875
  web_annotation_subtype_macro_f1: 0.448148
  oracle_gt_kind_accuracy: 0.7387387387387387
  oracle_gt_subtype_accuracy: 0.6036036036036037
  oracle_gt_subtype_macro_f1: 0.327858
  upstream_pred_kind_accuracy: 0.7525773195876289
  upstream_pred_subtype_accuracy: 0.6391752577319587
  upstream_pred_subtype_macro_f1: 0.411503
  status_counts:
    resolved: 825
    no_event: 0
    unresolved: 23
    parse_error: 0
    invalid_label: 0
  finish_reason_counts:
    stop: 848
    length: 0
  epoch_01_kind_accuracy: 0.741421568627451
  epoch_01_kind_macro_f1: 0.497027
  epoch_01_subtype_accuracy: 0.571078431372549
  epoch_01_subtype_macro_f1: 0.236818
  epoch_02_kind_accuracy: 0.78921568627451
  epoch_02_kind_macro_f1: 0.565917
  epoch_02_subtype_accuracy: 0.6066176470588235
  epoch_02_subtype_macro_f1: 0.323293
  epoch_03_wall_seconds: 310.1119403470075
  epoch_03_model_load_seconds: 53.4375974459108
  epoch_03_generated_tokens: 43758
  peak_vram_mib: 80303
  lsf_gpu_seconds: 1290
artifacts:
  drive_outputs:
  - outputs/event_vlm/eval/m2-mixed-3696/20261207T102804Z-3696-eval/a1_val
  sha256:
    epoch-01/metrics.json: 19bc513309feef2c970e90f39f0f1e44fccff164f9354d8f25af22727d92ef06
    epoch-01/raw.jsonl: b1bed324a13f22570eb3590251045c7338d871e8955bbacaa5416d0a53346415
    epoch-01/run.json: c9bf5d3e68f67864789c83a5b2c90a1363f60089f6f5a76b7418c5a2fbb2cf31
    epoch-01/run_request.json: 78648858889072a432e70eb253b0d614e929db56f4a4d4d6caf56800165116ff
    epoch-01/SHA256SUMS: 71ce3ba4e6d1a5b66ad05f8b9bec756f558f32bc0c6fc83ebd528ea889cc831e
    epoch-02/metrics.json: 7294f52b26e1350fde824e0a0bd0c9f666a3a6cae9558ca3415bf6357dccb140
    epoch-02/raw.jsonl: cd8a99d7e36a92c58fd5aac55845b2a2d41b4e7d3a8df7e6f75259fb702ce502
    epoch-02/run.json: 5795dae7fbed1779c4bff9da1a0c01a3eada00a9058787d1efda3a2e23f0906f
    epoch-02/run_request.json: d265d54bc82eb3fe3f78c619107c25445fec8a5c5fcd468afad1962d7d502bca
    epoch-02/SHA256SUMS: cab2e52d2167cb1e1e5b2453e59a9880c3a19f6f06304b8d8d3bad56d781b1c7
    epoch-03/metrics.json: bc18e7f36462f606dcfc08d6f25e4e3edc78a70415448eff1aea78e84731c997
    epoch-03/raw.jsonl: 7083961baa6f1a2d1cd8777769e30ae9f66c3f8a2db06c1ba1fbed899ddfb85a
    epoch-03/run.json: b75f58a030fccef7c20bf78206a325991bc9708293f5266113ddc2d4f3765433
    epoch-03/run_request.json: b55d8759b1c47c3eeb9503e35649aeb7ce75a86742cbdbaf5fe0f4ed0d7a1137
    epoch-03/SHA256SUMS: 569d50ce49adfb7ad22f59d51d8d1d5500c3ec502b8898fac977dc58ac515bff
parents:
- run-i3585-m2-a1-nonthinking-tool-val848
- run-i3696-m2-mixed-lora-train
relations: []
papers: []
tags: []
summary_impact: none
repro:
  commit: c75b9ec691dea587cd8aac2ab95538a0e3c35844
  branch: refs/heads/feat/issue-3696-m2-mixed-sft
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
  command: TENNIS_MEIJI_IA_ROOT=/hpc_share/$USER/eval-3585 bsub -q gpu -n 1 -gpu "num=1:mode=exclusive_process" bash /hpc_share/$USER/eval-3585/preparation/mixed-3696/lsf-eval-mixed-3696.sh
---

## 要約

[M2 Mixed SFT LoRA 学習](000044-run-i3696-m2-mixed-lora-train.md) で得た `epoch-01`〜`epoch-03` の BF16 統合重みを、基準 [#3585](000042-run-i3585-m2-a1-nonthinking-tool-val848.md) と完全に同一の評価条件（`event-vlm-sft-v1` val 848 件・解決済み分母 816 件、vLLM 0.34.0、非思考、`submit_contact`、temperature 0、batch 24、max_length 8,192、max_new_tokens 1,024）で評価した（LSF 4174、全 3 epoch + DB QA mixed 含め LSF 1,290 秒）。

## メトリクスの推移（val 848 件、解決済み分母 816 件）

| Checkpoint | 大分類精度 | 大分類 macro-F1 | 詳細分類精度 | 詳細分類 macro-F1 | `web_annotation` (608) 詳細精度 | `oracle_gt` (111) 詳細精度 | `upstream_pred` (129/97) 詳細精度 | 形式エラー | ラベル違反 | 棄却 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `epoch-01` | 74.14% | 49.70% | 57.11% | 23.68% | 59.38% | 48.65% | 52.58% | 0 | 0 | 0 |
| `epoch-02` | 78.92% | 56.59% | 60.66% | 32.33% | 64.64% | 46.85% | 51.55% | 0 | 0 | 3 |
| **`epoch-03`** | **83.58%** | **72.07%** | **67.03%** | **39.47%** | **68.75%** | **60.36%** | **63.92%** | **0** | **0** | **23** |

- 全 3 epoch とも `finish_reason=stop` が 848/848 件、形式エラー・ラベル違反は 0 件だった。
- 親 #2750 は `epoch-01`、`epoch-02`、`epoch-03` の保存済み `raw.jsonl` をそれぞれ `src.tasks.event_vlm.evaluation.scoring.score(read_raw(...))` で厳格に再採点した。保存済み `metrics.json` と各 epoch で完全一致した（`exact_match=True`、`parse_error=0`、`invalid_label=0`）。
- 最良の `epoch-03` は基準 [#3585](000042-run-i3585-m2-a1-nonthinking-tool-val848.md) `epoch-03`（大分類精度 82.60%・macro-F1 67.14%、詳細分類精度 66.79%・macro-F1 36.94%）を **全 4 全体指標で上回った**（大分類精度 +0.98 pt、大分類 macro-F1 +4.93 pt、詳細分類精度 +0.25 pt、詳細分類 macro-F1 +2.52 pt）。
- クラス別の詳細 F1（`epoch-03`）は `serve_overhead` 89.39%、`bounce` 81.64%、`groundstroke_forehand` 60.33%、`net_fault` 57.14%、`groundstroke_backhand` 44.88%、`smash` 28.57%、`volley_forehand` 25.00%、`volley_backhand` 7.69%、`net_in` / `service_let`（各 support 2）は 0.00% であり、特に `net_fault` とボレー・スマッシュ帯の底上げが大分類・詳細 macro-F1 改善に寄与した。一方 `upstream_pred` の詳細精度は基準（68.04%）より低い（63.92%）が、詳細 macro-F1 は基準（28.84%）から 41.15% へ大きく上昇した。

## 比較と位置づけ

単一 seed の val 評価であり、test 分割は未使用。基準との詳細な統合比較と pass@16・DB QA との整合は [group-i3696-m2-mixed-sft-vs-baseline](000048-group-i3696-m2-mixed-sft-vs-baseline.md) にまとめる（本ノード単体では `summary_impact: none`）。

副次評価の DB QA は、#3668 / PR #3695 で確定した `db_qa.v2` の `val.jsonl` 419 問を #3696 の受入対象とする。 [受入対象の合意記録](https://github.com/Motoki0705/tennis-lab/issues/3696#issuecomment-7592447332)
