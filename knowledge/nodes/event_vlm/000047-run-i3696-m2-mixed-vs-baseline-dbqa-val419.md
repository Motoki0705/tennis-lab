---
id: run-i3696-m2-mixed-vs-baseline-dbqa-val419
type: run
task: event_vlm
sequence: 47
recorded_at: '2026-12-08'
title: M2 Mixed SFT vs Baseline DB QA val 419件評価（epoch-03）
issue: 3696
provider: gemini
date: '2026-12-08'
status: done
config:
  model: Qwen/Qwen3.5-4B
  base_revision: 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
  split: val
  dataset: db_qa.v2 (meiji_4cam/video_000)
  val_jsonl_sha256: 65cfd621c4f3edc68f4cf8343a2fc2e108cc7ef612982be5092cb24f29c41543
  bundle_sha256: 37ded341706cb01cc00e0696ac8c30099d9f7a6a88e3460661f7fc202c1bea5c
  snapshot_sha256: 8d590c0ecf2abd14e04657180a4098531f5de3bcdd3ff6a16547ded5b500cdda
  engine: vllm
  checkpoints_evaluated:
  - baseline/epoch-03
  - mixed/epoch-03
  generation:
    do_sample: false
    enable_thinking: false
    temperature: 0.0
    max_length: 8192
    max_new_tokens: 256
  batch_size: 16
  max_num_batched_tokens: 32768
  lsf_job_ids:
  - 4174
  - 4232
  cpu_slots: 1
metrics:
  rows: 419
  strict_rescore:
    baseline_epoch_03: {exact_match: true, bad_tool: 0, invalid_label: 109}
    mixed_epoch_03: {exact_match: true, bad_tool: 0, invalid_label: 0}
  unique_points: 11
  baseline_epoch_03_accuracy: 0.322196
  baseline_epoch_03_mae: 1.293667
  baseline_epoch_03_parse_errors: 1
  baseline_epoch_03_tier1_accuracy: 0.055118
  baseline_epoch_03_tier2_accuracy: 0.462406
  baseline_epoch_03_tier3_accuracy: 0.192308
  baseline_lsf_gpu_seconds: 312
  mixed_epoch_03_accuracy: 0.625298
  mixed_epoch_03_mae: 0.242514
  mixed_epoch_03_parse_errors: 0
  mixed_epoch_03_tier1_accuracy: 0.543307
  mixed_epoch_03_tier2_accuracy: 0.669173
  mixed_epoch_03_tier3_accuracy: 0.576923
artifacts:
  drive_outputs:
  - outputs/event_vlm/eval/m2-mixed-3696/20261207T102804Z-3696-eval/db_qa_val
  sha256:
    baseline-epoch-03/predictions.jsonl: c79f90cd61fc77fbf375ca5966b939522305a899cac9885eefa9547b4664fadd
    baseline-epoch-03/summary.json: 972b58b6d72a800ddf2784406b41a5d6ededf51955909dd7ae43af59d32d1421
    mixed-epoch-03/predictions.jsonl: 9f8f82fb0da0d272b20d0c0b90f503cf014666dfe34f81e138f680e30e0ca
    mixed-epoch-03/summary.json: d4d5f1e7afdd6d5599097d9a3d6dd1a6cdb7a4bd79db70554594b031ffc69ae1
parents:
- run-i3585-m2-a1-lora-train
- run-i3696-m2-mixed-lora-train
relations:
- to: run-i3696-m2-mixed-nonthinking-tool-val848
  rel: related
  note: 同一 mixed epoch-03 重みの副次ベンチマーク（DB QA val 419件）評価
papers: []
tags: []
summary_impact: none
repro:
  commit: 56b4ba07c78419e4da2c76eedc07ec9908c2cb21
  branch: refs/heads/feat/issue-3696-m2-mixed-sft
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
  command: TENNIS_MEIJI_IA_ROOT=/hpc_share/$USER/eval-3585 bsub -q gpu -n 1 -gpu "num=1:mode=exclusive_process" bash /hpc_share/$USER/eval-3585/preparation/mixed-3696/lsf-dbqa-baseline-3696.sh
---

## 要約

分析 DB 由来マルチビュー QA（`db_qa.v2`、`split == 'val'` 419 問・11 ユニークポイント・12 質問タイプ・`test` 分割除外）に対し、Baseline A1 SFT `epoch-03`（[#3585](000041-run-i3585-m2-a1-lora-train.md)、LSF 4232・312 GPU 秒）と Mixed SFT `epoch-03`（[#3696](000044-run-i3696-m2-mixed-lora-train.md)、LSF 4174・XML ツールコール抽出対応で再採点済み）を同一の vLLM 決定論的推論条件（非思考、`temperature=0.0`、`max_length=8192`、`max_new_tokens=256`）で比較した。

起票時の 426 問から、依存 #3668 / PR #3695 のレビュー修正後に確定した `db_qa.v2` の `val.jsonl` 419 問に受入対象を更新した。固定版の SHA-256 は `65cfd621c4f3edc68f4cf8343a2fc2e108cc7ef612982be5092cb24f29c41543`。 [#3696 の受入対象の合意記録](https://github.com/Motoki0705/tennis-lab/issues/3696#issuecomment-7592447332)

親 #2750 が両モデルの `predictions.jsonl` を、ツール名 `submit_contact` と `ContactLabel` の厳格検査付きで再採点した。`bad_tool` は両モデルで 0、`invalid_label` は基準で 109、混合で 0 だった。両モデルで `overall`、`by_question_type`、`by_provenance_tier` が保存済み `summary.json` と完全一致した。

## 全体・由来階層別結果（DB QA val 419 問）

| 指標 | Baseline (#3585) `epoch-03` | Mixed (#3696) `epoch-03` | 差分 (Mixed − Base) |
| --- | ---: | ---: | ---: |
| 全体精度 (`N=419`) | 32.22% | **62.53%** | **+30.31 pt** |
| 数値質問 MAE | 1.2937 | **0.2425** | **-1.0512** |
| Parse Errors | 1 | **0** | -1 |
| `tier1_direct` (`N=127`) | 5.51% | **54.33%** | +48.82 pt |
| `tier2_derived` (`N=266`) | 46.24% | **66.92%** | +20.68 pt |
| `tier3_uncertain` (`N=26`) | 19.23% | **57.69%** | +38.46 pt |

## 12 質問タイプ別の結果

| 質問タイプ | N | Baseline 精度 (MAE) | Mixed 精度 (MAE) | 差分 |
| --- | ---: | ---: | ---: | ---: |
| `contact_classification` | 109 | 0.00% | **56.88%** | +56.88 pt |
| `shot_to_bounce_duration` | 40 | 0.00% (0.8959) | **100.00%** (0.0366) | +100.00 pt |
| `net_zone_player_count` | 55 | 29.09% (1.3818) | **70.91%** (0.3091) | +41.82 pt |
| `serve_result` | 15 | 13.33% | **86.67%** | +73.33 pt |
| `interval_shot_count` | 10 | 0.00% (2.4000) | **60.00%** (0.7000) | +60.00 pt |
| `landing_line_call` | 33 | 81.82% | **87.88%** | +6.06 pt |
| `point_winner_side` | 11 | 45.45% | **54.55%** | +9.09 pt |
| `net_split_time_comparison` | 39 | 38.46% | **41.03%** | +2.56 pt |
| `point_terminal_cause` | 10 | 30.00% | 20.00% | -10.00 pt |
| `same_player_pair_comparison` | 32 | 56.25% | 43.75% | -12.50 pt |
| `bounce_within_fixed_window` | 27 | 77.78% | 59.26% | -18.52 pt |
| `shot_course` | 38 | 73.68% | 50.00% | -23.68 pt |

## 予測分布の診断と解釈

- **Baseline の多数クラス崩壊とスキーマずれ**: 予測ログの検査により、Baseline は `bounce_within_fixed_window` で 27/27 件すべて `after_window`、`shot_course` で 38/38 件すべて `crosscourt`、`landing_line_call` で 33/33 件すべて `in`、`same_player_pair_comparison` で 30/32 件 `same_player`、`point_terminal_cause` で 9/10 件 `unreturned` を出力する多数クラス崩壊を起こしていた。また `contact_classification`（109 件）では A1 固定プロンプト外の DB QA プロンプト下で `submit_contact` の引数スロットが 1 段ずれる現象（例: `status="shot"`, `kind="groundstroke_forehand"`, `subtype="groundstroke_forehand"`）が全 109 件で生じ、厳格一致が 0.00% となった。
- **Mixed の実質的なマルチビュー理解**: Mixed は定量・計数・複合判断タスク（`shot_to_bounce_duration` MAE 0.896→0.037 s、`interval_shot_count` MAE 2.40→0.70、`net_zone_player_count` MAE 1.38→0.31、`serve_result` 13.33%→86.67%、`landing_line_call` で `in`/`out_long`/`out_wide` 全 3 クラスを出力し 87.88%）で大幅に改善した。一方、`shot_course` や `same_player_pair_comparison`、`point_terminal_cause` では複数クラスを出し分けるようになったものの精度は 20〜50% 台にとどまり、空間コースや選手同一性の弁別には改善余地が残る。
- **限界**: DB QA val は 1 試合（`video_000`）の val 分割 11 ポイント由来（419 問）であり、別試合への一般化や少数クラスバランスは今後の課題。また `baseline-epoch-03` 評価には `merged_checkpoint.json` 未付与の旧統合重みを受け入れる検証付き解決ロジック（`config.json` 一致 + `*.safetensors` 存在検証、`56b4ba07c`）を使用した。本ノード単体では `summary_impact: none` とし、総合判断は [group-i3696-m2-mixed-sft-vs-baseline](000048-group-i3696-m2-mixed-sft-vs-baseline.md) にまとめる。
