---
id: group-i3696-m2-mixed-sft-vs-baseline
type: group
task: event_vlm
sequence: 48
recorded_at: '2026-12-08'
title: M2 Mixed SFT（A1 + DB QA）と Baseline A1 SFT の比較
issue: 3696
members:
- run-i3585-m2-a1-lora-train
- run-i3585-m2-a1-nonthinking-tool-val848
- run-i3696-m2-mixed-lora-train
- run-i3696-m2-mixed-nonthinking-tool-val848
- run-i3696-m2-mixed-vs-baseline-pass16-val848
- run-i3696-m2-mixed-vs-baseline-dbqa-val419
parents:
- group-i3585-m2-a0-a1-val848
papers: []
tags: []
summary_impact: updated
---

## 要約と結論

小型 VLM の M2（`Qwen/Qwen3.5-4B`、視覚凍結・言語部 248 射影 LoRA）において、既存の A1 接触分類データ（3,349 件）に分析 DB 由来 2〜4 カメラ同期マルチビュー QA（`db_qa.v2` `train_balanced` 1,698 件・12 質問タイプ、`test` 分割除外）を混合した Mixed SFT（#3696、5,047 件/epoch × 3 epoch）を、A1 のみ SFT Baseline（#3585、3,349 件/epoch × 3 epoch）と 3 軸（A1 greedy val 848、A1 pass@16 全 6 checkpoint、DB QA val 419）で比較した。

1. **主評価（A1 greedy val 848）は全 4 全体指標で Mixed が上回り、負の転移なし**: `mixed epoch-03` は `baseline epoch-03` に対し、大分類精度 **82.60% → 83.58%**（+0.98 pt）、大分類 macro-F1 **67.14% → 72.07%**（+4.93 pt）、詳細分類精度 **66.79% → 67.03%**（+0.25 pt）、詳細分類 macro-F1 **36.94% → 39.47%**（+2.52 pt）へ改善した（形式エラー・ラベル違反 0）。特に `web_annotation` (608 件) は詳細精度 67.93% → **68.75%**、`oracle_gt` (111 件) は詳細 macro-F1 28.31% → **32.79%** へ向上した。
2. **pass@16（val 848・全 6 checkpoint）で単発精度と探索上限の分離を観測**: 単発試行精度（Exact/Subtype pass@1）と多数決精度は `mixed epoch-03` が全 6 checkpoint 中最良（Subtype pass@1 **67.02%** vs Baseline `epoch-03` 64.54%、**+2.48 pt**）。一方、16 試行の到達上限（pass@16）は両系統とも早期 epoch でピークを打ち、`mixed epoch-01` が全 6 checkpoint 中最高の **Subtype pass@16 86.15%・Kind pass@16 95.34%**（平均ユニーク出力 2.356）を記録した。
3. **副次評価（DB QA val 419）は大幅改善**: `mixed epoch-03` は全体精度 **32.22% → 62.53%**（+30.31 pt）、数値 MAE **1.2937 → 0.2425** へ改善し、Baseline で生じていた多数クラス崩壊および `contact_classification` のスキーマずれを解消した。

## 比較表

### 1. 主評価: A1 Greedy val 848 件（非思考・`submit_contact`・`temperature=0`）

| モデル / Checkpoint | 大分類精度 | 大分類 macro-F1 | 詳細分類精度 | 詳細分類 macro-F1 | `web_annotation` (608) 詳細精度 | `oracle_gt` (111) 詳細精度 | `upstream_pred` (97) 詳細精度 | ラベル違反 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline `epoch-01`（[#3585](000042-run-i3585-m2-a1-nonthinking-tool-val848.md)） | 69.12% | 44.22% | 45.34% | 19.16% | 46.05% | 41.44% | 45.36% | 0 |
| Baseline `epoch-02`（[#3585](000042-run-i3585-m2-a1-nonthinking-tool-val848.md)） | 80.15% | 53.70% | 63.60% | 32.18% | 65.13% | 56.76% | 61.86% | 0 |
| Baseline `epoch-03`（[#3585](000042-run-i3585-m2-a1-nonthinking-tool-val848.md)） | 82.60% | 67.14% | 66.79% | 36.94% | 67.93% | 59.46% | **68.04%** | 0 |
| Mixed `epoch-01`（[#3696](000045-run-i3696-m2-mixed-nonthinking-tool-val848.md)） | 74.14% | 49.70% | 57.11% | 23.68% | 59.38% | 48.65% | 52.58% | 0 |
| Mixed `epoch-02`（[#3696](000045-run-i3696-m2-mixed-nonthinking-tool-val848.md)） | 78.92% | 56.59% | 60.66% | 32.33% | 64.64% | 46.85% | 51.55% | 0 |
| **Mixed `epoch-03`（[#3696](000045-run-i3696-m2-mixed-nonthinking-tool-val848.md)）** | **83.58%** | **72.07%** | **67.03%** | **39.47%** | **68.75%** | **60.36%** | 63.92% | **0** |

### 2. 探索上限: A1 Pass@16 val 848 件（`n=16, T=0.7, top_p=0.8, top_k=20, seed=0`）

| 系統 / Checkpoint | Exact pass@1 | Exact pass@16 | Exact Maj | Subtype pass@1 | Subtype pass@16 | Kind pass@16 | 平均ユニーク出力 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline `epoch-01` | 42.64% | 70.40% | 44.69% | 44.31% | 73.04% | 81.62% | 2.143 |
| Baseline `epoch-02` | 59.81% | **83.02%** | 61.56% | 61.59% | 85.05% | 91.42% | 1.855 |
| Baseline `epoch-03` | 63.94% | 78.77% | 65.68% | 64.54% | 79.53% | 88.97% | 1.543 |
| Mixed `epoch-01` | 49.46% | 82.90% | 54.60% | 51.40% | **86.15%** | **95.34%** | **2.356** |
| Mixed `epoch-02` | 58.07% | 76.06% | 58.49% | 59.52% | 76.47% | 88.73% | 1.609 |
| **Mixed `epoch-03`** | **66.22%** | 78.66% | **66.51%** | **67.02%** | 78.92% | 88.97% | 1.423 |

### 3. 副次評価: DB QA val 419 問（12 質問タイプ、`epoch-03`）

| モデル | 全体精度 | 数値 MAE | Parse Errors | `tier1_direct` (127) | `tier2_derived` (266) | `tier3_uncertain` (26) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (#3585) `epoch-03` | 32.22% | 1.2937 | 1 | 5.51% | 46.24% | 19.23% |
| **Mixed (#3696) `epoch-03`** | **62.53%** | **0.2425** | **0** | **54.33%** | **66.92%** | **57.69%** |

## 限界と次に有効な実験

- **比較上の制約**: 両系統とも学習 seed 0 の単一 run であり、Mixed SFT は DB QA 1,698 件の追加に伴い総更新数も 630 → 948（1.50 倍）に増加しているため、純粋なデータ混合効果とステップ数増加の寄与は未分離。また `test` 分割は未使用。
- **残存課題**: `mixed epoch-03` でも A1 の希少サブタイプ（`volley_backhand` F1 7.69%、`volley_forehand` 25.00%、`smash` 28.57%、`net_in`/`service_let` 0.00%）および DB QA の `shot_course`・`same_player_pair_comparison`・`point_terminal_cause` に改善余地が残る。
- **次の実験**: (1) `mixed epoch-03` を新しい M2 SFT 基準としつつ、後段の思考付き GRPO/RLVR（#4018 等）では単発最良の `mixed epoch-03` と探索上限最大の `mixed epoch-01`（Subtype pass@16 86.15%）の双方を初期方策候補として検証する、(2) 希少サブタイプに対する重点サンプリングや複数試合への DB QA 拡張を進める。
