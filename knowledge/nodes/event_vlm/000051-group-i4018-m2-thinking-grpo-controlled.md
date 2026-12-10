---
id: group-i4018-m2-thinking-grpo-controlled
type: group
task: event_vlm
sequence: 51
recorded_at: '2026-12-11'
title: "M2 思考ありGRPO 対照実験（#4018: SFT初期化 Run A vs Zero-SFT Run B, Epoch 1）"
issue: 4018
date: '2026-12-11'
members:
- run-i4018-m2-thinking-grpo-runa-ep01
- run-i4018-m2-thinking-grpo-runb-ep01
- group-i3696-m2-mixed-sft-vs-baseline
- group-i3585-m2-a0-a1-val848
parents: []
relations: []
papers: []
tags:
- grpo
- rl
- thinking
- event_vlm
- m2
summary_impact: updated
---

## 要約

小型 VLM `M2`（`Qwen/Qwen3.5-4B`）に対し、**混合 SFT（#3696）`epoch-01` を初期値とする思考あり GRPO（[Run A](000049-run-i4018-m2-thinking-grpo-runa-ep01.md)）** と **未学習 M2 を初期値とする Zero-SFT 思考あり GRPO（[Run B](000050-run-i4018-m2-thinking-grpo-runb-ep01.md)）** を、完全同一の混合 train 5,047 件（`web_a1` 2,446 + `meiji_a1_multicam` 903 + `db_qa` 1,698）・検証可能報酬 `[0.0, 1.0]`・ハイパーパラメータ（`M=256`, $G=8$, `ppo_epochs=2`, `lr=2e-5`, `kl_beta=0.02`, `max_new_tokens=1024`, seed `0`）で 1 epoch（20 ラウンド・632 optimizer steps）対照実験し、`event-vlm-sft-v1` `val` 848 件および DB QA `val` 419 問で統一評価した（`test` 分割は未使用）。

チャンク同期 vLLM LoRA ロールアウト（`enable_lora=True`）＋事前計算マルチ PPO エポック更新（`checkpointing=full`, `ref_mb=8`, `log_mb=4`）と 309 GB 視覚キャッシュのオンライン思考プロンプト変換により、先行パイロット（LSF 4245 → 4246、48 混合プロンプト × 2 ラウンド × 両 arm、ピーク VRAM `16.65 GiB`、条件確定記録: `#4018` コメント `7594884004`）で `max_new_tokens=1024`・`lr=2e-5` を確定し、両 arm とも OOM 0 回（ピーク VRAM 19.4〜24.8 GiB）で Epoch 1 を完走した。

## 評価プロトコル上の重要な発見（`presence_penalty=1.5`）

既存の `evaluation run --enable-thinking` は未学習 M2 A0 向けに `presence_penalty=1.5, temperature=1.0, max_new_tokens=65536` を固定適用していた。これを RL 後の鋭いポリシーに適用すると、XML タグやラベル語彙（`<parameter=>`, `groundstroke_forehand` 等）の再出現がペナルティで破壊され（例: `serve_headshake`、Run A `parse_error 51.1%`、Run B 65,536 token 暴走）、実力を測定できないことが判明した。そこで学習と整合する **`presence_penalty=0.0, max_new_tokens=1024`** 条件（Thinking Greedy `T=0.0` と Thinking `T=0.7` `pass@8 / maj@8`）で RL 前後 4 条件を統一評価した。

## A1 接触分類（`event-vlm-sft-v1` val 848 件、解決済み分母 816 件）

| モデル / 条件 | 評価モード | 全体 Kind | 全体 Sub | `web` (608) Kind / Sub | `oracle_gt` (111) Sub | `upstream` (97) Sub | Think Closed | Parse Error |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 未学習 M2（RL 前） | Thinking Greedy (`T=0`) | 0.00% | 0.00% | 0.00% / 0.00% | 0.00% | 0.00% | 3.4% | 100.0% |
| 混合 SFT `ep01`（RL 前） | Thinking Greedy (`T=0`) | 25.00% | 19.49% | 33.22% / 25.82% | 1.80% | 0.00% | 37.7% | 64.0% |
| **Run B `ep01`（Zero-SFT GRPO）** | **Thinking Greedy (`T=0`)** | **52.33%** | **25.25%** | 52.14% / 23.19% | 29.73% | 32.99% | 98.7% | 1.3% |
| **Run A `ep01`（SFT ep01 → GRPO）** | **Thinking Greedy (`T=0`)** | **72.67%** | **54.53%** | **75.33% / 55.10%** | **50.45%** | **55.67%** | 93.4% | 6.8% |
| Run B `ep01` | Thinking `T=0.7` (`p@1 / maj@8 / p@8`) | 52.50 / 52.94 / 52.94% | 24.25 / 25.00 / 27.57% | `p@1` 52.30 / 22.20% | `p@1` 28.60 / `p@8` 30.63% | `p@1` 32.09 / `p@8` 36.08% | 99.5% | 0.9% |
| **Run A `ep01`** | **Thinking `T=0.7` (`p@1 / maj@8 / p@8`)** | **75.11 / 77.33 / 87.99%** | **56.51 / 59.44 / 72.92%** | **77.63 / 79.77 / 87.50%** / **57.22 / 59.70 / 71.38%** | `p@1` 52.36 / `maj` 57.66 / `p@8` 75.68% | `p@1` 56.83 / `maj` 59.79 / `p@8` 79.38% | 98.7% | 1.7% |
| **Run A `ep01`（最良RL Pass@16, LSF 4287）** | **Thinking `T=0.7` (`p@1 / maj@16 / p@16`)** | **75.23 / 77.94 / 90.44%** | **56.69 / 59.93 / 76.59%** | **77.54 / 79.61 / 90.46%** / **57.25 / 59.70 / 75.82%** | `p@1` 51.86 / `maj` 57.66 / `p@16` 73.87% | `p@1` 58.70 / `maj` 63.92 / `p@16` 84.54% | 98.8% | 1.5% |
| Run B `ep01`（参考） | 非思考 Greedy (`M2-tool_call`) | 52.94% (F1 23.08%) | 25.74% (F1 10.51%) | 52.80% / 23.52% | 30.63% | 34.02% | — | 0.0% |
| **Run A `ep01`（参考）** | **非思考 Greedy (`M2-tool_call`)** | **75.74%** (F1 50.40%) | **57.23%** (F1 26.57%) | **79.61% / 58.55%** | 50.45% | 56.70% | — | 0.0% |
| *(参考: M5 A0 35B 思考, #3478)* | Thinking | 46.94% | 23.90% | 45.89% / 23.85% | 24.32% | 23.71% | — | 0.0% |
| *(参考: 従来 A1 SFT `ep03`, #3585)* | 非思考 Greedy | 82.60% (F1 67.14%) | 66.79% (F1 36.94%) | 84.70% / 67.93% | 59.46% | 68.04% | — | 0.0% |
| *(参考: 混合 SFT `ep03`, #3696)* | 非思考 Greedy | 83.58% (F1 72.07%) | 67.03% (F1 39.47%) | 86.68% / 68.75% | 60.36% | 63.92% | — | 0.0% |

## 分析 DB 合成 12 種 QA（val 419 問、Thinking Greedy `T=0.0, max_new_tokens=1024`）

| モデル / 条件 | モード | 全体 (419) | Tier 1 (127) | Tier 2 (266) | Tier 3 (26) | MAE | Parse Errors |
|---|---|---:|---:|---:|---:|---:|---:|
| 未学習 M2（RL 前） | Thinking Greedy | 0.48% | 0.00% | 0.38% | 3.85% | — | 414 |
| 混合 SFT `ep01`（RL 前） | Thinking Greedy | 5.97% | 6.30% | 5.26% | 11.54% | 1.000 | 376 |
| **Run B `ep01`（Zero-SFT GRPO）** | **Thinking Greedy** | **30.79%** | 2.36% | **45.11%** | 23.08% | 0.594 | 80 |
| **Run A `ep01`（SFT ep01 → GRPO）** | **Thinking Greedy** | **47.73%** | **34.65%** | **55.26%** | **34.62%** | **0.384** | **30** |
| *(参考: 従来 SFT `ep03`, #3696)* | 非思考 Greedy | 32.22% | 5.51% | 46.24% | 19.23% | 1.294 | 1 |
| *(参考: 混合 SFT `ep03`, #3696)* | 非思考 Greedy | 62.53% | 54.33% | 66.92% | 57.69% | 0.243 | 0 |

## 主要知見と次の判断

1. **SFT 初期化あり GRPO（Run A）は Zero-SFT（Run B）を圧倒した**: A1 思考 Greedy で **+20.34 pt kind / +29.28 pt sub**、DB QA 思考で **+16.94 pt** の大差となった。Run B は 4B Zero-SFT で未学習 35B（M5 A0）を上回るものの、`groundstroke_forehand` 86.2% / `bounce` 0.0% へ崩壊したのに対し、Run A は `mixed ep01` の高多様性支持（`uniq=2.36`）を起点にしたことで全主要クラスを保持し、事例 A（`video_000/clip_002/oracle_gt/e015`, `serve_overhead`）も思考モードで克服した。
2. **思考 GRPO のみで非思考性能も劣化せず微増**: Run A の非思考 Greedy は初期値 `mixed ep01`（`74.14% / 57.11%`, sub F1 `23.68%`）から `75.74% / 57.23%`（sub F1 `26.57%`）へ微増した。
3. **非思考 3 epoch 混合 SFT との差と次の一手**: Epoch 1 時点の Run A（思考 `p@1 75.11/56.51%`, `maj@8 77.33/59.44%`, DB QA `47.73%`）は非思考 3 epoch 混合 SFT（`83.58/67.03%`, DB QA `62.53%`）にまだ及ばない。前半 R01–R06 を形式回復に消費した点と空思考 SFT アンカーに対する高 KL（`kl_mean ≈ 3.7–4.3`）が主因であり、次は (1) Run A の Epoch 2 追加学習、または (2) 拒否サンプリングによる少量 Cold-Start 思考 SFT → 低 KL 思考 GRPO が有力候補である。なお本比較は単一 seed（`0`）・`val` のみであり、`test` 評価は未実施。
