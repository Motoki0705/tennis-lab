---
id: group-i4370-readiness-pilot
type: group
task: event_vlm
sequence: 59
recorded_at: '2026-12-12'
title: RL readiness の固定 val pilot と4モデルの所要時間見積り
issue: 4370
members:
- run-i4370-m2-readiness-pilot-batch2
- run-i4370-mixed-sft-epoch-01-readiness-pilot
- run-i4370-mixed-sft-epoch-02-readiness-pilot
- run-i4370-mixed-sft-epoch-03-readiness-pilot
parents: []
papers: []
tags:
- rl-readiness
- pilot
status: done
config:
  split: val
  subset: pilot
  samples_per_question: 64
  seed: 0
  question_batch_size: 2
  evaluation_spec: event_vlm.rl_readiness.v1
artifacts:
  run_dir: knowledge/runs/group-i4370-readiness-pilot
  time_estimates: knowledge/runs/group-i4370-readiness-pilot/time-estimates.json
summary_impact: updated
---

## 工程別の実測

事前固定した A1 64問・DB QA 48問に対して、各モデルで N=64、seed 0、2問同時投入を使用した。未学習 M2 の LSF 4302 と混合 SFT の LSF 4303 で生成・token entropy・採点が完了した。4モデルで全112問の prompt token digest とサンプル位置を照合した。混合 SFT は #3696 の統合重みとモデル digest が一致した。各工程はプロセスの壁時計秒、LSF 実行はいずれも meiji-ia の A100 80 GB 排他。

| モデル | 生成 秒 | entropy 秒 | 採点 秒 | 生成 token | 打ち切り率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [未学習 M2](000055-run-i4370-m2-readiness-pilot-batch2.md) | 1,701.35 | 1,137.19 | 10.41 | 7,269,633 | 96.51% |
| [混合 SFT epoch-01](000056-run-i4370-mixed-sft-epoch-01-readiness-pilot.md) | 1,619.27 | 1,078.38 | 11.43 | 6,508,590 | 73.74% |
| [混合 SFT epoch-02](000057-run-i4370-mixed-sft-epoch-02-readiness-pilot.md) | 1,576.34 | 1,023.27 | 10.78 | 6,010,870 | 60.81% |
| [混合 SFT epoch-03](000058-run-i4370-mixed-sft-epoch-03-readiness-pilot.md) | 1,502.48 | 997.03 | 10.44 | 5,790,485 | 56.57% |

2問投入は未学習 M2 の生成を21.76%短縮した。1問投入との対応付き比較は全20指標で差の95%区間がゼロを含んだ。4問投入では pass@64 の低下が見られたため、2問投入を採用した。[1問投入の基準](000053-run-i4370-m2-readiness-pilot-baseline.md) · [4問投入の比較](000054-run-i4370-m2-readiness-pilot-batched.md) · [2問投入の比較](000055-run-i4370-m2-readiness-pilot-batch2.md)

## 固定 pilot の指標

A1 完全一致と DB QA 正誤を合算した。zero-variance は階層報酬の群。全 Cover 閾値、有効回答に条件付けた entropy、思考終端・打ち切り・構文失敗、各95%クラスタ bootstrap 区間はモデル別の採点要約に保存した。

| モデル | pass@1 | pass@64 | Cover@0.50 | 全回答 entropy (nats) | 全 token entropy (nats) | zero-variance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 未学習 M2 | 0.38% | 9.82% | 0.00% | 0.12455 | 0.38227 | 79.13% |
| 混合 SFT epoch-01 | 12.97% | 66.96% | 9.82% | 0.53115 | 0.42744 | 37.39% |
| 混合 SFT epoch-02 | 23.33% | 74.11% | 19.64% | 0.63217 | 0.42842 | 28.46% |
| 混合 SFT epoch-03 | 25.96% | 79.46% | 25.00% | 0.64379 | 0.41918 | 25.00% |

混合 SFT epoch-03 は pilot で pass@1・pass@64 が最も高く、zero-variance rate が最も低かった。epoch-02 と epoch-03 の pass@1・pass@64 の95%区間は重なった。比較分母は固定112問、45クラスタ、生成 seed 0。既存のモデル比較は [混合SFT](000048-group-i3696-m2-mixed-sft-vs-baseline.md) と [#4018 GRPO](000051-group-i4018-m2-thinking-grpo-controlled.md) を参照。

## 固定 val 全1,267問の所要時間

1モデルあたり A1 848問・DB QA 419問に N=64 で各81,088 completion。1 GPU で直列に回したときの3工程の点推定は **31.46時間**、出力長と速度を動かした感度範囲は **22.58〜44.08時間**。キュー待ちと Drive 同期は別途掛かる。本評価の実施は人間の判断待ち。

| モデル | 生成 token 百万 | 生成 時間 | entropy 時間 | 採点 時間 | 合計 時間 | 感度範囲 時間 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 未学習 M2 | 81.97 | 5.13 | 3.51 | 0.03 | 8.66 | 7.14–10.91 |
| 混合 SFT epoch-01 | 72.08 | 4.72 | 3.22 | 0.04 | 7.98 | 5.71–10.95 |
| 混合 SFT epoch-02 | 66.03 | 4.46 | 3.03 | 0.03 | 7.53 | 4.83–11.12 |
| 混合 SFT epoch-03 | 63.10 | 4.33 | 2.93 | 0.03 | 7.29 | 4.90–11.09 |
| **計** | 283.18 | 18.64 | 12.68 | 0.14 | **31.46** | 22.58–44.08 |

A1 の出典3区分と DB QA 12問種で層を作った。各層で pilot の1問あたり平均生成長を求め、当該層の全 val 問数と64を掛けて合計した。例えば epoch-03 の pilot 平均生成長は A1 706 token、DB QA 944 tokenで、全 val では相対的に A1 の比重が高い。全層の件数、長さ、時間の分解、丸め前の値は [見積り JSON](../../runs/group-i4370-readiness-pilot/time-estimates.json) に保存した。

生成ではモデル初期化とプロセス開始・終了を固定し、映像準備と保存等の残りを問数比（1,267/112）、vLLM 内の実行を生成 token 数比で伸ばす。entropy は HF モデルロードと前処理を固定し、teacher forcing と計算・保存の時間を生成 token 数比で伸ばす。採点は問数比で伸ばす。見積りは A100 上の pilot 実測スループットと動画・入力条件を前提にする。

下側と上側は各層の pilot 問別平均長の10・90パーセンタイルを使い、生成と entropy のスループットをそれぞれ1.2倍・0.8倍にした。上側は entropy 前処理も問数比で伸ばした。DB QA 各問種は pilot 4問なので、全 val の長さ分布とバッチ充填率には幅がある。キュー順と Drive 転送時間も壁時計時間に影響する。

## ジョブと保存

M2 の受理結果は 4302、混合 SFT 3点は 4303 に保存した。4303 の Drive 記録は preflight から完了まで2時間13分56秒、送信から完了まで2時間16分25秒。先行ジョブの LSF 実行合計2時間40分02秒と、4303 の実行上限4時間30分を足しても7時間10分02秒で、8時間の枠内。4301 は合成モデル digest とディレクトリ単体 pin の取り違えで停止し、70秒を先行ジョブの合計に含めた。3モデルの実ファイルを元記録と照合し、正しい pin を使った4303で3点を完了した。
