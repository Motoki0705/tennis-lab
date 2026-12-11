---
id: run-i4334-rl-readiness-4018-reanalysis
type: run
task: event_vlm
sequence: 52
recorded_at: '2026-12-11'
title: 思考ありGRPOの既存 rollout と val サンプルの CPU 再解析
issue: 4334
provider: codex
date: '2026-12-11'
status: done
config:
  evaluation_spec: event_vlm.rl_readiness.v1
  training_commit: d6f499be73a11b7e839e976877b223fabe5e7caf
  train_samples_per_group: 8
  val_samples_per_question:
  - 16
  - 8
  cover_thresholds:
  - 0.05
  - 0.1
  - 0.25
  - 0.5
  - 0.75
  - 0.9
  gpu_used: false
metrics:
  train_rounds_matched: 40
  ppo_steps_matched: 1264
  train_completions: 80752
  run_a_zero_var_groups: 2153
  run_b_zero_var_groups: 2331
  run_a_constant_partial_groups: 694
  run_b_constant_partial_groups: 1674
  runa_val_n16_subtype_pass1: 0.566866
  runa_val_n16_subtype_pass16: 0.765931
  legacy_pass_values_matched: 156
  cpu_wall_seconds: 19.06
artifacts:
  run_dir: knowledge/runs/run-i4334-rl-readiness-4018-reanalysis
  train_rounds: knowledge/runs/run-i4334-rl-readiness-4018-reanalysis/train-rounds.csv
  train_input_digests: knowledge/runs/run-i4334-rl-readiness-4018-reanalysis/train-inputs.json
  val_sample_metrics: knowledge/runs/run-i4334-rl-readiness-4018-reanalysis/val-samples.json
parents:
- run-i4018-m2-thinking-grpo-runa-ep01
- run-i4018-m2-thinking-grpo-runb-ep01
relations: []
papers: []
tags:
- grpo
- rl-readiness
- reanalysis
summary_impact: none
repro:
  command: bash knowledge/runs/run-i4334-rl-readiness-4018-reanalysis/repro.sh outputs/rl-readiness-4334-repro
---

## 観測

meiji-ia の `/hpc_share/$USER/eval-3585` に保存された #4018 の成果物をローカル CPU で再採点した。Run A は混合 SFT epoch-01 起点、Run B は未学習 M2 起点。学習 train の各5,047群（各40,376 completion）と、学習後の A1 val 848問の既存サンプル3組を使った。train のラウンドは方策が更新される。val は各 epoch-01 モデルから収集済みの探索資料で、標準の N=64 とはサンプル数が異なる。採点・分母は [RL readiness 評価仕様](../../../src/tasks/event_vlm/rl_readiness/README.md) に従う。

### Train の GRPO zero-var

両実験の20ラウンド全てで、PPO epoch 1 の計画順と epoch 2 の shuffle を復元した。各632ステップ、合計1,264ステップで `skipped_zero_var_groups` と4桁丸めの `zero_var_group_rate` が一致した。下表の群内 pass@8 と H は A1 完全一致・DB QA 正誤を問単位で平均した値。報酬1 / 0 / 部分は skip 群の件数。R01–R19 は256群、R20 は183群。Cover@τ の推定分解能は1/8。全閾値と採点モード別の値は [ラウンド別 CSV](../../runs/run-i4334-rl-readiness-4018-reanalysis/train-rounds.csv) にある。

| R | A ログ平均 | A 報酬1 / 0 / 部分 | A p@8 | A H (nats) | A cut | B ログ平均 | B 報酬1 / 0 / 部分 | B p@8 | B H (nats) | B cut |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 33.98% | 7 / 78 / 2 | 39.06% | 0.459 | 70.85% | 73.05% | 0 / 187 / 0 | 0.00% | 0.121 | 95.17% |
| 2 | 14.84% | 9 / 26 / 3 | 50.39% | 0.731 | 48.29% | 37.89% | 0 / 95 / 2 | 3.91% | 0.362 | 78.17% |
| 3 | 13.67% | 16 / 9 / 10 | 67.97% | 0.806 | 33.40% | 31.25% | 0 / 59 / 21 | 3.12% | 0.434 | 53.56% |
| 4 | 14.06% | 26 / 2 / 8 | 72.27% | 0.849 | 23.93% | 30.86% | 0 / 46 / 33 | 8.59% | 0.411 | 45.85% |
| 5 | 22.27% | 33 / 0 / 24 | 66.02% | 0.731 | 14.06% | 37.50% | 0 / 38 / 58 | 6.64% | 0.353 | 37.55% |
| 6 | 34.77% | 63 / 0 / 26 | 77.73% | 0.589 | 6.01% | 43.75% | 1 / 6 / 105 | 16.41% | 0.344 | 22.71% |
| 7 | 39.45% | 70 / 0 / 31 | 74.61% | 0.552 | 3.61% | 57.03% | 3 / 0 / 143 | 17.58% | 0.348 | 11.47% |
| 8 | 48.44% | 86 / 0 / 38 | 74.61% | 0.435 | 2.59% | 60.16% | 9 / 0 / 145 | 23.05% | 0.382 | 4.79% |
| 9 | 53.91% | 87 / 0 / 51 | 72.27% | 0.372 | 1.46% | 30.08% | 12 / 0 / 65 | 25.00% | 0.495 | 1.66% |
| 10 | 50.00% | 79 / 0 / 49 | 73.44% | 0.400 | 0.83% | 24.22% | 6 / 0 / 56 | 21.48% | 0.571 | 2.54% |
| 11 | 51.95% | 81 / 0 / 52 | 74.61% | 0.356 | 0.49% | 28.91% | 7 / 0 / 67 | 27.34% | 0.538 | 0.98% |
| 12 | 48.05% | 79 / 0 / 44 | 75.78% | 0.406 | 0.39% | 38.28% | 14 / 0 / 84 | 32.03% | 0.479 | 1.37% |
| 13 | 46.48% | 78 / 0 / 41 | 77.34% | 0.426 | 0.05% | 50.39% | 19 / 0 / 110 | 36.72% | 0.478 | 1.81% |
| 14 | 57.42% | 95 / 0 / 52 | 75.78% | 0.336 | 0.15% | 50.78% | 24 / 0 / 106 | 40.23% | 0.503 | 0.44% |
| 15 | 54.69% | 88 / 0 / 52 | 72.66% | 0.345 | 0.59% | 48.05% | 13 / 0 / 110 | 39.06% | 0.526 | 1.22% |
| 16 | 57.42% | 101 / 0 / 46 | 76.56% | 0.354 | 0.83% | 58.20% | 12 / 0 / 137 | 32.81% | 0.439 | 0.78% |
| 17 | 56.25% | 98 / 0 / 46 | 77.73% | 0.347 | 0.54% | 55.86% | 22 / 0 / 121 | 42.19% | 0.447 | 0.98% |
| 18 | 49.22% | 85 / 0 / 41 | 75.78% | 0.409 | 1.17% | 62.11% | 33 / 0 / 126 | 39.84% | 0.404 | 2.29% |
| 19 | 59.38% | 101 / 0 / 51 | 75.78% | 0.324 | 0.54% | 55.86% | 27 / 0 / 116 | 39.84% | 0.430 | 1.71% |
| 20 | 48.36% | 62 / 0 / 27 | 80.33% | 0.406 | 1.09% | 51.12% | 24 / 0 / 69 | 51.91% | 0.465 | 3.07% |

R20 の群を等しく数えた zero-var 率は A が 48.6339%、B が 50.8197%。ログのステップ平均は A が 48.3633%、B が 51.1158%。最後の7群のステップも、16群のステップと同じ重みを持つため差が出る。

全ラウンドの skip は A 2,153群（全報酬1が1,344群、全報酬0が115群、部分報酬が694群）、B 2,331群（226群、431群、1,674群）。A1 の評価側／報酬側の完全一致判定は A の R03 で1/26,792件が異なった。打ち切られた出力のうち、評価器が正しい回答を抽出できた1件で報酬が0になった。B の完全一致判定は26,792件全て一致した。大分類の判定は A が1/25,904件不一致、B が0/25,904件。

### 保存済み A1 val

大分類・詳細分類の分母は resolved 816問。A1 完全一致と補助の二値 zero-var の分母は全848問。種別ごとの旧 `summary.json` と全体・出典別の pass 値を照合し、A の N=16 で60項目、A/B の N=8 で各48項目が6桁丸めで一致した。

| 保存サンプル | N | 詳細 p@1 | 詳細 p@N | 詳細 Cover@0.50 | 詳細 H (nats) | 詳細 有効 H (nats) | 二値 zero-var |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Run A epoch-01 | 16 | 0.566866 | 0.765931 | 0.587010 | 0.379657 | 0.338891 | 0.686910 |
| Run A epoch-01 | 8 | 0.565104 | 0.729167 | 0.589461 | 0.343793 | 0.306598 | 0.676887 |
| Run B epoch-01 | 8 | 0.242494 | 0.275735 | 0.251225 | 0.195226 | 0.172259 | 0.916274 |

テキストのみの記録なので、打ち切り率、生成 token 長、階層報酬 zero-var、token entropy は欠測。出典別の指標とクリップ bootstrap 区間を [val 指標 JSON](../../runs/run-i4334-rl-readiness-4018-reanalysis/val-samples.json) に保存した。

## 考察

Run B は R01 の skip 187群が全報酬0だった。後半は打ち切りが減っても、全正解より部分報酬で揃う群が多かった。skip 率だけでは学習信号を失った理由が見えない。Run A も後半に skip 率が増えるが、全報酬1の群が大きな割合を占める。この違いは #4018 の単一 seed の訓練中に得た記述結果であり、RL 前モデルの held-out 比較では各チェックポイント上で同じ v1 条件のサンプルが要る。

`summary_impact: none`。旧 val 指標は再現し、学習中の skip の内訳を追加した。[#4018 の対照実験](000051-group-i4018-m2-thinking-grpo-controlled.md) に基づく現在の比較結果と採用判断はそのまま適用できる。

## 再現

repo ルートで実行する。入力は meiji-ia の保存済みデータを読み取りで取得する。

```bash
bash knowledge/runs/run-i4334-rl-readiness-4018-reanalysis/repro.sh outputs/rl-readiness-4334-repro
```

取得済みの `source` ディレクトリは `.venv/bin/python -m scripts.analysis.event_vlm_rl_readiness reanalyze-4018 --source-root ... --output ...` から再利用できる。保存側の run・rollout・plan・updates・val samples・summary の SHA-256 は [学習入力 JSON](../../runs/run-i4334-rl-readiness-4018-reanalysis/train-inputs.json) と val 指標 JSON に記録した。
