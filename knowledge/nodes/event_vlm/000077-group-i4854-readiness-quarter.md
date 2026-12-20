---
id: group-i4854-readiness-quarter
type: group
task: event_vlm
sequence: 77
recorded_at: '2026-12-21'
title: 固定 val 317問の RL readiness と GRPO 前後の伸び（4モデル・1024 token）
issue: 4854
members:
- run-i4854-m2-readiness-quarter
- run-i4854-epoch-01-readiness-quarter
- run-i4854-epoch-02-readiness-quarter
- run-i4854-epoch-03-readiness-quarter
parents:
- group-i4370-readiness-pilot
- group-i4018-m2-thinking-grpo-controlled
papers: []
tags:
- rl-readiness
- quarter
status: done
summary_impact: none
artifacts:
  run_dir: knowledge/runs/group-i4854-readiness-quarter
---

## 結論

固定 val の層別部分集合317問では、混合 SFT epoch-03 の pass@1 が29.46%、pass@64 が82.02%で最も高かった。両指標とも epoch-03、02、01、未学習 M2 の順で、[pilot](000059-group-i4370-readiness-pilot.md) と同じ。epoch-02 と03の区間は重なる。単一 seed の点推定で、モデル間の有意差は検定していない。

[同じ1024 token 上限で学習した #4018](000051-group-i4018-m2-thinking-grpo-controlled.md) の2例では、RL 前に強かった epoch-01 起点が RL 後も上位だった。ただし大分類の改善幅は未学習 M2 起点の方が大きかった。初期値の選択には到達範囲と報酬の分散を併記し、改善幅を単独の指標で予測しない。既存の採用判断と研究サマリーを維持する。

## 317問の6指標

A1 完全一致211問と DB QA 正誤106問の質問平均。率は %、H は nats、角括弧は95%区間。Htok は生成位置から回答、問の順に平均した語彙分布の entropy、Hans は失敗カテゴリ込みの回答 entropy。Z は階層報酬で更新をスキップする群の割合。

| モデル | pass@1 | pass@64 | Cover@0.50 | Htok | Hans | Z |
| --- | --- | --- | --- | --- | --- | --- |
| [m2](000073-run-i4854-m2-readiness-quarter.md) | 0.16 [0.09, 0.25] | 5.68 [3.08, 8.59] | 0.00 [0.00, 0.00] | 0.3861 [0.3758, 0.3969] | 0.1565 [0.1322, 0.1831] | 73.74 [68.84, 78.18] |
| [epoch-01](000074-run-i4854-epoch-01-readiness-quarter.md) | 15.04 [12.36, 18.30] | 70.03 [62.38, 78.04] | 10.41 [7.44, 13.73] | 0.4434 [0.4349, 0.4534] | 0.5945 [0.5273, 0.6690] | 32.45 [26.58, 37.61] |
| [epoch-02](000075-run-i4854-epoch-02-readiness-quarter.md) | 25.91 [21.67, 30.53] | 74.76 [68.73, 80.95] | 23.66 [18.21, 30.04] | 0.4405 [0.4349, 0.4475] | 0.6792 [0.6335, 0.7323] | 23.82 [19.70, 27.31] |
| [epoch-03](000076-run-i4854-epoch-03-readiness-quarter.md) | 29.46 [24.94, 34.54] | 82.02 [76.72, 87.64] | 25.55 [19.83, 31.69] | 0.4275 [0.4225, 0.4337] | 0.6998 [0.6588, 0.7477] | 21.96 [18.53, 25.00] |

[未学習 M2](../../runs/group-i4854-readiness-quarter/m2.csv)・[epoch-01](../../runs/group-i4854-readiness-quarter/epoch-01.csv)・[02](../../runs/group-i4854-readiness-quarter/epoch-02.csv)・[03](../../runs/group-i4854-readiness-quarter/epoch-03.csv) の CSV にタスク、出典、大分類3クラス、詳細9クラス、DB QA 12問種の全推定値と分母を収録した。CSV の率は0〜1。各層の diagnostics に Z、二値報酬の補助値、思考終端・構文失敗・打ち切り率と生成長、scores に全6閾値、思考部・回答部の Htok、有効回答率と条件付き Hans がある。各 run の summary.json に終了理由、採点と報酬の不一致、報酬一定群の内訳も残した。混合 SFT は各モデルで打ち切りによる A1 完全一致と報酬の判定差が1件あった。

A1 はクリップ、DB QA はポイントをタスク内で復元抽出するクラスタ bootstrap（seed 0、2,000回、2.5・97.5百分位）。有効回答のない問は条件付き Hans の分母に入らない。寄与クラスタが2未満の区間は空欄。例えば epoch-03 の net_in は1問1クリップで、正答0から精度の上限は判断できない。DB QA の serve_result も54.30% [42.97, 65.62] だが4問4ポイントだけである。

## pilot からの変化

左から #4370 の112問、今回の生成から同じ112問を抽出した値、今回の317問。各問64回答、生成 seed 0、2問同時、入力・モデルの digest と v1 設定を照合した。共通問は A1 64問と DB QA 48問の計45クラスタ。ID で対応させ、今回の採点行と entropy から再集計した。[全体と共通問の比較表](../../runs/group-i4854-readiness-quarter/pilot.csv) の差は各値から元の pilot を引いたもの。

| モデル | pass@1 (%) | pass@64 (%) | 317問の打ち切り率 |
| --- | --- | --- | --- |
| m2 | 0.38 → 0.40 → 0.16 | 9.82 → 12.50 → 5.68 | 95.36% |
| epoch-01 | 12.97 → 12.57 → 15.04 | 66.96 → 66.07 → 70.03 | 70.92% |
| epoch-02 | 23.33 → 23.47 → 25.91 | 74.11 → 73.21 → 74.76 | 56.30% |
| epoch-03 | 25.96 → 26.02 → 29.46 | 79.46 → 77.68 → 82.02 | 50.30% |

共通問の pass@1 の差は最大でも絶対値0.41ポイント。epoch-03 は共通問で +0.06、317問で +3.50ポイント。問題構成が変わり、正答率が高い A1 の比率が57.1%から66.6%に増えた。同じ seed でも生成結果は一致せず、同じ112問を含む2標本の差を独立な追試や学習による改善とは扱えない。

## #4018 の伸びとの照合

[照合表](../../runs/group-i4854-readiness-quarter/rl.csv) は quarter の RL 前6指標と #4018 group の値を対応付ける。伸びは同ノード内で全 val の Thinking Greedy（T=0、各問1回答）の前後差を公表値から算出した。大分類・詳細は resolved 816問、DB QA は419問。右端は同ノードの学習後 T=0.7、N=8 の pass@1。DB QA の対応値は未掲載。A のみの N=16 は除いた。

| 対象 | A（epoch-01）前→後 % | B（M2）前→後 % | 伸び A / B（pt） | 学習後 pass@1 A / B (%) |
| --- | --- | --- | --- | --- |
| 大分類 | 25.00 → 72.67 | 0.00 → 52.33 | +47.67 / +52.33 | 75.11 / 52.50 |
| 詳細 | 19.49 → 54.53 | 0.00 → 25.25 | +35.04 / +25.25 | 56.51 / 24.25 |
| DB QA | 5.97 → 47.73 | 0.48 → 30.79 | +41.76 / +30.31 | 未掲載 |

quarter の大分類・詳細は resolved 204問、DB QA は106問。Z は A1 全211問または DB QA 全106問。A は B より pass@1・pass@64・両 entropy が高く、Z が低い。これらの方向は詳細と DB QA の伸びの順に一致し、大分類では逆転した。Cover@0.50 は詳細で一致、大分類で逆転、DB QA では双方0で順序が付かない。学習後の A1 pass@1 の順には一致する。学習時は同じ1024 token 枠でも、評価対象、N、decoding が異なる。quarter の pass@1 を全 val の学習後精度から直接引いていない。独立した起点は2つで、3つの評価項目を独立な反復とは数えない。

pass@1 は確率的な単発性能で、初期値が低いほど改善余地が大きい。pass@64 は有限ラベルの偶然正答にも敏感で、Cover は閾値と1/64刻みの標本比率に依存する。Htok は思考や打ち切りまで含み、Hans は誤答・失敗の多様性でも上がる。Z が低くても報酬差が最終精度に結び付く保証はない。例えば epoch-02 の A1 の Z は16.11%で epoch-03 の18.13%より低い。次に比較するなら同じ問・N・生成条件で RL 前後をそろえ、複数 seed で伸びを確認する。[#4447 の epoch-03 起点](000072-group-i4453-m2-ep03-rl-post-5120.md) は5120 token で打ち切り条件が異なるため参考に限った。

## 対象と実行証拠

全 val 1,267問の4モデル見積り31.46時間が12時間の上限を超えたため、quarter を選択した。15層ごとに val 件数の1/4を切り捨て、pilot 件数を下限に seed 4854 で補った。[抽出規則と層別件数](../../../src/tasks/event_vlm/rl_readiness/GENERATION.md#固定-val-の約25を使う-quarter)・[全質問 ID と層別・クラスタ別件数](../../runs/group-i4854-readiness-quarter/selection.json)（strata は全件、pilot、切り捨て、採用の順、clusters は全件、pilot、採用の順）。ID の SHA-256 は `d8d8c3df984efdfa105ce713c03725907eac549d88417d5be9faac3f7e84292b`。A1 は49クリップで最大12問、DB QA は11ポイントで最大22問。小さい問種の抽出率が高く、全 val の推定値としては扱わない。

全4本が commit `71ad951fc06f76a3f0fb45652c91e6a6c3093956`、生成 v1（1024 token、T=0.7）、N=64、G=8。CPU 出力枠検査の全317問で長さと token 列 digest がモデル間で一致し、最長5,595、超過0。LSF 4649 は M2 展開後の記録処理で停止し、4650 で保存値と残り3本を照合した。Drive の検査記録は `outputs/event_vlm/rl-readiness/quarter-4854/prompt-budget-71ad951fc06f`。

| モデル | LSF | run | 生成 / HF entropy / 採点 秒 | 最大 MiB | status 秒 | LSF RUN 秒 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| m2 | 4651 | `20261220T084404Z-3b70` | 4788.02 / 3260.73 / 13.15 | 80,581 | 8,186 | 8,196 |
| epoch-01 | 4652 | `20261220T121305Z-c4be` | 4418.61 / 3173.57 / 13.63 | 80,617 | 7,696 | 7,706 |
| epoch-02 | 4653 | `20261220T121414Z-10cc` | 4203.02 / 2818.87 / 12.88 | 80,619 | 7,117 | 7,127 |
| epoch-03 | 4654 | `20261220T121524Z-ea82` | 4043.57 / 2753.43 / 13.36 | 80,553 | 6,888 | 6,897 |

各工程の終了値はすべて0。各 run で317問 × 64 = 20,288件、2,536群。3ファイルの全位置（タスク・問・sample index）を照合し、欠測・重複0。生成と採点の群番号、CPU と生成の prompt、HF teacher forcing の要求と生成 digest、全 token 数、モデルと pilot の digest、Drive の取得検証記録を確認した。採点行と entropy から全層を再集計して要約と一致した。今回の HF では全語彙一括計算との直接比較は実施していない（direct_checks=0）。

4本とも gpu キューで DONE。LSF の RUN は合計29,926秒（8時間18分46秒）で、GPU 予算12時間以内に収まった。終了済みのジョブが `bjobs` から消えていたため、`bacct -l` でジョブ ID・名前・状態・キューを照合し、`bhist -a -w -n 0` の RUN 列から秒数を取得した。

最大 MiB は A100 80 GB の `gpu.csv` の観測最大値で、`status.json` と一致した。表の status 秒は同ファイルの preflight 開始から終了までで、合計29,887秒（running 起点では29,790秒）。LSF の RUN の方が各9〜10秒、計39秒長い。予算の判定には LSF の値を使った。

## 再現

[証拠一覧](../../runs/group-i4854-readiness-quarter/evidence.json) に各 run の UTC、Drive の記録・出力先、入力・重み・生成・entropy・採点と要約の SHA-256、工程別終了値・秒数、環境、実行引数を保存した。再生成する場合は上記 commit の[手順](../../../src/tasks/event_vlm/rl_readiness/README.md)で CPU 検査と生成の両方に v1 と quarter を指定する。混合 SFT では両方に各 run の checkpoint とディレクトリ単体の pin を渡す。排他 LSF の workload は各 run ノードの repro.command。N は生成器が quarter で64に固定する。

集計の再現には本記録を含む checkout のルートで以下を実行する。最初の3行で保存済みの要約から6つの CSV を作れる。共通問の再計算には検証済みの各 Drive 出力を `$RESULTS`、固定 A1 のリリースを `$A1_RELEASE`、DB QA の val JSONL を `$DB_QA_VAL` として指定する。replay.py は元の commit の集計実装を使い、全317問の要約と一致したときだけ112問を出力する。

```bash
g=knowledge/runs/group-i4854-readiness-quarter
dest=$(mktemp -d)
.venv/bin/python "$g/compare.py" "$dest"
PYTHONPATH=. .venv/bin/python "$g/replay.py" "$RESULTS" "$A1_RELEASE" "$DB_QA_VAL" "$dest/common.json"
```
