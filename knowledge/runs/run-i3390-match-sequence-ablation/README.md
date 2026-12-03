# 明治 V6 全試合 DP の入力・制約アブレーション

[#3390](https://github.com/Motoki0705/tennis-lab/issues/3390) は、C18 が採用した全試合 DP の入力を段階的に加え、得点辺間の制約を一項目ずつ緩めた場合の寄与を測る。条件・判断基準・予算は [事前計画](plan.md) に固定した。入力は明治 V6 の同じ1試合、境界は観測、初回サービス・エンド・個人順は不明。

## 診断条件

サービス順、チェンジサイド、ゲーム内点数の連続性の解除は、互いに独立した条件として指定する。診断の各得点辺は C12 の元の前後状態で採点する。接続に使う状態の一致条件を緩め、接続前後に差がある場合は解除項目と両状態を `diagnostic_connections` に記録する。`score_after_ratio` は各条件のグラフで棄却数を使わず得られる候補集合に対する比である。

縮約条件は V6 の注釈を **serve・hit・bounce** として使う。元の `service_let`・`net_in`・`net_fault` 31接触は種別を取り除き、飛行の連続性を保留できるように時刻窓を維持する。レットによる同じ試行のやり直し、レット後のバウンドの除外、ネットでの終端とネット通過後の継続を区別する直接の根拠が失われる。着地や返球の根拠は縮約した列から再計算する。#2712 の Shot・Bounce・Net とは異なる写像である。

## 実行手順

リポジトリルートで実行する。開発バッチは固定 V6 から C16 の候補を生成し、C18 対照を先に照合して train・val を採点する。候補 JSON と実行結果は指定した新規出力先に保存する。`freeze` は入力・コード・開発結果のハッシュを `selection.json` に書く。そのファイルをコミットした後に `final` を実行する。固定バッチは開発ディレクトリに `test-start.json` を作って一度だけ採点する。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
.venv/bin/python -B -m knowledge.runs.run-i3390-match-sequence-ablation.ablate development outputs/meiji-sequence-ablation-development
.venv/bin/python -B -m knowledge.runs.run-i3390-match-sequence-ablation.ablate freeze outputs/meiji-sequence-ablation-development
git add knowledge/runs/run-i3390-match-sequence-ablation/selection.json
git commit -m 'Freeze Meiji match sequence ablations before test'
.venv/bin/python -B -m knowledge.runs.run-i3390-match-sequence-ablation.ablate final outputs/meiji-sequence-ablation-development outputs/meiji-sequence-ablation-final
```
