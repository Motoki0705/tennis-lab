# 明治 V6 全試合 DP の入力・制約アブレーション

[#3390](https://github.com/Motoki0705/tennis-lab/issues/3390) は、C18 が採用した全試合 DP の入力を段階的に加え、得点辺間の制約を一項目ずつ緩めた場合の寄与を測る。条件・判断基準・予算は [事前計画](plan.md) に固定した。入力は明治 V6 の同じ1試合、境界は観測、初回サービス・エンド・個人順は不明。

## 判断

- **ID・root と手首は必須化を見送る。** ID・root で6点、手首で6点の正しい確定が回復した。両方とも val の回復0点で、手首追加はサーブ結果の正解包含も65/79から60/79に低下した。C18 の対照 `wrists-auto` は後続比較の固定条件として使う。 [固定前の判断](selection.json) · [点別の変化](evidence/final.json)
- **サービス順、チェンジサイド、ゲーム内点数の連続性を維持する。** 解除により、各々33・3・15点で正しかった項目の少なくとも一つが保留になった。3条件とも誤確定と正解候補の脱落は0件だった。 [解除条件の集計](evidence/metrics.json)
- **詳細 SMPL 姿勢の必須化を見送る。** V6 の詳細注釈を使う今回の下流推論で、COCO17 に加える固有の観測を定義できなかった。184,912選手フレーム中、root 184,176・片手首以上184,084・SMPL 183,561が有効で、train・val のエンド既知の確実なサーブ77件中75件で、接触窓内に球・注釈 coverage・同側手首が同時に有効だった。配置済み root は SMPL の joint 0。詳細姿勢を加えた場合の精度は未測定。 [入力マスクの記録](plan.md#詳細-smpl-姿勢の見送り)

## 比較結果

勝者エンド・単一スコア・終了原因は **正解／確定／参照**、ゲーム終了は **照合／予測／参照**。各項目の確定精度は確定数、coverage は参照数を分母とする。たとえば C18 対照の勝者エンドの確定精度は46/46、coverage は46/69。全条件で採点可能な点・試行項目の誤確定0件、停止0クリップ、点検出69/69、試行検出94/94だった。得点後と正解遷移の包含はいずれも69/69で、正解を一つの系列として保持した。候補数は点ごとのスコア投影の重複を除いた値。 [項目別・split 別の精度と coverage](evidence/facts.csv) · [検出・停止・候補数](evidence/metrics.json)

| 条件 | 勝者エンド | 得点後の単一解 | ゲーム終了 | 終了原因 | 得点後候補数の中央値／最大 |
|---|---:|---:|---:|---:|---:|
| 詳細イベント・球3D | 38/38/69 | 3/3/69 | 4/4/9 | 35/35/62 | 4/18 |
| ＋ID・root（自動） | 40/40/69 | 4/4/69 | 8/8/9 | 35/35/62 | 3/8 |
| ＋手首（自動、C18 対照） | 46/46/69 | 5/5/69 | 8/8/9 | 35/35/62 | 2/8 |
| ＋ID・root（GT ID 診断） | 40/40/69 | 4/4/69 | 8/8/9 | 35/35/62 | 3/8 |
| ＋手首（GT ID 診断） | 46/46/69 | 5/5/69 | 8/8/9 | 35/35/62 | 2/8 |
| サービス順を解除 | 37/37/69 | 2/2/69 | 5/5/9 | 35/35/62 | 8/38 |
| チェンジサイドを解除 | 45/45/69 | 5/5/69 | 7/7/9 | 35/35/62 | 2/8 |
| ゲーム内点数の連続性を解除 | 36/36/69 | 3/3/69 | 7/7/9 | 35/35/62 | 8/20 |
| 3クラスに縮約 | 32/32/69 | 4/4/69 | 8/8/9 | 21/21/62 | 2/10 |

元の局所推定と同条件の前向き DP が保留し、全試合 DP で正しい勝者エンドを回復したのは、球3Dで2点、ID・root 追加で4点、手首追加で10点。後者のうち `clip_028` は test の回復で、ID・root までの全試合 DP でも保留だった。ID・root の回復は train／val／test で6／0／0点、手首は5／0／1点。手首で脱落した正解候補5件はいずれも最初より後のサーブ結果で、確定正解は60/79で一致した。 [点別の保留・候補数](evidence/points.csv) · [回復・消失の項目](evidence/final.json)

得点後の正解を両条件が含む点での候補数比の中央値は、ID・root の追加で全体1.0、test の11点で0.545だった。事前基準0.8を満たしたのは test の絞り込みで、test の新規確定は0点。手首追加は全 split で1.0。サービス順解除は全体2.0（val 5.0）、ゲーム内点数の連続性解除は全体3.0、チェンジサイド解除は全体1.0。全条件の最小棄却群数は1だった。GT ID と自動 ID の全試合 DP 採点結果は、観測段階が同じ場合は一致した。 [対応点の比と split 別判定](evidence/final.json)

結果は同じ1試合の連続する公開クリップと採用注釈に条件付けられる。開始・サーブ時刻の参照は入力と注釈の出典を共有する。終了原因は既知62点。C1 の全69点の来歴は AI 草案68点・人間の訂正1点、信頼度は high 58点・low 11点。 [C18 の参照監査](../run-i3353-match-sequence/README.md#条件と採点) · [今回の参照監査](evidence/metrics.json)

## 診断条件

サービス順、チェンジサイド、ゲーム内点数の連続性の解除は1条件ずつ指定する。各得点辺は C12 の元の前後状態で採点し、規則の適用を緩めた接続は診断として扱う。最小棄却経路に残った差分接続の前後状態は、各CSVの状態 ID で [状態表](evidence/diagnostic-states.csv) を引いて確認できる。 [サービス順 2,116件](evidence/without-service-order.csv) · [チェンジサイド 38件](evidence/without-end-changes.csv) · [ゲーム内点数 3,296件](evidence/without-game-boundary.csv)

縮約条件は V6 の注釈を **serve・hit・bounce** として使う。元の `service_let`・`net_in`・`net_fault` 31接触は種別を取り除き、飛行の連続性を保留できるように時刻窓を維持する。レットによる同じ試行のやり直し、レット後のバウンドの除外、ネットでの終端とネット通過後の継続を区別する直接の根拠が失われる。着地や返球の根拠は縮約した列から再計算する。#2712 の Shot・Bounce・Net とは異なる写像である。

## 実行証拠と予算

事前計画 `101db767b6009834fd64e80ae1493e6d437afc8a` の後、`d3604c5cf6a66eb95131f00f0d445b4318b57a32` で開発の9条件を採点した。設定・コード・入出力のハッシュを `d8f9f501f3af9dac9bb77b4b22c4763277e44422` に固定し、同じ9条件を1バッチで一度だけ test 採点した。C18 対照の正規化 SHA-256 は両バッチで C18 修正後の記録と一致した。 [開発実行記録](evidence/development.json) · [固定実行記録](evidence/final.json) · [test 開始の記録](evidence/test-start.json) · [C18 のハッシュ](../run-i3353-match-sequence/receipts-after-review.json)

CPU 1プロセスで逐次実行し、成功した開発・固定バッチは合計680.87 CPU秒。最長はチェンジサイド解除の68.24壁時計秒、最大 RSS は2,273,216 KiB、辺数の最大は9,761,600。初回の開発ジョブは共有データのパス解決で11.52壁時計秒で停止し、採点前に修正した。最終的な計測は各条件120秒・3 GiB、前処理を含め45 CPU分の範囲内だった。

## 実行手順

独立した再現は、開発 HEAD `d3604c5cf6a66eb95131f00f0d445b4318b57a32` を起点とする新しい worktree のリポジトリルートで行う。開発バッチは固定 V6 から C16 の候補を生成し、C18 対照を先に照合して train・val を採点する。`freeze` は入力・コード・開発結果のハッシュを `selection.json` に書く。そのファイルをコミットした後に `final` を実行する。固定バッチは開発ディレクトリに `test-start.json` を作って一度だけ採点する。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
.venv/bin/python -B -m knowledge.runs.run-i3390-match-sequence-ablation.ablate development outputs/meiji-sequence-ablation-development
.venv/bin/python -B -m knowledge.runs.run-i3390-match-sequence-ablation.ablate freeze outputs/meiji-sequence-ablation-development
git add knowledge/runs/run-i3390-match-sequence-ablation/selection.json
git commit -m 'Freeze Meiji match sequence ablations before test'
.venv/bin/python -B -m knowledge.runs.run-i3390-match-sequence-ablation.ablate final outputs/meiji-sequence-ablation-development outputs/meiji-sequence-ablation-final
```

固定計測時の生 JSON は `outputs/meiji-sequence-ablation-development-2` と `outputs/meiji-sequence-ablation-final` に保存した。各ファイルの SHA-256 は実行記録に含まれる。保存済み出力を照合して、集計と接続の状態表を再生成する場合は次を実行する。

```bash
.venv/bin/python -B knowledge/runs/run-i3390-match-sequence-ablation/summarize.py \
  outputs/meiji-sequence-ablation-development-2 outputs/meiji-sequence-ablation-final \
  knowledge/runs/run-i3390-match-sequence-ablation/selection.json outputs/meiji-sequence-ablation-evidence
```
