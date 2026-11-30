# #2937 Meiji v5 の Auto ポイントと統計

状態機械の出力を PostgreSQL に保存し、oracle と observed の両方で、同じ69クリップの試行・終了原因・勝者と Auto の統計を検証した。実装は `3fa63ad426503ae906bc024ef8ebdbd1dad44076`。実測は PostgreSQL 17 と CPU で取得した。 [実装コミット](https://github.com/Motoki0705/tennis-lab/commit/3fa63ad426503ae906bc024ef8ebdbd1dad44076)

## 入力

| 項目 | 固定した入力 |
|---|---|
| Auto | `meiji_4cam/multiview-v5`、manifest `50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7` |
| 選手 | C2 の本番 `auto_link`、sidecar `960d652cb89fb554460bf7c252a47a4f9ba894b6d0a2b00e9e66b52b3d1ab5c8` |
| 試合設定 | ダブルス、A が最初に +Y からサーブ。[match-settings.json](match-settings.json) |
| 評価 | V4 の固定 split（train 47、val 11、test 11）と確認済みスコア。終了原因 GT は ai_draft 68件・human_corrected 1件 |
| サーブ参照根拠 | C1 の `observations_v1/serves.tsv`。未知の結果も保持し、目視、着地後の返球、エースの根拠別に計数 |
| 推定器 | `point-outcome-v3/s4_geometry.v2`、点境界 `analytics.point_rule.v3`、統計 `analytics_statistics.v8` |

評価の入力 SHA-256 は各レポートに保存した。GT ファイルは保存済み予測との照合で開く。Auto の ingest と統計はシーン観測と試合設定から走り、`outcome_gt` は null。

## oracle クリップ境界

クリップ全体を1点の候補として状態機械に与えた。選手チームはルールで推定したコート側を S3 のペアに結び付けた。下表は左側が正解または検出数、右側が対応する参照数か判定数。 [oracle のレポート](evaluation-oracle.json)

| split | 開始サーブ | 終端を点の範囲に含む | 試行照合 | 番号正解 / 判定 | in/fault/let 正解 / 判定 | 原因正解 / 判定 | 原因 macro F1 | 勝者側正解 | 得点チーム正解 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 46/47 | 34/37 | 53/60 | 47/48 | 37/40 | 22/23 | .612 | 24/47 | 22/47 |
| val | 10/11 | 5/9 | 13/18 | 11/11 | 7/8 | 6/6 | .605 | 6/11 | 5/11 |
| test | 10/11 | 10/10 | 14/16 | 12/12 | 9/9 | 1/1 | .125 | 2/11 | 2/11 |
| 全体 | 66/69 | 49/56 | 80/94 | 70/71 | 53/57 | 29/30 | .589 | 32/69 | 29/69 |

- 試行照合は0.425 s以内で一対一。予測80件すべてが参照と対応し、recall は .851。結果の参照は79件、番号の参照は78件。let は0/4で、in は48/69、fault は5/6だった。
- C1 の根拠別の結果正解 / 判定は、バウンド後の返球47/48、目視の選択例5/8、エース1/1。参照数はそれぞれ68、10、1件。結果自体の参照が不明の15試行も詳細レポートに保持した。
- 勝者側は32件判定して誤り0。37件は保留し、うち接触側不明14件、最初のバウンド前に捕球7件。側から得点チームへの写像でさらに3件を保留した。サーブ側チームは63/69件が正解だった。
- 終端を照合できた30件の絶対誤差は中央値1フレーム、p90 2.1フレーム、最大49フレームだった。#2753 の評価と比較するためのオフライン得点後一致は P0/P1/P2 で1/7/32。検証対象の Auto 統計はスコア復元を使わない。

## observed 境界

与えた各クリップ内で、検出したサーブ候補とショット間隔から点を推定した。69本で各1点となった。各クリップの境界、サーブ試行、終了原因、勝者の集計は上表と一致した。2つの集計で照合した1,686セルの状態・推定種別・分子・分母・値・端点もすべて一致した。 [observed のレポート](evaluation-observed.json)

初回の手法は9クリップを2点に分け、78点と数えた。train/val の8件では、fault・letから4.8〜7.0 s空いた後に、同じエンド・サービスコートからサーブを打ち直していた。未決着の点を続ける規則をこの8件から選び、その設定で test の1件も1点に戻った。今回の統合では統計適格なショットで区切りを作るようにし、再計測して過分割0件を確認した。全体映像からの点境界の精度は #2961 で評価する。 [初回のレポート](evaluation-observed-initial.json) · [前任の継続規則適用後](evaluation-observed-v2.json)

## Auto の集計セル

C2 は C1 統合後の `analytics_statistics.v7` の出力で、同じ +Y の設定と同じ sidecar を使った。セルキーは指標・subject・集計条件。点 subject にはクリップとクリップ内の順序を使った。 [C2 の実行条件](../run-i2935-v5-analytics-modes/README.md) · [照合結果](comparison.json)

| モード | セル | complete | partial | unavailable | 参考推定 |
|---|---:|---:|---:|---:|---:|
| C2 Auto | 1,548 | 0 | 8 | 1,540 | 8 |
| C3 Auto oracle | 1,686 | 2 | 108 | 1,576 | 110 |
| C3 Auto observed | 1,686 | 2 | 108 | 1,576 | 110 |

共通1,548セルのうち102セルが算出不可から参考推定に移った。complete は両チームの `point.played_count`（各69点）。partial への移行100セルは、勝率、サーブ率・件数、終了原因など。追加した138セルは69点のラリー指標2種で、この入力ではすべて算出不可だった。スコアやゲームの指標は C4 #2938 の範囲。

## 再現

実装コミットの checkout をカレントディレクトリとし、実行コードと入力を固定する。C2 の [repro.sh](../run-i2935-v5-analytics-modes/repro.sh) で生成した `auto-link` と `auto/metrics.json` を指定する。PostgreSQL の `DATABASE_URL` と既存の owner team ID を用意する。

```bash
OWNER="$owner" LINKS="$links" C2_AUTO_METRICS="$c2_metrics" OUT=outputs/2937-replay \
  bash "$record_checkout/knowledge/runs/run-i2937-auto-point-rule-stream/repro.sh"
```

| モード | ingest | 統計生成 | 保存結果の評価 |
|---|---:|---:|---:|
| oracle | 16.46 s | 11.20 s | 5.40 s |
| observed | 13.51 s | 10.59 s | 4.19 s |

セットアップと集計を含むローカルジョブは75.62 sで終了値0。 [split 別指標と集計](metrics.json)

未分割動画150〜450 sのボール先行1段目と全長の外挿は、パイロットの実行記録にある。 [ボール先行の実測](../run-i2937-b2-ball-first-pilot/README.md)
