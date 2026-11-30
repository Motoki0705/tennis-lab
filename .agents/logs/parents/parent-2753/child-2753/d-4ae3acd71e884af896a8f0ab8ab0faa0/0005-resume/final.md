規則 `point-outcome-v2/s4_geometry.v2` を維持し、確定GTのSHA-256 `6e95776e4fb5aefbc3faa105898d2a65d32497842e59e87beb099c15d8abca02` をコードに固定しました。固定コミットで両モードを含む全69点を**一度だけ**評価しました。train/valの116予測は開発時の判定と一致しました。

- 実装HEAD `cbecbdb13657d136b1ab2e87ba4c1129b31281c3`。[PR #2827](https://github.com/Motoki0705/tennis-lab/pull/2827)
- 記録HEAD `cf691113a981cc80409061d7c93f0b26859e8d0e`。[記録PR #2904](https://github.com/Motoki0705/tennis-lab/pull/2904)

### 終了推定

| 対象 | GT | 入力 | 勝者coverage | 勝者正解/判定 | 原因macro F1 | 原因誤確定/判定 |
|---|---|---|---:|---:|---:|---:|
| test | 全点 | oracle_v4 | 10/11 | 10/10 | 0.833 | 1/9 |
| test | 全点 | auto_events | 2/11 | 2/2 | 0.125 | 0/1 |
| test | low除外 | oracle_v4 | 10/10 | 10/10 | 0.833 | 1/9 |
| test | low除外 | auto_events | 2/10 | 2/2 | 0.125 | 0/1 |
| 全体 | 全点 | oracle_v4 | 49/69 | 49/49 | 0.832 | 1/47 |
| 全体 | 全点 | auto_events | 34/69 | 34/34 | 0.591 | 2/32 |
| 全体 | low除外 | oracle_v4 | 46/58 | 46/46 | 0.836 | 1/44 |
| 全体 | low除外 | auto_events | 31/58 | 31/31 | 0.584 | 2/30 |

全体の原因集計から `unknown` 7点を除外しました。終端時刻のGT欠測は全体13点、low除外後6点です。auto_eventsの時刻絶対誤差は中央値・p90・最大が全体で **1 / 3 / 49フレーム**（0.017 / 0.050 / 0.817秒）、low除外後で **1 / 3.6 / 49フレーム**。testでは比較できた2組が一致しました。oracle_v4はGTと共通のV4イベントを使うため、比較した全組で時刻差0でした。[split別・原因別の全指標](https://github.com/Motoki0705/tennis-lab/blob/cf691113a981cc80409061d7c93f0b26859e8d0e/knowledge/runs/run-i2753-point-outcome-score-eval/metrics.md)

### 採点連鎖

全69点の完全一致数です。回復は再アンカーの成功数/試行数です。

| 入力 | 方針 | 勝者 | 得点前 | 得点後 | ゲーム・試合境界 | 回復 | unknown |
|---|---|---:|---:|---:|---|---:|---:|
| A 手動勝者 | P0・P1・P2各々 | 69 | 69 | 69 | 9/9・1/1 | — | 0 |
| B oracle_v4 | P0 | 1 | 2 | 1 | 0/9・0/1 | — | 68 |
| B oracle_v4 | P1 | 7 | 16 | 7 | 0/9・0/1 | 5/8 | 62 |
| B oracle_v4 | P2 | 49 | 69 | 49 | 9/9・1/1 | 19/20 | 20 |
| B auto_events | P0 | 1 | 2 | 1 | 0/9・0/1 | — | 68 |
| B auto_events | P1 | 7 | 16 | 7 | 0/9・0/1 | 3/8 | 62 |
| B auto_events | P2 | 34 | 69 | 34 | 5/9・0/1 | 18/34 | 35 |

(A) の停止と、得点後の誤出力は0件でした。(B) の非一致は保留によるもので、最長はoracle_v4でP0/P1/P2順に68/30/2点、auto_eventsで68/39/6点でした。(B) で全点を完走した方針はありませんでした。

誤確定・保留は41クリップ、61行です。主な障害の件数はoracle_v4 / auto_events順に、自動イベントの欠落・誤り **0/31**、着地・ライン **6/1**、規則・採点境界 **4/0**、終端・3D観測不足 **10/2**、GT側の不確かさ **3/4**。clip_028は3Dがロング、映像GTがワイドと判定しました。clip_046は自動列でボレーが欠け、終端が49フレーム遅れました。[ポイント別の根拠](https://github.com/Motoki0705/tennis-lab/blob/cf691113a981cc80409061d7c93f0b26859e8d0e/knowledge/runs/run-i2753-point-outcome-score-eval/errors.md)

関連テスト45件とpre-commitが通過しました。#2904のCIは成功し、#2827のCIは実行中です。#2904はGT規約を参照するため #2902 が先行します。GTはclip_008のみ人間訂正で、68点はAI由来です。clip_028の追加確認と、学習モデル・VLM・音声を次に比較するかは親判断に引き継ぎます。音声・OCRを使う(C)は未実施です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}