# 明治 V6 の全試合 DP を PostgreSQL に統合

`annotated_sequence` で明治 `video_000` の69クリップを保存し、C5 の31指標と C8 の32指標を生成した。入力は V6 の詳細イベント注釈、球・人物の3D観測、C16 の `match_default` 選手候補。試合開始は0–0、初回サーバー・エンド・サービス順は不明とし、観測境界、`jsta-2021.v1`、選手係数0.5、修復コスト2.0を固定した。分割は train 47、val 11、test 11。C18 は val の事前基準に届かず、人間が初回結果に基づき例外採用した。 [作業範囲](https://github.com/Motoki0705/tennis-lab/issues/3392) · [C18 の採否と修正後評価](../run-i3353-match-sequence/README.md) · [例外採用](https://github.com/Motoki0705/tennis-lab/issues/2755#issuecomment-7368669411)

## 保存と全件照合

`0009` で試合の推定実行、点と試行の投影、局所候補、支持された遷移を追加した。試合末尾までつながる最小棄却経路で、開始サーブと値が一致した項目だけを確定する。候補・保留と得点の上下限は専用表で保持し、対応の確定した69点と93試行を共通表へ投影した。共通表の点で勝者エンドとペアは各46件、終端フレームと終端イベントは各36件、終了原因は35件、得点後は5件が確定した。絶対 A/B の勝者とサーバーは各0件だった。 [DB と出典の契約](../../../src/tennis_scene/analytics/README.md#store-and-inspect-an-annotated-match-sequence)

固定 C18 `78d885b9c7b4e7dddd285b1484d1919fca21004d` の保存済み評価 JSON は点ごとの実値を省くため、同じ入力から元の C18 の投影で実値を取り出した。ペア・選手・決定打・終端イベントと棄却理由は、固定版の経路と観測から求めた。別プロセスが PostgreSQL を読み取り専用 SQL で検査し、開始イベント・フレームを鍵に突き合わせた。69クリップの点投影71行・各20項目、局所候補522行、連結遷移と棄却理由各364件、試行投影、共通点のイベント参照138件で差分は0件だった。棄却された局所候補は436件。生成した4,634,520辺のうち、保存した364辺でサーブ観測が競合した理由は4件。結合テストでは共通点から終端参照を1つ削り、監査がその差を検出することを確認した。 [SQL 照合の集計](db-audit.json) · [SQL 照合](audit_db.py) · [固定版の投影](c18_reference.py)

DB 出力と投影の照合を確定してから、旧 C18 と同じ評価用参照を開き、統合後の test を1回採点した。計時・RSS・実行 HEAD を外した JSON の SHA-256 は固定 C18 と完全一致し、変更セクションは0件だった。C14 の既存 GT・Hybrid・Auto を含む PostgreSQL `0008` の複製を `0009` に上げ、同じ旧スコープから再構成した `comparison.json` も C14 の SHA-256 と完全一致した。 [C18 の回帰](c18-parity.json) · [実行コードと入出力のハッシュ](receipts.json) · [C14 の固定ハッシュ](../run-i3276-meiji-v6-analytics/v6-reference-sha256.txt)

## C14 の V6 参照との差

C5 は C14 の `oracle` の3モード、C8 は既存 V6 配布ダンプから読み出した幾何着地あり・全確信度の GT 世代を参照した。C5 の点は開始イベントとフレームで照合し、69点すべてが対応した。指標 ID・定義版・対象・内容を表すフィルタ・bin 版を鍵とし、確認経路の差を記録した。点やペアの扱いが異なる条件を比較しており、各指標の差は変更の組み合わせを含む。 [C14 の条件](../run-i3276-meiji-v6-analytics/README.md) · [C5、C8 の指標別集計](comparison/summary.json)

| C14 の参照 | 参照セル | `annotated_sequence` | 差のあるセル | 値・件数・状態などの差 |
| --- | ---: | ---: | ---: | ---: |
| C5 Hybrid | 1,358 | 1,358 | 1,289 | 1,137 |
| C5 GT | 1,358 | 1,358 | 1,289 | 1,120 |
| C5 Auto | 1,398 | 1,358 | 1,350 | 1,350 |
| C8 GT 幾何あり | 1,646 | 1,646 | 1,577 | 1,364 |

差には値・上下限・分母と分子・候補と未判定の件数・推定種別・状態・セルの有無・確認経路・保留／除外理由を含む。Auto 固有80セルと新モード固有40セルがあった。C14 `benchmark_observed` 側では得点後の正解包含8/69、スコア連鎖の最初の停止は `clip_008`、中断61点だった。C18 は停止0、正解包含69/69。両方式で開始・帰属・観測入力の条件も異なる。 [C5 Hybrid 差表](comparison/c5-hybrid-01.csv) · [C5 GT 差表](comparison/c5-gt-01.csv) · [C5 Auto 差表](comparison/c5-auto-01.csv) · [C8 差表](comparison/c8-01.csv) · [C18 の固定結果](../run-i3353-match-sequence/review/metrics.json)

`comparison/` の各 CSV は同じ接頭辞で連番になっている。`reference_cell` と `sequence_cell` の配列順は `summary.json` の `cell_value_order`。`reason_id` は `reasons-*.csv` の同じ ID に対応する。未判定、除外、確認経路の各配列は `[label_id, 参照, 新モード]` の順で、確認経路の件数は `[候補, 採用]`。`null` はラベルがその側の集計に現れないことを示す。 [理由の表](comparison/reasons-01.csv) · [ラベル](comparison/reason-labels-01.csv) · [比較処理](compare_statistics.py)

- C5 の1,358セルは参考140、上下限360、算出不可858。C8 用の着地幾何288セルを加えると参考352、上下限360、算出不可934。点の対応が揃わない候補は `clip_039` に2行あり、`point.played_count` は69点の参考値、候補71・未判定2の部分集計になった。 `shot.unreturned_point_count` でも2行を理由付きの未判定として数えた。 [範囲別の集計](comparison/summary.json) · [保留の根拠](representative-evidence.json)
- 各経路のサーバー、試行番号、勝敗を組にして結果依存の候補を上下限に残した。絶対 A/B のサービス・リターン得点率と番号別3指標は、いずれも独立分母0で `[0,1]`。`rally.contact_count` は27/69セルに値が入り、Hybrid と GT は各32/69、Auto は0/69だった。追加の1点は終端原因が保留の `clip_027` で、確定した終端イベントの時刻不確実性全体を確認できた。 [統計の契約](../../../src/tennis_scene/analytics/README.md#store-and-inspect-an-annotated-match-sequence) · [指標別集計](comparison/summary.json)
- C8 の S4 着地幾何は観測着地と帰属が揃う分母を使い、分母があるセルは284から212になった。残る76セルは算出不可。C21 で分母が揃うセルは、追跡と着地観測を確認できる条件に対する参考値。 [C8 差表](comparison/c8-01.csv) · [観測着地の根拠](representative-evidence.json)

点・ゲーム・リターン機会を集計する24指標372セルで、保留2行の理由と根拠 ID を確認した。打球単位の6指標1,136セルは421打球を対象とし、保留クリップ内の未対応打球候補4件も打球の対象に含まれた。点 ID ごとに出すラリー2指標138セルは対応した69点を使い、保留2行は coverage に記録した。 [全指標の母集団の確認](population-audit.json) · [確認手順](audit_populations.py)

## 統計から観測までの照会例

| DB のセル ID | 実際に取得した根拠 |
| ---: | --- |
| 177 | `clip_000` の `rally.contact_count` は1点で4打球。点1の終端 `e007` はクリップ326±1、cam0 の原フレーム10481。終端原因は `net_error`。打球 `e006` は299、cam0 の原フレーム10454で、幾何4の着地は `net_stopped` で保留。 |
| 204 | `clip_027` は終了原因を保留したまま終端 `e004` を確定した。クリップ215±4、cam0 の原フレーム52852で、ラリーの打球数は2。 |
| 5 | A の `point.win_rate` は `[0,1]`、独立分母0、結果依存の除外69。`clip_011/e001` は142、cam0 の原フレーム26205で勝者エンド保留・得点後2候補。`clip_033/e001` は106、原フレーム60636で勝者エンド `+1`・得点後2候補。 |
| 25 | A の `serve.first_point_win_rate` は `[0,1]`、独立分母0。`clip_015/e014` の試行番号は1と2の候補。クリップ570、cam0 の原フレーム33230。`clip_027` の経路では A がサーブして A が勝つ場合と、B がサーブして B が勝つ場合を個別に追跡できた。 |
| 169 | A の `shot.unreturned_point_count` で `clip_039` の点対応保留と開始未観測を各1件確認した。開始候補 `e014` は613、開始未観測区間は458で、共通点 ID は両方とも空。cam0 の原フレームはそれぞれ70895、70740。 |
| 1322 | `player_02`・`player_04` の深さ2–4 mの着地アウト率は1/10。`clip_043/e012` は527、cam0 の原フレーム76652。着地 `e013` は640、原フレーム76765。幾何214・飛行弧666は観測着地 `out_wide`、深さ2.471 m。 |

照会は `metrics evidence` のスナップショット、根拠グループ、点・イベントと原フレームを利用した。各例の ID は再現先 DB で変わりうるため、指標・対象・クリップ・フィルタでセルを選び直す。 [実際の照会結果](representative-evidence.json) · [照会結果の抽出](evidence.sh)

## 再現と所要

PostgreSQL 17.12 を使用。Python は `uv.lock` と同じ SQLAlchemy、Alembic、psycopg を別ディレクトリに展開して `PYTHONPATH` で追加した。正式レビューの修正と C19 #3428 の取り込み後、`9537a2bd305de33c376a87856226ca3510cadcfc` で再実行した。CPU 実測は全入出力・S2〜S4を含む新規生成398.23秒、うち統計生成15.88秒。独立監査と回帰64.08秒、旧スコープの回帰69.45秒。監査時のピーク RSS は1,520,312 KiB。統計を含む新モードの DB 全体は22,017,715バイト（21.00 MiB）。C8 は既存の配布ダンプをローカル比較用に読み出した。 [実行版・依存・出力のハッシュ](receipts.json)

空の専用 PostgreSQL DB に所有チームを用意する。`DATABASE_URL`、`OWNER`、`OUT`、`DATA_ROOT`、`C16_PLAYER` を指定する。`DATA_ROOT` は `tennis_multiview/processed/meiji_4cam` を含み、`C16_PLAYER` は C18 の `match-default.json` を指す。旧スコープの回帰は、C14 の `0008` DB 複製と、4条件の ingest 結果を含む `C14_CONTEXT_DIR` を使う。監査時は `C18_CHECKOUT` に固定 C18 checkout、`C18_FIXED_REPORT` に C18 の `review/final/observed-unknown-match_default.json`、`BUILD_DIR` に今回の build 出力、`OUT` に別の出力先を指定する。 [C16 入力の準備](../run-i3353-match-sequence/repro.sh) · [C14 のスコープの準備](../run-i3276-meiji-v6-analytics/README.md#再現と参照のハッシュ)

```bash
RUN_DIR=knowledge/runs/run-i3392-match-sequence-analytics
bash "$RUN_DIR/repro.sh" build
# ここから OUT を切り替える。legacy には C14 の DB 接続先を指定する。
bash "$RUN_DIR/repro.sh" legacy
# audit には新モードの DB 接続先と別の出力先を指定する。
bash "$RUN_DIR/audit.sh"
```

`compare_statistics.py` には上記の旧 `comparison.json` と新 `statistics.json` を渡す。`C14_DEMO_DB_URL` は、固定 SHA-256 を確認した既存 C14 V6 ダンプの復元先。`DATABASE_URL` は新モードで固定した DB。`metrics evidence --id` で出力した JSON をラリー、勝率、着地率、原因保留のラリー、未返球得点、番号別サーブ勝率の順で `evidence.sh` に渡す。`audit_populations.py` は新 `statistics.json` と新モードの DB から母集団を照合する。 [差表の生成](compare_statistics.py) · [既存 C8 ダンプのハッシュ](../run-i3276-meiji-v6-analytics/demo-publication.json)
