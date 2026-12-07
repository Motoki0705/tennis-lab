正式レビューの B1〜B9 に対応し、記録PR #3800 を更新しました。明治 V6 の厳格統計は3構成の全10,060セルがバイト一致しました。主要な率894セルの区間と未確定点数も再現できました。 [実行記録とSHA-256](https://github.com/Motoki0705/tennis-lab/blob/81041c53dffdfe6f7ca8b4aff6c5745c108ba572/knowledge/runs/run-i3752-meiji-v6-statistics-readings/receipts.json)

| 指摘 | 修正と検証 |
| --- | --- |
| B1 | `build-v6.sh` で監査済みの reviewed_sequence 方針を必須にし、保存した SHA-256 を照合。専用DBで標準構築を実行し、方針省略時の拒否と、方針指定時の集計3,412セル・ショット236件・サーブ94件の整合を確認。 |
| B2 | 方針の統計モードを台帳と照合。`check-legacy-policy-mode.py` で、モードなしの #3737 方針を使った `metrics generate` が両系列で終了値1。同じ ingest の別モードも拒否。標準構築で使う方針は [deployment README](https://github.com/Motoki0705/tennis-lab/blob/c9400fcc6db349cffeceb1c6dec183e4f7032352/src/tennis_web/deployment/README.md#L12) に記載。 |
| B3 | `[local path]` のページ総数は全行、厳格の被覆件数は厳格対象行で検査。実用のみの行が混在する回帰を追加し、`npm test` 183件、型検査、デモのショット・サーブ画面2件が合格。 |
| B4 | 比較CLIの集計に厳格台帳を渡すよう修正。`pytest -k test_strict_point_rate_consumes_the_ledger_winner` の2ケースで、台帳の勝者を保留にすると比較CLIでも得点率が欠測になることを確認。 |
| B5 | `measure.py` と `compare.py` で前後のサンプルを照合。残っていた112セルを分子・分母・計測値の和から再現し、サンプルごとの採否理由を記録。`bash "$RUN_DIR/repro.sh"` は終了値0で、JSON・CSVを含む全出力のSHA-256が一致。 |
| B6 | DB QA が指定のGT版を台帳生成前に選ぶよう修正。`pytest -k test_cli_reads_scoped_snapshot_and_policy` で、複数版が結び付いた入力から指定版で生成できることを確認。 |
| B7 | #3737 の固定方針向けに旧台帳を復元。`check-frozen-audit.py` で reviewed_sequence の `83c20a84…` と Auto の `338a3d3a…`、および全入力が一致。読み取り専用で予約開始直前に停止し、予約・採点は0件。 |
| B8 | 旧世代の保存セルに現世代の明細が混ざらないよう、根拠照会で世代を検証。`pytest -k test_statistics_cli_replays_counts_and_retraces_source_frames` のPostgreSQL回帰1件が合格。 |
| B9 | ゲームや得点機会の成立を支えた各点の予測出典を集計。`pytest -k test_practical_score_sources_include_the_predictions_that_complete_the_game` が合格。 |

**B5の内訳**　reviewed_sequence の56セルは分母への追加でした。annotated_sequence の56セルは追加37、除外17、両方2セルでした。値が消えた26セルのうち、`reject` 群の再採用で復帰したのは24セルです。残るマッチポイント獲得率2セルは、旧経路で数えていた点が `game_boundaries_or_score_unavailable` で保留になり、分母が4→0と3→0になりました。この2セルは `reject` 由来に計上していません。 [差分JSON](https://github.com/Motoki0705/tennis-lab/blob/c9400fcc6db349cffeceb1c6dec183e4f7032352/outputs/issue-3752/knowledge-reproduction-population/comparison/practical-summary.json) · [全セルCSV](https://github.com/Motoki0705/tennis-lab/blob/c9400fcc6db349cffeceb1c6dec183e4f7032352/outputs/issue-3752/knowledge-reproduction-population/comparison/practical-cell-diff.csv)

実装HEADで回帰1,033件とpush前規約418件が合格しました。記録HEADで `kg_validate.py`・`kg_repro_paths.py` がエラー0、push前規約198件が合格しました。

- 実装 [#3799](https://github.com/Motoki0705/tennis-lab/pull/3799) HEAD `c9400fcc6db349cffeceb1c6dec183e4f7032352`
- 記録 [#3800](https://github.com/Motoki0705/tennis-lab/pull/3800) HEAD `81041c53dffdfe6f7ca8b4aff6c5745c108ba572`

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3799,"head":"c9400fcc6db349cffeceb1c6dec183e4f7032352","verification":[{"status":"passed","summary":"実装HEADでB1〜B9の対象検証、回帰1033件、push前規約418件、frontend183件と型検査が合格"},{"status":"passed","summary":"記録PR #3800 HEAD 81041c53dffdfe6f7ca8b4aff6c5745c108ba572 で厳格10060セル、実用差分112セルの採否と分子・分母、区間894セルおよび固定方針2件の予約直前照合を再現。予約・採点0件"},{"status":"passed","summary":"記録HEADでkg_validate.pyとkg_repro_paths.pyにエラーなし、push前規約198件合格。両PRの公開HEADを確認"}]}