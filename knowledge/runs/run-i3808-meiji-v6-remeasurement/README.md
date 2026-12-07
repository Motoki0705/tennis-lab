# 明治 V6 の全段再計測

固定の明治4視点 V6、69クリップを `reviewed_sequence`、`annotated_sequence`、`auto` で再生成した。計測版は `248b8de0c2ee88146e278577cd62e27fc0b24c86`。得点の着弾判定は main の時刻窓と飛行範囲に基づく。統計の幾何着弾は S4 の当てはめを使う。方針は train の監査から 90%・70%・10件の既定で導出した。val は方式の決定にも使った開発データ。test は件数を集計した。

## 比較条件

- 事実・採否の前値は [#3718 の監査](../run-i3718-meiji-v6-fact-hold-audit/README.md) と [#3737 の見直し後の固定出力](../run-i3737-meiji-v6-fact-hold-policy/README.md)。`annotated_sequence` には同じ固定 DB を読み直した [#3752 の出力](../run-i3752-meiji-v6-statistics-readings/README.md) を使い、同版の監査を読み取り専用で再実行して採否と scenes を得た。旧台帳全体に記録のない事実の種類は、比較 JSON で理由つきの `before: null` とした。
- クリップ内の勝者は、注釈付きの構成では支持候補の保存済みローカル判定を数えた。Auto のローカル判定は保存済みの点推定。系列は保存済みの合意値を使い、Auto では残った系列の辺がすべて同じ勝者を持つ点を数えた。台帳の勝者とサーバーを最初の注釈サーブのエンドと照合した。
- 統計の前値は #3752 の `analytics_statistics.v19`、`ledger_practical.v2` による旧データの出力。指標、主体、条件が同じセルの値または区間を比較した。試合単位の統計には split 軸がなく、`statistics.by_split` は理由つきの `null` とした。
- QA の前値は [#3754 のレビュー済み構成](../run-i3754-meiji-v6-ledger-qa/README.md) の固定件数と照合結果を使用した。注釈だけの構成と Auto は固定 DB と各方針から QA を再生成した。参照付きの設問は #3754 の回答照合を使用した。
- 不一致の全件表は新しい監査 scenes の確定行を使う。集計では監査と同じ物理事実の重複除外が効く。前後の不一致はクリップ、種類、参照フレームまたは接触ID、選手と区間で照合した。

## 照合の結果

3構成の全段実行は953.04秒。train・val のクリップ内勝者確定は、レビュー済みと注釈のみの構成で29点から43点、Auto で30点から31点になった。得点台帳と照合した勝者の誤りは0件。親の参照結果と点ごとの照合で差分は0件。#3802 のライン参照173件では確定162件から161件、誤り0件だった。

[比較表](measured/report.md) と [種類・split 別 CSV](measured/facts.csv) に確定・保留、方針、統計、QA を収めた。各クリップの勝者確定と保留理由は [3構成の点ごとの比較](measured/point-comparison.csv) を参照。 [入力と出力の SHA-256、所要時間](measured/receipts.json)

train の `clip_026` の100フレーム目のサーブでは、返球から導く参照が `in`、S4 の当てはめが `out_long`、同じ試行の GT v2 が `unknown`。着弾誤差の手前端とサービスライン判定の境界には約3 cmの差がある。該当試行の映像で接地と試行を照合してから教師への採用を決める。 [確定の不一致全件](measured/mismatches.json)

[#3798 の記録](../run-i3798-meiji-v6-whole-clip-outcomes/README.md) では、注釈付き構成のクリップ内勝者確定が44点だった。今回の43点との差は train の `clip_026` の1点。2本目のサーブ（852フレーム目）は打点位置が求まらず、#3802 で追加した得点用の幾何（`point_outcome/geometry.py` の `_service_side`）がサービスコートの左右を定めない。#3798 の規則は、左右が定まらないサーブの `in` を勝者の確定に使わず、この点は `service_box_side_unknown` で保留になる。着弾は左のサービスコートなら `in`、右なら `out_wide`。この理由を持つサーブは69クリップ中2本（`clip_026` と test の `clip_028`）。 [点ごとの比較](measured/point-comparison.csv)

main に入った版は `afffd2e157fe3cccf0b3b9a19b97ccff9479209e`。計測版との差は、`--complete` が新規の出力先だけを受け付ける検査と、QA がレビュー済み方針の GT 版を照合する検査。この版で3構成の QA を保存済みのスナップショットと方針から再生成し、5ファイルずつの SHA-256 が計測版の出力と一致した。

## 採用しなかった構成

`5521b96c8a2a838f25a2d9a83a57890be0fb61db` では、得点判定の着弾に S4 の当てはめと水平誤差を使った。train・val のクリップ内勝者確定は `reviewed_sequence` が39点、Auto が30点。main の点判定ではそれぞれ43点と31点で、照合できた勝者の誤りは両方式とも0件。接続により、注釈付き構成の `clip_010`・`clip_032`・`clip_044`・`clip_055` と Auto の `clip_029`・`clip_032` が保留に移り、Auto の `clip_044` が新たに確定した。各点の保留理由は3方式の比較表にある。 [接続ありの比較表](measured/fitted-point-landings/report.md) · [接続ありの実行記録](measured/fitted-point-landings/receipts.json)

次の案は、着弾の当てはめが成立し、誤差範囲がラインをまたがないときに当てはめの判定を使う方式。ほかの場合は観測された位置の範囲で判定する。両方が判定できて食い違う場合は、根拠の不一致を理由に保留する。現時点では提案段階。

## 再現

実装版の repo root で実行する。 `RUN_DIR` はこの bundle の場所を指定する。 `DATA_ROOT` には固定 V6 の data root、`C16_PLAYER` には固定の `match-default.json` を指定する。既存の比較基準には `DATABASE_URL_REVIEWED_V6` と `DATABASE_URL_AUTO_V6` で読み取り接続する。 `BASE_POLICY_DIR` は #3737 の `review-fixes`、`BASE_READINGS_DIR` は #3752 の `knowledge-reproduction-final-main`。

```bash
export TENNIS_WEB_DB_OWNER=parent-3714
export OUT=outputs/issue-3808-repro
bash "$RUN_DIR/repro.sh"
```

`TENNIS_WEB_DB_CONTAINER` は新しい名前を指定する。既存の取り込みスクリプトの `--complete` が前処理から QA まで実行する。 `after` には段ごとのコマンドと秒数、入力ピン・出力 SHA-256、`<構成>/scenes.json` を保存する。取得済みのデータで比較を再実行する場合は `BEFORE` と `AFTER` を設定し、`bash "$RUN_DIR/repro.sh" --compare-only` を実行する。比較出力は `before_after.json`、`facts.csv`、`point-comparison.csv`、`report.md`、`statistics_changed.json`、`line_review.json`。

接続ありの測定を再現するときは、実装版 `5521b96c8a2a838f25a2d9a83a57890be0fb61db` と旧記録版 `59d7e158bad7afd30877f32fb7f6bbfd5a892752` の再現スクリプトを使う。
