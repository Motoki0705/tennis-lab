# 着弾の当てはめを共有した明治 V6 の再計測

固定の明治4視点 V6、69クリップを `reviewed_sequence`、`annotated_sequence`、`auto` で再生成した。実装の基準は `771fa2820`。計測に使った版は `5521b96c8a2a838f25a2d9a83a57890be0fb61db`。各構成の方針は train の監査から 90%・70%・10件の既定で導出した。val は方式の決定にも使った開発データ。test は件数を集計した。

## 比較条件

- 事実・採否の前値は [#3718 の監査](../run-i3718-meiji-v6-fact-hold-audit/README.md) と [#3737 の見直し後の固定出力](../run-i3737-meiji-v6-fact-hold-policy/README.md)。`annotated_sequence` には同じ固定 DB を読み直した [#3752 の出力](../run-i3752-meiji-v6-statistics-readings/README.md) を使い、同版の監査を読み取り専用で再実行して採否と scenes を得た。
- クリップ内の勝者は、注釈付きの構成では支持候補の保存済みローカル判定を数えた。Auto のローカル判定は保存済みの点推定。系列は保存済みの合意値を使い、Auto では残った系列の辺がすべて同じ勝者を持つ点を数えた。台帳の勝者とサーバーを最初の注釈サーブのエンドと照合した。
- 統計の前値は #3752 の `analytics_statistics.v19`、`ledger_practical.v2` による旧データの出力。指標、主体、条件が同じセルの値または区間を比較した。試合単位の統計には split 軸がなく、`statistics.by_split` は理由つきの `null` とした。
- QA の前値は [#3754 のレビュー済み構成](../run-i3754-meiji-v6-ledger-qa/README.md) の固定件数と照合結果を使用した。注釈だけの構成と Auto は固定 DB と各方針から QA を再生成した。参照付きの設問は #3754 の回答照合を使用した。
- 不一致の全件表は新しい監査 scenes の確定行を使う。集計では監査と同じ物理事実の重複除外が効く。前後の不一致はクリップ、種類、参照フレームまたは接触ID、選手と区間で照合した。

## 照合の結果

専用コンテナ `tennis-lab-3714-3808-final-v6` で取り込みから QA まで976.48秒。確認数と保留、方針の群、統計セル、QA の増減を [比較表](measured/report.md) と [種類・split 別 CSV](measured/facts.csv) に記録した。 [入出力 SHA-256 と所要時間](measured/receipts.json)

レビュー済み構成のクリップ内確定は train 26→33点、val 3→6点。得点台帳と照合した誤りは0件。Auto は train 24→26点、val 6→4点。val の `clip_029` は第2バウンドの側、`clip_032` は接触側の根拠で保留に移った。#3802 の固定した着弾参照173件では、旧版162件、新版161件が確定し、新版の誤りは0件。

注釈付き2構成で同じ着弾1件が新たに不一致になった。train の `clip_026` の100フレーム目のサーブでは、返球から導く参照が `in`、着弾の当てはめが `out_long`、同じ試行の GT v2 が `unknown`。着弾誤差の端とサービスライン判定の境界の差は約3 cm。注釈付き2構成の QA にも同じ `landing_line_call:e12e8580611aa290` が1問ずつ入った。該当試行の映像を照合してから採用を決める。Auto の不一致は前後とも6件。 [確定の不一致全件](measured/mismatches.json)

新しい取り込みでは outcome GT v2 の構成ハッシュが変わった。train・val の得点台帳58点、終了原因参照58点、サーブ参照78件のラベル値は一致した。`clip_041` の2試行では、同じフォールト値の出典が `selected_visual_observation` から `human_review_correction` に変わった。各時点の QA 照合には、その時点の監査で使った参照リリースを用いた。

## 再現

実装版の repo root で実行する。 `RUN_DIR` はこの bundle の場所を指定する。 `DATA_ROOT` には固定 V6 の data root、`C16_PLAYER` には固定の `match-default.json` を指定する。既存の比較基準には `DATABASE_URL_REVIEWED_V6` と `DATABASE_URL_AUTO_V6` で読み取り接続する。 `BASE_POLICY_DIR` は #3737 の `review-fixes`、`BASE_READINGS_DIR` は #3752 の `knowledge-reproduction-final-main`。

```bash
export TENNIS_WEB_DB_OWNER=parent-3714
export OUT=outputs/issue-3808-repro
bash "$RUN_DIR/repro.sh"
```

`TENNIS_WEB_DB_CONTAINER` は新しい名前を指定する。既存の取り込みスクリプトの `--complete` が前処理から QA まで実行する。 `after` には段ごとのコマンドと秒数、入力ピン・出力 SHA-256、`<構成>/scenes.json` を保存する。取得済みのデータで比較を再実行する場合は `BEFORE` と `AFTER` を設定し、`bash "$RUN_DIR/repro.sh" --compare-only` を実行する。比較出力は `before_after.json`、`facts.csv`、`report.md`、`statistics_changed.json`、`line_review.json`。
