# 明治 V6 の事実台帳で保留の由来を照合

明治 V6 の reviewed_sequence と Auto（oracle clip boundaries）について、同じ PostgreSQL 入力を由来欄の追加前後の実装で読み出した。入力には現行の whole-clip 得点規則、S3 ペア区間、S4 軌道フィット、試合ディレクトリ由来の参照（#3783）、Auto 接触補正（#3826）を使用した。各構成は train 47、val 11、test 11 クリップ。test は件数を集計した。得点・終了原因・サーブの採点は train と val で行った。

## 結果

| 構成 | 保留 | 由来あり | 確定 | バイト一致した厳格セル | 一致した方針群 | 一致した QA 除外群 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| reviewed_sequence | 1,246 | 1,246 | 7,260 | 3,412 | 79 | 133 |
| auto | 3,015 | 3,015 | 3,839 | 3,304 | 67 | 38 |

- auto の保留は train 2,008件、val 558件、test 449件。由来の欠落は 0件。
- reviewed_sequence の保留は train 823件、val 199件、test 224件。由来の欠落は 0件。
- #3826 取り込み前の Auto は保留3,104件、確定3,757件、方針66群だった。表は #3826 後の入力に揃えた比較結果。

`winner_and_score_causes` に、勝者、勝者ペア、得点前後スコアの原因別件数と独立参照による正解数・比較数・正解率を記録した。複数の原因を持つレコードは各原因に数えるため、原因別件数は単純合計できない。分母0の正解率は null とした。既存の `held_prediction_groups`、厳格・教師・実用の読み出し、QA 除外集計は同一入力と方針で一致した。監査と場面データは各構成で2回の出力がバイト一致し、出現した保留理由と原因を README で照合した。場面ファイル `analytics_fact_audit_scenes.v1` では対象の系列点から前後の点の得点・勝者候補を参照できる。 [比較結果](comparison.json)

train と val を合わせると、reviewed_sequence の勝者ペアの `near_line` は3件の予測のうち2件が正解だった。Auto の勝者の `contact_side_unknown` は保留8件のうち4件を独立参照と比較でき、3件が正解だった。局所勝者が確定し前後の系列から波及した得点後スコアは、比較できた reviewed_sequence 12件と Auto 14件で全件一致した。

人間が指摘した clip_029 の旧行を読み取り専用で投影し、`serve_restart_tracking_gap`、旧ルールの1本目フォールトと2本目結果不明、同費用の2遷移を親の試作と照合した。現行規則で取り込み直した同じ点は勝者ペアが確定した。 [旧行の照合結果](legacy-clip-029.json)

## レビュー指摘の検証

B1〜B5 の修正は `0f9026da3c359331e77f542a49ea27004c20f2f6`。#3826 を含む main の取り込みと、発火条件および補正窓の投影は `f903242d817412da5c357cc46b157a5869f05814`。再現検査は、軌道フィットの保留を生の時刻標準偏差・正規化速度変化と比較基準から照合し、場面データの前後参照、排他的な開始候補、空クリップへの停止元参照を検査する。 [実装 PR #3828](https://github.com/Motoki0705/tennis-lab/pull/3828)

- B1 の `trajectory_time_unresolved` は、reviewed_sequence 4件と Auto 12件が正規化速度変化3.0未満で発火した。生の時刻標準偏差0.070秒超、両条件該当、精度ゼロは各0件。例えば Auto の clip_002 のフレーム127は生の時刻標準偏差0.01314秒、正規化速度変化2.21702で、場面に `velocity_change_below_limit` が出る。 [発火条件別の件数](comparison.json)
- B2 の初回修正比較では、Auto の train の clip_039 でサーバー保留1件が局所勝者の `serve_not_observed` 群から、サーバー側の `court_side_undecided` 群に移った。系列全体の `one_point_per_clip_infeasible` は両構成で0→0件。再現入力でペア不明のサーバー1件は `near_line` から `court_pair_unresolved` に移り、勝者は `near_line` のまま。成立しない系列は点対応・勝者ペア・得点後がそれぞれ1件ずつ `local_outcome_unobserved` から `one_point_per_clip_infeasible` に移った。 [V6 の初回修正比較](measured/review-round-1.json) · [再現入力の原因別集計](measured/role-and-infeasible-fixtures.json)
- B3 の観測境界では、明治 V6 の69クリップに空クリップは0件。先頭 train クリップのイベント入力を空にした対照では空クリップ1件、停止元を参照する後続69点と得点前後の保留138件があり、うち68件は局所勝者が確定していて系列のみから波及した。clip_002 の得点後から clip_000 の `no_point_segment_detected` を場面索引で確認した。観測境界では場面参照を検証し、正解率は oracle 境界の通常監査で集計した。 [観測境界の照合](measured/observed-sequence.json)
- B4 の排他的な開始候補は reviewed_sequence と Auto oracle の各69クリップで0件。二つの開始候補を持つ回帰入力で、両候補が開始候補同士を参照し、同じ前後の点に結び付くことを確かめた。 [場面索引の照合](comparison.json)
- B5 では、再取り込み先のコンテナ ID、マウントしたボリュームの所有者とインスタンスラベル、SQL と CLI の接続先を照合した。作成済みの同名ボリュームを渡す試行は終了値1となり、ボリュームの検査結果は一致し、コンテナ作成には進まなかった。名前確認後のボリューム競合と reviewed 準備後の同名コンテナへの置換は回帰テストで再現した。 [コンテナと接続先の照合記録](measured/preparation-identity.json)

Auto の69クリップが `analytics.rule_contact_refinement.v2` を使った。保存した補正窓は `trajectory_direct_observation_gap` 268区間、`trajectory_residual_too_large` 51区間で、その窓を由来に含む保留は各933件と230件。これらの窓が点の保留原因コードになった件数は各0件。 [補正窓を持つ保留の件数](comparison.json)

### #3752 の Auto とのセル数の差

#3752 とこの run の初回修正比較はいずれも同じ69クリップの Auto oracle 境界で、主体は2チーム・2ペア・4選手。#3752 が読んだ保存済み S4 は `s4_geometry.v4` / `s4_bins.v2` で、再取り込みは `s4_geometry.v5` / `s4_bins.v3`。旧 S4 の高さ区分 4.0–4.5 m と 7.0–7.5 m に各1観測があり、再取り込みでは両区分が消え、3.0–3.5 m が加わった。この区分は train の clip_054 のフレーム112で、当てはめ高さ2.980 mの誤差範囲に含まれた。test の旧区分は件数で照合した。高さ区分1つにつき条件付きショットエラー率4役割と条件付き得点率が8主体に出るため、80セルが消え40セルが加わり、3,344→3,304セルとなった。初回修正前後の同一 S4 入力では3,304セルがバイト一致した。 [セルの差分](measured/review-round-1.json) · [#3752 の比較記録](../run-i3752-meiji-v6-statistics-readings/README.md)

## 再現

[入力と実装のピン](receipts.json) に比較前後の Git SHA、V6 manifest、C16、ID、合成した outcome GT、ハッシュを記録した。確認済みの実行方法は次のとおり。

1. 実装 SHA の checkout で `DATA_ROOT`、ピンに一致する `C16_PLAYER`、新規の `TENNIS_WEB_DB_CONTAINER`、`TENNIS_WEB_DB_OWNER`、`OUT` を設定し、`bash scripts/prepare_meiji_v6_analytics.sh` を実行する。DB のポートと名前は `OUT/database.json`、reviewed と GT の参照 SHA は各 outcome-gt の receipt に記録される。
2. 記録ブランチの repo root で [repro.sh](repro.sh) を実行する。両 Git SHA が必要。`DATA_ROOT`、出力先の `OUT`、準備した DB の `DATABASE_URL_REVIEWED_V6` と `DATABASE_URL_AUTO_V6` を指定する。Auto DB には独立 GT も含む。両構成とも match context は1、GT は2、owner は1。スクリプトは DB 読み取り専用で2版を比較し、この記録の JSON と照合する。
3. 観測境界の照合は実装 SHA の checkout から [observe.sh](observe.sh) を実行する。`DATA_ROOT`、専用 Auto DB の `DATABASE_URL` と `TENNIS_ANALYTICS_EXPECTED_CLUSTER`、別の `OUT` を指定する。通常の観測境界と、先頭 train クリップのイベント入力だけを空にした対照を別の match context に取り込み、台帳と同じ場面エクスポーターで停止元を照合する。
