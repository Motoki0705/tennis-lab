規則 `point-outcome-v3/s4_geometry.v2` を `01adc6b235d74eda47f7242a6bd5d948dcd75fb3` で固定し、`Closes #2753` を維持してpushしました。このHEADでtrain/valを比較した後、testを含む全69点を両モードで1回評価しました。[実装PR #2827](https://github.com/Motoki0705/tennis-lab/pull/2827)

### レビュー対応

修正前に13ケースで誤確定を再現し、修正後は全件通過しました。

| 再現テスト | 修正前の失敗と修正箇所 |
|---|---|
| `test_rally_cannot_advance_past_terminal_landing_or_gap` | f72のアウトが後続のf113のネットミスで上書きされ、勝者が反転しました。`rules.py` の続行前に確認を加え、終端との矛盾は `terminal_landing_followed_by_contact`、欠測は `tracking_gap` で保留します。 |
| `test_second_serve_requires_continuity_from_the_first_fault`、`test_automatic_fault_can_resume_only_with_same_side_serve_candidate` | 不明接触や約1.1秒の欠測を越えて第2試行とし、ダブルフォールトを確定しました。`rules.py` の試行遷移に `serve_restart_unknown_contact` と `serve_restart_tracking_gap` を追加しました。開発比較で確認したV4の区間外フラグを `evaluation.py` から渡し、明示済みのデッドボールを区別します。 |
| `test_receiving_volley_must_not_decide_point_after_service_net_contact` | 先行するネット接触があってもサーバー勝ちを確定しました。`rules.py` で確実な接触をレットとして記録し、再試行が見えなければ `service_let_without_replay`、接触が不確実なら `serve_volley_net_contact_unresolved` で保留します。 |

### v2→v3の結果

train/valで勝者判定はoracle_v4が39/58→34/58、auto_eventsが32/58→30/58でした。新たに保留になった点は、oracle_v4の016・023・029・049・055とauto_eventsの049が `serve_restart_tracking_gap`、auto_eventsの044が `terminal_landing_followed_by_contact` です。保留のまま理由や根拠が変わったoracle_v4の011・046・067とauto_eventsの012・059も記録しました。新たな勝者確定と勝者反転は0件です。[train/valの全12差分](https://github.com/Motoki0705/tennis-lab/blob/15f51c2c820e46095b34eced6c6671b516a639a5/knowledge/runs/run-i2753-point-outcome-score-eval/v3/train-val-delta.csv)

v2はtrain/valで規則を固定した後の初見test評価です。v3はそのtest結果が判明した後の正式レビュー対応版です。

| 対象 | GT | 入力 | 勝者coverage | 原因macro F1 | 原因誤確定/判定 |
|---|---|---|---:|---:|---:|
| test | 全点 | oracle_v4 | 10/11→6/11 | .833→.542 | 1/9→0/5 |
| test | 全点 | auto_events | 2/11→2/11 | .125→.125 | 0/1→0/1 |
| test | low除外 | oracle_v4 | 10/10→6/10 | .833→.542 | 1/9→0/5 |
| test | low除外 | auto_events | 2/10→2/10 | .125→.125 | 0/1→0/1 |
| 全体 | 全点 | oracle_v4 | 49/69→40/69 | .832→.770 | 1/47→0/39 |
| 全体 | 全点 | auto_events | 34/69→32/69 | .591→.589 | 2/32→1/30 |
| 全体 | low除外 | oracle_v4 | 46/58→37/58 | .836→.768 | 1/44→0/36 |
| 全体 | low除外 | auto_events | 31/58→29/58 | .584→.582 | 2/30→1/28 |

判定した勝者側は両版とも全件正解でした。原因を誤確定していた028と044は保留に移り、046の誤確定は残りました。得点後完全一致は、(A) が全方針69/69、(B) のP0・P1が両モードとも1/69・7/69でした。(B) のP2はoracle_v4で49→40点、auto_eventsで34→32点です。[時刻・原因別・採点連鎖の全指標](https://github.com/Motoki0705/tennis-lab/blob/15f51c2c820e46095b34eced6c6671b516a639a5/knowledge/runs/run-i2753-point-outcome-score-eval/v3/metrics.md)

#2904はbaseを `main` に変更し、評価ノードを **118番** に付け替えました。v2の記録を保持してv3と実行証拠を追記したHEADは `15f51c2c820e46095b34eced6c6671b516a639a5` です。[記録PR #2904](https://github.com/Motoki0705/tennis-lab/pull/2904)

analytics単体・PostgreSQL結合234件と境界E2E 48件が成功し、skipは0件でした。pre-commit、記録検査、再現パス検査も通過しました。新HEADの実装CIと記録CIは起動済みです。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}