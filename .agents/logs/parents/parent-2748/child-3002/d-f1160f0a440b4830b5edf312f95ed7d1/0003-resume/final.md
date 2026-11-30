正式レビューの major 5件を修正し、PR #3007 に push しました。デモ用の v3 は、空の PostgreSQL 17.12 に復元して、3世代の統計 CSV 全4,938行・全列が元 DB とバイト一致することを確認しました。 [PR #3007](https://github.com/Motoki0705/tennis-lab/pull/3007)

### v3 の成果物

- ダンプは worktree 相対 `outputs/c8-gt-max-demo-db/v3/meiji_4cam_video_000_gt.sql`、20,863,083バイトです。 [SQL ダンプ](https://github.com/Motoki0705/tennis-lab/blob/415cde01d89c306202d0f640df4d3499626ca02c/outputs/c8-gt-max-demo-db/v3/meiji_4cam_video_000_gt.sql)
- ダンプの SHA-256 は `42ec05737a4908e57df8f7dfcb31f9f7c4e7988ba641b0ff47b724aea95a1fac` です。復元した統計 CSV の SHA-256 は `42785c0148f8d2ce555abff87be5858c6a17fd1a5bbc33c9123b33368b4cee00` です。
- 復元先で、69クリップの4視点対応、S4 の出典参照7,479件、`partial` セルの分母と未判定数を表示する SQL 例を確認しました。空欄が残る15指標と必要な注釈・モデルも記載しました。 [配布 README](https://github.com/Motoki0705/tennis-lab/blob/415cde01d89c306202d0f640df4d3499626ca02c/outputs/c8-gt-max-demo-db/v3/README.md)
- v1・v2 のダンプも配布時の SHA-256 と一致しました。専用 DB コンテナは停止済みです。

### レビュー対応

5件とも実装コミット `415cde01d89c306202d0f640df4d3499626ca02c` に含まれます。

| 指摘 | 修正と v2 からの変化 | 回帰テスト |
|---|---|---|
| M0 | ネット停止や追跡欠損で着地がなく、既存の経路でも判定できない単位を上下限に算入。幾何ありの条件別打球エラー率90セルと打球終了エラー率8セルが変化。うち参考推定18セル、算出不可16セルが上下限へ移行 | `test_missing_landing_bounds_serve_and_shot_rates` の `net_stopped`・`tracking_gap` |
| M1 | 確認済みの2番サーブと矛盾する1番サーブの S4 インを保留。実データでは該当0打球・0セル | `test_geometry_first_serve_holds_when_second_opportunity_is_confirmed` |
| M2 | 合法サーブを成立させた GT をラリー打球数とサーブに帰属する未返球点の出典に継承。中・低確信に依存する値は明示方針で参考推定。実データでは該当0セル | `test_low_confidence_legal_serve_is_traced_in_rally_and_unreturned_counts` |
| M3 | 出典区分ごとに同じ物理打球を1回集計し、競合ラベルを別に記録。統計セルの変化0 | `test_geometry_comparison_counts_overlapping_labels_once_and_reports_conflict` |
| M4 | 幾何方針の有効なスナップショットがある場合に Alembic 0007 へのダウングレードを拒否。統計セルの変化0 | `test_geometry_reference_generation_persists_and_reads_s4_row_ids` |

S4 と Outcome GT は**一致86、不一致1、ラベルの食い違い0**でした。手動レビューとの比較は該当0件です。一致・不一致の件数は v2 と同じで、ラベルの食い違いは v3 から集計しています。唯一の不一致は `video_000/clip_041` の `e015` で、S4 が `in`、低確信の AI 下書きが `out_wide` でした。 [比較 JSON](https://github.com/Motoki0705/tennis-lab/blob/415cde01d89c306202d0f640df4d3499626ca02c/outputs/c8-gt-max-demo-db/v3/geometry-line-call-comparison.json)

### 指標ごとのセル数

各欄は **確定／参考推定／上下限／算出不可**。high のみと幾何なしの最大化は、生成 JSON がそれぞれ v2 とバイト一致しました。

| 指標 | high のみ | 幾何なしの最大化 | 幾何ありの最大化 |
|---|---:|---:|---:|
| `conditional.landing_geometry_out_rate` | 0/284/0/4 | 0/284/0/4 | 0/284/0/4 |
| `conditional.landing_out_rate` | 0/0/284/4 | 0/0/284/4 | 0/108/176/4 |
| `conditional.landing_point_win_rate` | 71/0/0/1 | 62/9/0/1 | 62/9/0/1 |
| `conditional.point_win_rate` | 121/0/0/23 | 110/11/0/23 | 110/11/0/23 |
| `conditional.shot_error_rate` | 0/0/181/299 | 0/0/183/297 | 0/30/169/281 |
| `game.return_win_rate` | 3/0/0/1 | 3/0/0/1 | 3/0/0/1 |
| `game.service_win_rate` | 3/0/0/1 | 3/0/0/1 | 3/0/0/1 |
| `point.forced_error_count` | 0/0/0/4 | 0/0/0/4 | 0/0/0/4 |
| `point.played_count` | 4/0/0/0 | 4/0/0/0 | 4/0/0/0 |
| `point.terminal_cause_count` | 28/0/0/0 | 0/28/0/0 | 0/28/0/0 |
| `point.unforced_error_count` | 0/0/0/4 | 0/0/0/4 | 0/0/0/4 |
| `point.win_rate` | 4/0/0/0 | 4/0/0/0 | 4/0/0/0 |
| `rally.completed_shot_count` | 32/0/0/37 | 32/2/0/35 | 32/2/0/35 |
| `rally.contact_count` | 32/0/0/37 | 32/2/0/35 | 32/2/0/35 |
| `return.in_play_rate` | 0/0/4/4 | 0/0/4/4 | 0/0/4/4 |
| `return.point_win_rate` | 4/0/0/4 | 4/0/0/4 | 4/0/0/4 |
| `score.break_point_conversion_rate` | 4/0/0/0 | 4/0/0/0 | 4/0/0/0 |
| `score.break_point_saved_rate` | 4/0/0/0 | 4/0/0/0 | 4/0/0/0 |
| `score.game_point_conversion_rate` | 4/0/0/0 | 4/0/0/0 | 4/0/0/0 |
| `score.match_point_conversion_rate` | 2/0/0/2 | 2/0/0/2 | 2/0/0/2 |
| `serve.ace_count` | 8/0/0/0 | 2/6/0/0 | 2/6/0/0 |
| `serve.ace_rate` | 2/0/6/0 | 2/0/6/0 | 2/0/6/0 |
| `serve.double_fault_count` | 8/0/0/0 | 2/6/0/0 | 2/6/0/0 |
| `serve.double_fault_rate` | 2/0/6/0 | 2/0/6/0 | 2/0/6/0 |
| `serve.first_in_rate` | 0/0/8/0 | 0/0/8/0 | 0/1/7/0 |
| `serve.first_point_win_rate` | 0/0/8/0 | 0/0/8/0 | 0/1/7/0 |
| `serve.point_win_rate` | 8/0/0/0 | 8/0/0/0 | 8/0/0/0 |
| `serve.second_point_win_rate` | 4/0/0/4 | 1/3/0/4 | 1/3/0/4 |
| `shot.count` | 8/0/0/0 | 4/4/0/0 | 4/4/0/0 |
| `shot.terminal_error_rate` | 0/0/8/0 | 0/0/8/0 | 0/0/8/0 |
| `shot.type_share` | 64/0/0/0 | 32/32/0/0 | 32/32/0/0 |
| `shot.unreturned_point_count` | 8/0/0/0 | 0/8/0/0 | 0/8/0/0 |
| **合計** | **428/284/505/429** | **321/395/507/423** | **321/535/383/407** |

### 検証と HEAD

- analytics 単体・実 PostgreSQL 結合は **493件成功、79.51秒**。単体5ケースを追加し、既存の実 DB 結合1件を拡張しました。変更した単体ファイルは40件成功、3.29秒。実 DB の変更ケースは単独で1件成功、11.85秒でした。
- コミット時の Ruff と mypy は通過しました。単独の mypy では、従来と同じ `alembic.op` の外部依存型定義に対するローカル設定を使用しました。
- 実装 HEAD は `415cde01d89c306202d0f640df4d3499626ca02c`。PR 本文を更新し、確認時点で CI は実行中です。 [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46443043372)
- 記録 HEAD は `18bda5cb3069d77d600e4107cf06f3c590b56d0e`。再現スクリプトと v3 の結果を push し、knowledge の検証はエラー・警告ともに0件でした。 [記録コミット](https://github.com/Motoki0705/tennis-lab/commit/18bda5cb3069d77d600e4107cf06f3c590b56d0e)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}