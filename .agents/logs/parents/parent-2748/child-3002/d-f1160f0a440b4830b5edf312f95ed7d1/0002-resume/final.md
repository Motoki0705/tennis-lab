v2 のデモ用ダンプを作成しました。**v1 で上下限だった158セルが、S4 の着地判定を使って参考推定になりました。** 新しい方針を指定せず再生成した `high` と v1 の出力は、前回とバイト一致しました。

- ダンプは `outputs/c8-gt-max-demo-db/v2/meiji_4cam_video_000_gt.sql`、20,821,991 バイトです。[v2 SQL ダンプ](https://github.com/Motoki0705/tennis-lab/blob/256f03598d50f820917fb6268cbbb038792851b8/outputs/c8-gt-max-demo-db/v2/meiji_4cam_video_000_gt.sql)
- SHA-256 は `ed2f05e939b0e44a25f9984f3c9f250185a2086f111b3e98f9f7512bbbe57047` です。
- 空の PostgreSQL 17.12 に復元し、3世代の統計 CSV **4,938行・全列がバイト一致**しました。復元先で S4 行への参照7,479件と README の SQL 例を照合しました。専用コンテナは停止済みです。[復元手順・SQL 例・空欄の理由](https://github.com/Motoki0705/tennis-lab/blob/256f03598d50f820917fb6268cbbb038792851b8/outputs/c8-gt-max-demo-db/v2/README.md)

`--geometry-line-call-reference` は、着地アウト率、1番サーブ成功率、1番サーブ時得点率、打球終了エラー率、条件別打球エラー率に適用します。サーブには結果と独立した試行番号を要求し、独立レビューを優先します。片側の証拠が残った326セルでは、S4 の判定と行 ID を保存したうえで上下限を出しました。

エース率には受け手の打球の有無、ダブルフォルト率には両試行とその順序、返球率には合法サーブと返球の成立・不成立、2番サーブ時得点率には試行機会そのものの証拠が必要です。これらには既存の経路を使います。着地のないネットミスも、ネット面の通過情報だけでは追跡欠損と区別できないため、既存の経路で扱います。

S4 と GT は **86件一致、1件不一致**でした。不一致は `video_000/clip_041` のフレーム703、`e015` です。S4 行211は `in`、低確信の AI 下書きラベル42は `out_wide` でした。手動レビューとの比較は該当0件です。[比較結果と出典](https://github.com/Motoki0705/tennis-lab/blob/256f03598d50f820917fb6268cbbb038792851b8/outputs/c8-gt-max-demo-db/v2/geometry-line-call-comparison.json)

### 指標ごとのセル数

各欄は **確定／参考推定／上下限／算出不可** の順です。

| 指標 | `high` のみ | v1 最大化 | v2 最大化 |
|---|---:|---:|---:|
| `conditional.landing_geometry_out_rate` | 0/284/0/4 | 0/284/0/4 | 0/284/0/4 |
| `conditional.landing_out_rate` | 0/0/284/4 | 0/0/284/4 | 0/108/176/4 |
| `conditional.landing_point_win_rate` | 71/0/0/1 | 62/9/0/1 | 62/9/0/1 |
| `conditional.point_win_rate` | 121/0/0/23 | 110/11/0/23 | 110/11/0/23 |
| `conditional.shot_error_rate` | 0/0/181/299 | 0/0/183/297 | 0/48/135/297 |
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
| **合計** | **428/284/505/429** | **321/395/507/423** | **321/553/349/423** |

analytics の単体・実 PostgreSQL 結合 **488件**が通過しました。追加は単体5件、結合1件です。コミット時の Ruff・mypy も通過しました。

実装 HEAD は `256f03598d50f820917fb6268cbbb038792851b8`。PR は ready で、CI の Lint と PostgreSQL 結合は成功し、CPU テストは実行中です。[実装 PR #3007](https://github.com/Motoki0705/tennis-lab/pull/3007)

記録 HEAD は `46c991dc3ce7df40c4cff5648b7fb43f477c1069`。v2 の再現手順・比較表・不一致一覧を記録ブランチへ push し、knowledge 検証が通過しました。記録 PR の作成は実装マージ後の工程です。[knowledge 記録](https://github.com/Motoki0705/tennis-lab/commit/46c991dc3ce7df40c4cff5648b7fb43f477c1069)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}