`meiji_4cam/video_000` の69クリップを収録したデモ用 GT ダンプを作成しました。最大化した GT と比較用の高確信 GT を、同じ試合の別世代として保存しています。

- ダンプ `outputs/c8-gt-max-demo-db/v1/meiji_4cam_video_000_gt.sql`、15,940,593 バイト。[SQL ダンプ](https://github.com/Motoki0705/tennis-lab/blob/0235d47cabbe043bdea9f9d4b024af6cb7b143aa/outputs/c8-gt-max-demo-db/v1/meiji_4cam_video_000_gt.sql)
- SHA-256 `a3369fc774e3aeb62fb21d3cb852b4712d515deb855e8f0228f67ec95bedf97d`
- PostgreSQL 17.12 の空の DB に復元し、元 DB と復元先の統計 CSV が全3,292行・全列でバイト一致しました。復元先でラベルと幾何判定の出典、69本すべての4視点情報、問い合わせ例も確認しました。専用コンテナは停止済みです。[復元手順・SQL 例・入力の固定値](https://github.com/Motoki0705/tennis-lab/blob/0235d47cabbe043bdea9f9d4b024af6cb7b143aa/outputs/c8-gt-max-demo-db/v1/README.md)

### 指標ごとのセル数

各欄は **確定／参考推定／上下限／算出不可** の順です。高確信で空欄だった6セルが、最大化で参考推定4セル・上下限2セルになりました。中・低確信のラベルを使ったスカラーは参考推定とし、S4 の幾何判定候補は既存の着地指標で読めます。固定 v1 のラベルは `high` 58件、`medium` 0件、`low` 11件でした。

| 指標 | `high` のみ | 最大化 |
|---|---:|---:|
| `conditional.landing_geometry_out_rate` | 0/284/0/4 | 0/284/0/4 |
| `conditional.landing_out_rate` | 0/0/284/4 | 0/0/284/4 |
| `conditional.landing_point_win_rate` | 71/0/0/1 | 62/9/0/1 |
| `conditional.point_win_rate` | 121/0/0/23 | 110/11/0/23 |
| `conditional.shot_error_rate` | 0/0/181/299 | 0/0/183/297 |
| `game.return_win_rate` | 3/0/0/1 | 3/0/0/1 |
| `game.service_win_rate` | 3/0/0/1 | 3/0/0/1 |
| `point.forced_error_count` | 0/0/0/4 | 0/0/0/4 |
| `point.played_count` | 4/0/0/0 | 4/0/0/0 |
| `point.terminal_cause_count` | 28/0/0/0 | 0/28/0/0 |
| `point.unforced_error_count` | 0/0/0/4 | 0/0/0/4 |
| `point.win_rate` | 4/0/0/0 | 4/0/0/0 |
| `rally.completed_shot_count` | 32/0/0/37 | 32/2/0/35 |
| `rally.contact_count` | 32/0/0/37 | 32/2/0/35 |
| `return.in_play_rate` | 0/0/4/4 | 0/0/4/4 |
| `return.point_win_rate` | 4/0/0/4 | 4/0/0/4 |
| `score.break_point_conversion_rate` | 4/0/0/0 | 4/0/0/0 |
| `score.break_point_saved_rate` | 4/0/0/0 | 4/0/0/0 |
| `score.game_point_conversion_rate` | 4/0/0/0 | 4/0/0/0 |
| `score.match_point_conversion_rate` | 2/0/0/2 | 2/0/0/2 |
| `serve.ace_count` | 8/0/0/0 | 2/6/0/0 |
| `serve.ace_rate` | 2/0/6/0 | 2/0/6/0 |
| `serve.double_fault_count` | 8/0/0/0 | 2/6/0/0 |
| `serve.double_fault_rate` | 2/0/6/0 | 2/0/6/0 |
| `serve.first_in_rate` | 0/0/8/0 | 0/0/8/0 |
| `serve.first_point_win_rate` | 0/0/8/0 | 0/0/8/0 |
| `serve.point_win_rate` | 8/0/0/0 | 8/0/0/0 |
| `serve.second_point_win_rate` | 4/0/0/4 | 1/3/0/4 |
| `shot.count` | 8/0/0/0 | 4/4/0/0 |
| `shot.terminal_error_rate` | 0/0/8/0 | 0/0/8/0 |
| `shot.type_share` | 64/0/0/0 | 32/32/0/0 |
| `shot.unreturned_point_count` | 8/0/0/0 | 0/8/0/0 |
| **合計** | **428/284/505/429** | **321/395/507/423** |

### 空欄の理由

- **強制・非強制ミス件数**は、ポイントごとのミス分類が必要です。**ラリー打球数と成立打球数**は、残る35点で終端と連続した打球列の証拠が必要です。
- **着地関連の3指標**は、最初の着地順序・位置・ゾーン・ポイント所属の証拠が不足しています。確認済みライン判定の率には、対象着地を一律に判定した注釈が必要です。
- **条件別の得点率・打球エラー率**は、打点高、打球の確実性・役割・結果、ポイント境界、選手・ペア帰属が不足しています。打球エラー率の110セルは集計対象の打球がない条件です。
- **選手別の返球率・レシーブ時得点率**にはダブルスのレシーブ担当、**2番サーブ時得点率**には試行番号とサーバー・ペア帰属、**ゲームのサーブ・レシーブ勝率**にはペアと A/B の対応が必要です。**マッチポイント転換率**は、ペア参加が未解決の1セルと対象機会がない1セルです。

実装 HEAD は `0235d47cabbe043bdea9f9d4b024af6cb7b143aa`。analytics の単体・実 PostgreSQL 結合482件とコミット時の Ruff・mypy が通過しました。`medium` の保存と出典の取得は結合テストで確認しました。補助の mypy 検査では依存先 Alembic のスタブ内の overload 指摘3件だけを一時設定で除外しました。PR は ready で、CI の Lint と PostgreSQL 結合は成功し、全体の判定は親に引き継ぎます。[実装 PR #3007](https://github.com/Motoki0705/tennis-lab/pull/3007)

記録 HEAD は `253e77fef272f26bfa3ddd4273fdf030563ce28a`。配布 DB は空から取り込み、集計前に Alembic `0008` を適用しました。配布までの各工程は実行済みで、再現バンドルの一括実行と記録 PR は実装マージ後の工程に引き継ぎます。[knowledge 記録](https://github.com/Motoki0705/tennis-lab/commit/253e77fef272f26bfa3ddd4273fdf030563ce28a)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}