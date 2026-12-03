正式レビューの major 3件を修正し、同じ ready PR に push しました。PR 本文に検証結果と `trace_player_placement()` の呼び出し箇所を記載しました。 [PR #3404](https://github.com/Motoki0705/tennis-lab/pull/3404)

branch は `codex/parent-3277-issue-3403-primary`、HEAD は `321db02e98d5172138336025d45085c388446a6a` です。

- `2ada3b297` — 本番組立、診断、Blender 書き出し、ランキングで確定済みの配置を共有しました。修正前に失敗した両経路が保存メッシュとの照合を通過しました。
- `9d77c3b36` — Hydra の既定をレシピ別に分け、FastHMR への GVHMR 専用設定の明示指定を拒否しました。
- `321db02e9` — README に候補の override と、採点用・SHA-256 照合用の基準の作り方を記載しました。

候補・基準の validation NPZ は各11本すべて E015 と SHA-256 が一致しました。`StageRecorder.finish()` は全11本で完了し、再配置65フレームの最大回転差は `1.10e-7 rad` でした。再採点は実行元の commit を除く全項目が一致しました。関連 pytest 315件、規約テスト286件、pre-commit が通過し、同じ HEAD の CI は実行中です。 [CI 実行](https://github.com/Motoki0705/tennis-lab/actions/runs/47088780183)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}