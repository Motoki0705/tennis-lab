C1 を取り込み、major 7 を実装しました。実装 HEAD は `e39462cad1e1963f5b18a526d4e0061ab7167ac5` です。GT の出典と確信度を共通の入力方針と根拠に保存し、Auto の生成・根拠照会では C1 の表を読まないことを PostgreSQL の実行 SQL で確認しました。ライン判定を許可しない場合も打点高の集計は残ります。C2 の Alembic は C1 の `0004` に続く `0005` に変更しました。

単体テストは342件が20.47秒で通過し、Ruff・mypy も通過しました。記録ブランチはノード123へ振り直しました。最終 HEAD での PostgreSQL 全件、境界検査、69クリップの GT・Auto 再実行を起動済みです。再実行結果を記録し、[実装 PR #2955](https://github.com/Motoki0705/tennis-lab/pull/2955) と [記録 PR #2956](https://github.com/Motoki0705/tennis-lab/pull/2956) を更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261130T024845Z_449830190609_c2-c1-final-v5","20261130T024845Z_fee4ab31ec14_c2-c1-final-pg","20261130T024845Z_4a7e184f237d_c2-c1-final-architecture"]}}