#3565 の開発用 V6 DB と FastAPI 読み取り API を [ready PR #3575](https://github.com/Motoki0705/tennis-lab/pull/3575) に提出しました。

- ブランチ `codex/parent-3538-issue-3565-primary`、HEAD `476452f651ea5856f6f51d1aba91bca77b0a5e24`
- PostgreSQL 17.12、Alembic `0009` で V6 の 69 クリップを約 299 秒で取り込みました。既存 5 コンテナの状態とマウントは実行前後で一致しました。
- 32 指標の **1,646 / 1,646 セル**が `metrics generate` と一致しました。V6 の 322 打球はエンド未解決のため、座標を理由付きの `null` で返します。既知エンドでの座標反転は結合テストで確認しました。
- 読み取り接続での書き込み拒否、OpenAPI の一致、Python 15 件、frontend の型検査・lint・デモビルド、pre-commit が通りました。prepush は **440 件成功**で、所要 235 秒でした。

#3564 はマージ済みです。#3575 は指定どおり `feat/3538-web-prototype` をベースに作成し、CI の起動を確認しました。`main` へのベース変更と CI の完了確認は親に引き渡します。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}