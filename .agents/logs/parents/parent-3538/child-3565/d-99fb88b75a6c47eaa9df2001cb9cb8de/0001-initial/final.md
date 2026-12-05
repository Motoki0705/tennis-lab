#3565 の読み取り API と Web 専用 V6 DB を実装し、`codex/parent-3538-issue-3565-primary` の `27ead8e59c52f268473f65c73b147afbcd744142` にコミットしました。[API 仕様](https://github.com/Motoki0705/tennis-lab/blob/27ead8e59c52f268473f65c73b147afbcd744142/src/tennis_web/backend/README.md) · [DB 構築手順](https://github.com/Motoki0705/tennis-lab/blob/27ead8e59c52f268473f65c73b147afbcd744142/src/tennis_web/deployment/README.md)

- PostgreSQL 17.12 と Alembic `0009` で V6 の 69 クリップを約 299 秒で取り込みました。既存コンテナ 5 件の状態とマウントは実行前後で一致し、DB 接続は Web 専用 DB で行いました。
- 32 指標の **1,646 / 1,646 セル**で `metrics generate` と API 応答が一致しました。保存済みの推定種別を尊重し、coverage が `complete` の参考値も参考として返します。
- V6 では A/B のエンドを解決できず、322 打球の座標を理由付きの `null` で返しました。結合テストでは、既知エンドでの両軸反転と、読み取り接続での書き込み拒否を確認しました。
- Python 15 件、OpenAPI 一致、frontend の型検査・lint・デモビルド、pre-commit が通りました。

規約テストを独立ジョブで実行中です。成功を確認した後、#3564 のブランチを base に ready PR を作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T080352Z_ab676ac2cb39_tennis-web-v6-build","20261205T082405Z_713b3bbeee69_tennis-web-prepush"]}}