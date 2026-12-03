GT は公開の注釈 ID、Hybrid と Auto は固定した `match_default` を使う再現手順を追加しました。実データで `clip_004/e001` の打者を V6 のトラック6に再対応できることと、`clip_056/e009` が出典付きの保留になることを確認しました。

- **V6 参照**　実行中です。独立した空の PostgreSQL DB から2回生成し、C5 比較 JSON・打者参照 CSV・入力監査 JSON の SHA-256 を照合します。
- **V5 比較・C8 デモ**　CPU 枠待ちです。V5 は V6 と同じコードで再計測します。C8 は GT 最大化世代をダンプし、別 DB に復元して統計全列を照合します。

実行 HEAD は `51467682f4edd61ab80d9d207a96a1d33f86b660` です。差表の確定、ダンプの非公開先への配置、PR 作成は結果の確認後に行います。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T001847Z_f62579805697_c14-v6-reference","20261203T001853Z_ce90e99f1ffb_c14-v5-comparison","20261203T001853Z_2e6c46da811f_c14-v6-demo"]}}