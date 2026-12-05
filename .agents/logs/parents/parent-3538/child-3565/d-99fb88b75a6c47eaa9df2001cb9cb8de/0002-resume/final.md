#3565 の prepush で失敗した 4 件に対応し、`codex/parent-3538-issue-3565-primary` の `476452f651ea5856f6f51d1aba91bca77b0a5e24` にコミットしました。OpenAPI 生成と V6 照合の実行入口を整理し、PostgreSQL CI の検査に Web 結合テストのパスを追加しました。

該当する規約テスト 2 件、API テスト 15 件、pre-commit が通りました。修正後の HEAD でも V6 の **1,646 / 1,646 セル**が `metrics generate` と一致しました。

修正後の prepush を実行中です。成功を確認した後、push して #3564 のブランチを base に ready PR を作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T083254Z_f8113d70fead_tennis-web-prepush"]}}