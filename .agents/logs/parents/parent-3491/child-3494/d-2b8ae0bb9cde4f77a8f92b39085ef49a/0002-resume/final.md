規約テストで指摘された CLI の配置とパス宣言を修正しました。評価と比較の公開入口は `src.tennis_scene.analytics.point_outcome.sequence.confirmation` です。修正後の HEAD は `99bba5b0e9e514009a6213624dd70e97771f7438` です。

関連 pytest は PostgreSQL を含む94件が成功し、pre-commit も通過しました。C18 の再採点は4指標とも記録値と一致しました。

push 前の規約テストを新しい HEAD で再実行中です。成功確認後に push し、`Closes #3494` を含む draft PR を作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T095437Z_ac3b954862b5_issue3494-prepush-cli"]}}