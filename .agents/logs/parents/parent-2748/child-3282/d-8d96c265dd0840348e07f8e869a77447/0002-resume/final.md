#3282 の規約テストで検出された4件を修正しました。生成と監査を共通 CLI の `generate` と `audit` にまとめ、入力パスの検証を登録しました。再現スクリプトの参照検査も修正しました。

対象の単体テスト85件、pre-commit、設定境界の監査、再現スクリプトの参照検査が通りました。`generate` が評価用引数を拒否することを追加テストで確認しました。修正後の実データ監査は記録済み JSON とバイト単位で一致しました。両条件の69点・94試行、GT の未帰属1,970配置行、C12 に適合した全9ゲームの結果は `knowledge/runs/run-meiji-v6-player-observations/` にあります。

ブランチは `codex/parent-2748-issue-3282-primary`、HEAD は `55b59ccf2a06686f70867b7b9fc32a0c53acd79e` です。この HEAD の規約テスト全体と監査の再現をローカルジョブに投入しました。成功確認後に push と ready PR 作成が残っています。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T004210Z_902ad2ee7f3c_meiji-v6-observations-prepush-retry"]}}