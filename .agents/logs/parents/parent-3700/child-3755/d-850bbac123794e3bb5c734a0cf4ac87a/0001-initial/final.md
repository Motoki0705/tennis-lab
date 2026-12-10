#3755 の修正を `codex/parent-3700-issue-3755-primary` の `55870a17a39849f53f7397875fc6124861d5c271` にコミットしました。#3743 の作業ブランチと自動マージできることも確認しました。

- 実ログの写しでは、全80親のナビゲーションを51.1秒で生成しました。旧版と比較できた2規模で、生成したREADMEのバイト列が一致しました。
- 中断とGit障害を注入し、親の `status` に処理段階、`service_timeout` または `git_failed`、公開残件が出ることを確認しました。最終HEADで関連テスト4件とpre-commitに合格しました。

全親を対象とした回収の再開、#3700 の判断ログ公開、回帰テスト、push前の規約テストの結果を待っています。結果を照合してから push と ready PR の作成に進みます。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T125107Z_a1e1728fb769_3755-final-sweep","20261207T125107Z_82607cf0f223_3755-final-target","20261207T125301Z_296f90c692cc_3755-regress-verified","20261207T125302Z_3faa0b9b5ea2_prepush"]},"pr":null,"head":"55870a17a39849f53f7397875fc6124861d5c271","verification":[{"status":"passed","summary":"最終HEADの故障注入・unit導入テスト4件に合格（10.07秒）。pre-commitのruffとmypyも合格"},{"status":"passed","summary":"実ログ27,840入力のナビゲーション生成は51.074秒。旧新版を比較できた3,914件・8,724件の出力SHA-256が一致"},{"status":"passed","summary":"48→96入力のパス処理は旧版19,157→75,173回、修正版145→289回。回帰テストは旧版で失敗し修正版で合格"}]}