[PR #4823](https://github.com/Motoki0705/tennis-lab/pull/4823) を ready で作成しました。規約テスト4件とPostgreSQL結合試験は合格し、保留数・人の確認結果・統計値に変更はありません。

初回の実データ照合は、検証環境のC16観測ファイル登録漏れで停止しました。専用DBは削除済みです。登録手順を修正して再検証を投入し、[CI](https://github.com/Motoki0705/tennis-lab/actions/runs/50563161628) も起動しました。結果受領後にPRへ追記します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261220T010723Z_ccf22b447609_tl4816-reviewed-c16"]},"pr":4823,"head":"1f5f88abcc80082eb8fa9105c23278dfc7a00f52","verification":[{"status":"passed","summary":"規約テスト4件合格、検査全体60.15秒。PostgreSQL結合試験1件合格"},{"status":"passed","summary":"両モード各3412セルで世代ID以外の差分0件。保留はstrict 2744件、最善推定552件。69点・421打球と人の確認結果は不変"},{"status":"failed","summary":"初回verify_matchはC16観測ファイルの登録漏れで両モードともs-3の軌道照合時に停止。専用DBを回収し、登録手順を修正して再検証を投入済み"}]}