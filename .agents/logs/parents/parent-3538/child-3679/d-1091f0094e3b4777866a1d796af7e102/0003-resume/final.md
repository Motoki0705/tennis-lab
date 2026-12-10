PR #3681 の major 指摘2件を修正し、`781b9b1891d8a665b9683b0ae87379e5c0c1d7ad` にコミットしました。試合一覧は公開済みの概要を読み、各タブのヘッダーと本体は同じ詳細応答から描画します。 [PR #3681](https://github.com/Motoki0705/tennis-lab/pull/3681)

実 V6 の1試合一覧は、ヘルスチェック後の初回取得で中央値65.98 msでした。5試合では初回13.90秒から214.58 ms、反復11.84秒から12.50 msに短縮し、分析入力の全読込は毎回5件から0件になりました。既存 DB の配備時には `0014_published_match_summaries` の適用と `publish-match-list` が必要です。

Python 175件、frontend 単体174件、デモ Playwright 107件、lint・型検査、API・デモ両ビルド、pre-commit が通過しました。実 V6 の最終 Playwright と prepush の成功を確認してから、同じ PR に push します。 [final.md](https://github.com/Motoki0705/tennis-lab/blob/781b9b1891d8a665b9683b0ae87379e5c0c1d7ad/outputs/issue-3679-validation/final.md)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261206T083201Z_4de5ffb1137b_3679-r1-api-final","20261206T083335Z_6fdb74d9c12d_3679-r1-prepush"]}}