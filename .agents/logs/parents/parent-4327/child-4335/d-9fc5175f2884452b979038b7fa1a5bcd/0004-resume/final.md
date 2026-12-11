固定 DB QA バンドルの読み込みを `f6c9af84f3ba32260efec1770064eec2f8a86533` で修正しました。従来のテストは v1 のオブジェクト配列を再現できていませんでした。実物の7,695 JPEGを照合し、固定ハッシュを維持したままオブジェクトを復元せずに読めるようにしました。回帰テスト125件と pre-commit に合格しました。

push 前の規約テストが通過した後、同じコミットで meiji-ia の4問 × N=8の smoke を実施します。GPU 使用はまだありません。[引き継ぎメモ]([local path])

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261211T092926Z_a4266dc3b311_issue4335-legacy-verify-and-smoke"]},"pr":null,"head":"f6c9af84f3ba32260efec1770064eec2f8a86533","verification":[{"status":"passed","summary":"固定DB QA v1の559配列・7,695 JPEGの符号化を実データで照合"},{"status":"passed","summary":"修正版で回帰テスト125件とpre-commitに合格"},{"status":"not_run","summary":"最終規約テストの成功後に同じHEADをpushして排他GPU smokeを実行"}]}