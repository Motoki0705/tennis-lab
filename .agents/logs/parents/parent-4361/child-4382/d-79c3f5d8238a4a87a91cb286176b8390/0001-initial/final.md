#4382 を実装し、[PR #4389](https://github.com/Motoki0705/tennis-lab/pull/4389) をレビュー可能な状態で作成しました。HEAD は `ace599b55a4a8f60f779f3a741ea5bd5da108f03` です。

- `knowledge/reading_library/` に論文カード・メモ・関係を保存し、JSON CLIで登録・更新できるようにしました。タスクなしの登録、タスク別の採録理由、ユーザーのメモとAIによる整文の記録に対応しています。
- 旧42件のうち論文41件を同じIDで移行し、読書状態を未確認としました。実験・デプロイの22参照とレポートの39リンクを確認しました。Cosmopedia は一次資料へのリンクに差し替えました。[Hugging Face の技術記事](https://huggingface.co/blog/cosmopedia)
- `kg_validate` は957ノードでエラー・警告0件でした。実在論文の登録と再登録、コミットフック、push前の規約テスト221件、Web UIのlint・テスト244件・ビルド・E2E 32件が通過しました。

一般の論文URLからの書誌補完は、ページの `citation_*` メタデータを使います。旧パスの記述は公開済みの作業ログ7ファイルに残っています。親側の残作業はレビューと統合です。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":4389,"head":"ace599b55a4a8f60f779f3a741ea5bd5da108f03","verification":[{"status":"passed","summary":"kg_validateで957ノードを検証し、エラー・警告0件。論文41件の移行と参照解決を確認"},{"status":"passed","summary":"実在論文で書誌補完と外部IDによる再登録を確認し、コミットフックとpush前規約テスト221件に合格"},{"status":"passed","summary":"Web UIのlint、テスト244件、ビルド、E2E32件に合格"}]}