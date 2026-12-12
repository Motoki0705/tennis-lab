#4440 の4つの学習経路を削除し、`88b29f4d901b84ff392d12a8142865e98a3394e8` までコミットしました。注釈の事前推論が使う保存済み重みの復元と、親の判断対象であるモデル・設定の変種は維持しました。

削除前後で3構成のHydra合成結果が一致し、長系列DPT・queryとConvNeXt heatmapが公開CLIからCPUで各1更新を完了しました。公開・設定インベントリの関連テスト23件と、修正後HEADのruff・mypyが通過しました。

初回検証で見つかったCLIの設定登録と注釈ベンチマークの参照漏れを修正しました。修正後HEADの規約テスト・全体pytest・関連テストを実行中です。結果を回収し、規約テストの成功後にpushしてready PRを作成します。 [#4440の進捗記録](https://github.com/Motoki0705/tennis-lab/issues/4440#issuecomment-7649702467)

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261212T100927Z_b2cc1bceabad_issue-4440-prepush-verified","20261212T100927Z_199ca9abe68c_issue-4440-pytest-full","20261212T100944Z_e7c086edbc61_issue-4440-cpu-and-regression"]},"pr":null,"head":"88b29f4d901b84ff392d12a8142865e98a3394e8","verification":[{"status":"passed","summary":"88b29f4d9のコミット時にpre-commitのruff・mypyが通過"},{"status":"passed","summary":"初回実装b7e6f2e74で3構成のHydra合成が削除前と一致し、公開CLIのCPU 1更新とcheckpoint保存に成功"},{"status":"passed","summary":"初回実装b7e6f2e74で公開・設定インベントリなどの関連テスト23件に合格"}]}